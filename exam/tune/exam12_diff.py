"""exam12: recompute exam1-style diff for exam11 ffn_log (global scale=1.0, piecewise f, selfnorm)."""
import json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
LAYERS = DATA / "moe_as_ivf/layers"
CACHE = ROOT / "exam/tune/cache_sample0_1024.npz"
OUT = DATA / "tune/exam12"
RES = ROOT / "exam/tune/results/exam12_layer39.json"
HIDDEN, INTER, E, NK = 2048, 512, 256, 256 * 512
N_TOK, N_ALL = 1023, 32 * 4096
E2 = math.exp(2.0)
SCALE = 1.0
RIDGE_REL = 0.3


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def f_piece(u):
    return torch.where(u <= 2.0, torch.exp(u.clamp(max=2.0)), E2 * (u - 1.0))


def eval_hidden(h, tokens, lm, lm_head):
    with torch.inference_mode():
        hn = lm.norm(h.to("cuda").to(torch.bfloat16))
        ranks = np.empty(N_TOK, dtype=np.int32); soft = np.empty(N_TOK, dtype=np.float32)
        for st in range(0, N_TOK, 128):
            en = min(st + 128, N_TOK)
            logits = lm_head(hn[st:en]).float()
            tgt = torch.from_numpy(tokens[st + 1:en + 1]).to("cuda").long()
            tl = logits.gather(1, tgt[:, None])
            ranks[st:en] = (logits > tl).sum(1).cpu().numpy()
            soft[st:en] = (tl.squeeze(1) - torch.logsumexp(logits, dim=-1)).cpu().numpy()
    return {"top1": float((ranks < 1).mean()), "mean": float(ranks.mean()),
            "median": float(np.median(ranks)), "top128": float((ranks < 128).mean()),
            "soft": float(soft.mean())}


def fit_ridge(x_np, d_np, lam_rel):
    x = torch.from_numpy(x_np).to("cuda", torch.float32)
    d = torch.from_numpy(d_np).to("cuda", torch.float32)
    mx, md = x.mean(0), d.mean(0)
    xc, dc = x - mx, d - md
    Cxx = (xc.T @ xc).double().cpu()
    Cxy = (xc.T @ dc).double().cpu()
    del x, d, xc, dc
    torch.cuda.empty_cache()
    lam = lam_rel * float(torch.trace(Cxx) / Cxx.shape[0])
    W = torch.linalg.solve(Cxx + lam * torch.eye(Cxx.shape[0], dtype=torch.float64), Cxy)
    b = md.double().cpu() - mx.double().cpu() @ W
    return W.float(), b.float()


def main():
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    gu = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.float32)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous(); del gu
    dw = get_tensor(idx, f"{key}.experts.down_proj").to("cuda", torch.float32)
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous(); del dw
    Wr = get_tensor(idx, f"{key}.gate.weight").to("cuda", torch.float32)
    e_of_k = torch.arange(NK, device="cuda") // INTER
    Xmm = np.load(LAYERS / "layer_39.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)

    def ffn_pair(xb):
        y = F.linear(xb, G)
        r = F.linear(xb, Wr)
        upx = F.linear(xb, U)
        re = r[:, e_of_k]
        fw = f_piece(SCALE * y + 2.0 * re)
        w_self = fw / fw.sum(dim=1, keepdim=True)
        log_out = (w_self * upx) @ D
        probs = torch.softmax(r, dim=-1)
        tw, ti = torch.topk(probs, 8, dim=-1)
        tw = tw / tw.sum(-1, keepdim=True)
        wn = torch.zeros(xb.shape[0], E, dtype=torch.float32, device="cuda")
        wn.scatter_(1, ti, tw)
        act = F.silu(y) * upx
        norm_out = ((act.view(xb.shape[0], E, INTER) * wn[:, :, None]).reshape(xb.shape[0], NK) @ D)
        return log_out, norm_out

    rng_cal = np.random.default_rng(123)
    Xcal = np.ascontiguousarray(Xmm[rng_cal.permutation(N_ALL)[:256]])
    with torch.inference_mode():
        lo_c, no_c = ffn_pair(torch.from_numpy(Xcal).to("cuda", torch.float32))
        C = float((lo_c * no_c).sum() / (lo_c * lo_c).sum().clamp_min(1e-12))
        cos_c = float(F.cosine_similarity(C * lo_c, no_c, dim=-1).mean())
    print(f"cal C={C:.4g} cos={cos_c:.4f}", flush=True)

    rng = np.random.default_rng(12)
    tr_tok = rng.permutation(np.arange(4096, N_ALL))
    Xtr = np.ascontiguousarray(Xmm[tr_tok]).astype(np.float32)
    Ntr = len(Xtr)
    diff_np = np.empty((Ntr, HIDDEN), dtype=np.float32)
    tt = time.time()
    with torch.inference_mode():
        for st in range(0, Ntr, 128):
            en = min(st + 128, Ntr)
            lo, no = ffn_pair(torch.from_numpy(Xtr[st:en]).to("cuda", torch.float32))
            diff_np[st:en] = (no - C * lo).cpu().numpy()
    print(f"diff targets {time.time()-tt:.1f}s", flush=True)
    n_val = 4096
    W_tr, b_tr = fit_ridge(Xtr[n_val:], diff_np[n_val:], RIDGE_REL)
    with torch.inference_mode():
        xv = torch.from_numpy(Xtr[:n_val]).to("cuda", torch.float32)
        dv = torch.from_numpy(diff_np[:n_val]).to("cuda", torch.float32)
        pv = xv @ W_tr.to("cuda") + b_tr.to("cuda")
        print(f"train-only val rel_err={float((pv-dv).norm()/dv.norm()):.4f} "
              f"cos={float(F.cosine_similarity(pv, dv, dim=-1).mean()):.4f}", flush=True)
    W_new, b_new = fit_ridge(Xtr, diff_np, RIDGE_REL)
    Wm, bm = W_new.to("cuda"), b_new.to("cuda")
    with torch.inference_mode():
        xv = torch.from_numpy(Xtr[:512]).to("cuda", torch.float32)
        dv = torch.from_numpy(diff_np[:512]).to("cuda", torch.float32)
        pv = xv @ Wm + bm
        print(f"full-fit train rel_err={float((pv-dv).norm()/dv.norm()):.4f} "
              f"cos={float(F.cosine_similarity(pv, dv, dim=-1).mean()):.4f}", flush=True)

    # sample0 ffn_log and shared before freeing weights
    d = np.load(CACHE); tokens = d["tokens"]
    h = torch.from_numpy(d["h"][:N_TOK]).to("cuda", torch.float32)
    x = torch.from_numpy(d["x"][:N_TOK]).to("cuda", torch.float32)
    z = torch.from_numpy(d["z"][:N_TOK]).to("cuda", torch.bfloat16)
    sg = get_tensor(idx, f"{key}.shared_expert.gate_proj.weight").to("cuda", torch.float32)
    su = get_tensor(idx, f"{key}.shared_expert.up_proj.weight").to("cuda", torch.float32)
    sd = get_tensor(idx, f"{key}.shared_expert.down_proj.weight").to("cuda", torch.float32)
    sw = get_tensor(idx, f"{key}.shared_expert_gate.weight").to("cuda", torch.float32)
    with torch.inference_mode():
        shared = torch.sigmoid(F.linear(x, sw)) * F.linear(
            F.silu(F.linear(x, sg)) * F.linear(x, su), sd)
        del sg, su, sd, sw
        out_log = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
        for st in range(0, N_TOK, 128):
            en = min(st + 128, N_TOK)
            lo, _ = ffn_pair(x[st:en])
            out_log[st:en] = C * lo
        Wold = torch.from_numpy(np.load(DATA / "tune/exam1/weights/layer_39_all_W.npy").astype(np.float32)).to("cuda")
        bold = torch.from_numpy(np.load(DATA / "tune/exam1/weights/layer_39_all_b.npy").astype(np.float32)).to("cuda")
        diff_old = x @ Wold + bold
        diff_new = x @ Wm + bm
        del G, U, D, Wr, Xtr, diff_np, W_tr, b_tr, Wold, bold
        torch.cuda.empty_cache()

    from transformers import Qwen3_5MoeForConditionalGeneration
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual; model.eval(); torch.inference_mode().__enter__()
    lm = model.model.language_model; lm_head = model.lm_head
    lm.norm.to("cuda"); lm_head.to("cuda")
    base = h + shared
    results = {
        "normal": eval_hidden(z, tokens, lm, lm_head),
        "exam11_nodiff": eval_hidden((base + out_log).to(torch.bfloat16), tokens, lm, lm_head),
        "exam11+old_diff": eval_hidden((base + out_log + diff_old).to(torch.bfloat16), tokens, lm, lm_head),
        "exam11+new_diff": eval_hidden((base + out_log + diff_new).to(torch.bfloat16), tokens, lm, lm_head),
    }
    for k, v in results.items():
        print(f"{k:18s}: top1={v['top1']:.4f} mean={v['mean']:8.1f} "
              f"top128={v['top128']:.4f} soft={v['soft']:.4f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "layer_39_W.npy", W_new.half().numpy())
    np.save(OUT / "layer_39_b.npy", b_new.numpy())
    RES.write_text(json.dumps({"C": C, "results": results,
                               "val_rel_err": rel_train_only if 'rel_train_only' in dir() else None}, indent=2))


if __name__ == "__main__":
    main()
