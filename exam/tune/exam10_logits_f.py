"""exam10 with piecewise exp->linear f, no-bias log_w."""
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
LAYERS = DATA / "moe_as_ivf/layers"
EX10 = DATA / "tune/exam10"
CACHE = ROOT / "exam/tune/cache_sample0_1024.npz"
RES = ROOT / "exam/tune/results/exam10_layer39_f_logits.json"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
N_TOK, N_ALL, NEG_K = 1023, 32 * 4096, 0
E2 = math.exp(2.0)


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def f_piece(u):
    return torch.where(u <= 2.0, torch.exp(u.clamp(max=2.0)), E2 * (u - 1.0))


def eval_hidden(h, tokens, lm, lm_head):
    with torch.inference_mode():
        hn = lm.norm(h.to("cuda").to(torch.bfloat16))
        ranks = np.empty(N_TOK, dtype=np.int32)
        soft = np.empty(N_TOK, dtype=np.float32)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-path", default=str(EX10 / "layer_39_a_nobias.npy"))
    ap.add_argument("--out", default=str(RES))
    args = ap.parse_args()
    d = np.load(CACHE)
    tokens = d["tokens"]
    h = torch.from_numpy(d["h"][:N_TOK]).to("cuda", torch.float32)
    x = torch.from_numpy(d["x"][:N_TOK]).to("cuda", torch.float32)
    z = torch.from_numpy(d["z"][:N_TOK]).to("cuda", torch.bfloat16)

    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    gu = get_tensor(idx_w, f"{key}.experts.gate_up_proj").to("cuda", torch.float32)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu
    dw = get_tensor(idx_w, f"{key}.experts.down_proj").to("cuda", torch.float32)
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    del dw
    Wr = get_tensor(idx_w, f"{key}.gate.weight").to("cuda", torch.float32)
    sg = get_tensor(idx_w, f"{key}.shared_expert.gate_proj.weight").to("cuda", torch.float32)
    su = get_tensor(idx_w, f"{key}.shared_expert.up_proj.weight").to("cuda", torch.float32)
    sd = get_tensor(idx_w, f"{key}.shared_expert.down_proj.weight").to("cuda", torch.float32)
    sw = get_tensor(idx_w, f"{key}.shared_expert_gate.weight").to("cuda", torch.float32)
    a_val = np.load(args.a_path).astype(np.float32)
    if a_val.size == 1:
        a = torch.full((NK,), float(a_val[0]), device="cuda", dtype=torch.float32)
    else:
        a = torch.from_numpy(a_val).to("cuda", torch.float32)
    e_of_k = torch.arange(NK, device="cuda") // INTER
    with torch.inference_mode():
        shared = torch.sigmoid(F.linear(x, sw)) * F.linear(
            F.silu(F.linear(x, sg)) * F.linear(x, su), sd)
        del sg, su, sd, sw
        torch.cuda.empty_cache()

    xf = np.load(LAYERS / "layer_39.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
    rng = np.random.default_rng(123)
    Xcal = np.ascontiguousarray(xf[rng.permutation(N_ALL)[:256]])

    def variants(xb):
        y = F.linear(xb, G)
        r = F.linear(xb, Wr)
        re = r[:, e_of_k]
        upx = F.linear(xb, U)
        Z2 = torch.exp(2.0 * r).sum(dim=1, keepdim=True)
        fa = f_piece(a[None, :] * y)
        gr = fa * torch.exp(2.0 * re)
        comb = f_piece(a[None, :] * y + 2.0 * re)
        o1 = ((gr / Z2) * upx) @ D
        o2 = ((gr / gr.sum(1, keepdim=True)) * upx) @ D
        o3 = ((comb / comb.sum(1, keepdim=True)) * upx) @ D
        return o1, o2, o3, y, r

    n1 = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
    n2 = torch.empty_like(n1); n3 = torch.empty_like(n1)
    with torch.inference_mode():
        for st in range(0, N_TOK, 128):
            en = min(st + 128, N_TOK)
            o1, o2, o3, _, _ = variants(x[st:en])
            n1[st:en] = o1; n2[st:en] = o2; n3[st:en] = o3
        xc = torch.from_numpy(Xcal).to("cuda", torch.float32)
        o1c, o2c, o3c, gate_x, r_c = variants(xc)
        up_x = F.linear(xc, U)
        act = F.silu(gate_x) * up_x
        probs = torch.softmax(r_c, dim=-1)
        tw, ti = torch.topk(probs, 8, dim=-1); tw = tw / tw.sum(-1, keepdim=True)
        wn = torch.zeros(xc.shape[0], 256, dtype=torch.float32, device="cuda")
        wn.scatter_(1, ti, tw)
        target = ((act.view(xc.shape[0], 256, INTER) * wn[:, :, None]).reshape(xc.shape[0], NK) @ D)
        C1 = 1.0
        C2 = float((o2c * target).sum() / (o2c * o2c).sum().clamp_min(1e-12))
        C3 = float((o3c * target).sum() / (o3c * o3c).sum().clamp_min(1e-12))
        print("cal C2,C3", C2, C3,
              "cos1/2/3", float(F.cosine_similarity(o1c, target, dim=-1).mean()),
              float(F.cosine_similarity(o2c, target, dim=-1).mean()),
              float(F.cosine_similarity(o3c, target, dim=-1).mean()), flush=True)

    from transformers import Qwen3_5MoeForConditionalGeneration
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual; model.eval(); torch.inference_mode().__enter__()
    lm = model.model.language_model; lm_head = model.lm_head
    lm.norm.to("cuda"); lm_head.to("cuda")
    Wd = torch.from_numpy(np.load(DATA / "tune/exam1/weights/layer_39_all_W.npy").astype(np.float32)).to("cuda")
    bd = torch.from_numpy(np.load(DATA / "tune/exam1/weights/layer_39_all_b.npy").astype(np.float32)).to("cuda")
    with torch.inference_mode():
        diff_hat = x @ Wd + bd
    res = {}
    res["normal"] = eval_hidden(z, tokens, lm, lm_head)
    res["f_gate_router_A"] = eval_hidden((h + shared + n1).to(torch.bfloat16), tokens, lm, lm_head)
    res["f_gate_selfnorm"] = eval_hidden((h + shared + C2 * n2).to(torch.bfloat16), tokens, lm, lm_head)
    res["f_combined_selfnorm"] = eval_hidden((h + shared + C3 * n3).to(torch.bfloat16), tokens, lm, lm_head)
    res["f_gate_router_A+diff"] = eval_hidden((h + shared + n1 + diff_hat).to(torch.bfloat16), tokens, lm, lm_head)
    res["f_gate_selfnorm+diff"] = eval_hidden((h + shared + C2 * n2 + diff_hat).to(torch.bfloat16), tokens, lm, lm_head)
    res["f_combined_selfnorm+diff"] = eval_hidden((h + shared + C3 * n3 + diff_hat).to(torch.bfloat16), tokens, lm, lm_head)
    for k, v in res.items():
        print(f"{k:22s}: top1={v['top1']:.4f} mean={v['mean']:8.1f} top128={v['top128']:.4f} soft={v['soft']:.4f}")
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
