"""Sweep global scale for exam10 f-weight layer39 logits."""
import json, math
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
RES = ROOT / "exam/tune/results/exam10_scale_sweep.json"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
N_TOK, N_ALL = 1023, 32 * 4096
E2 = math.exp(2.0)
SCALES = [0.03, 0.05, 0.08, 0.117, 0.16, 0.22, 0.3, 0.4, 0.55, 0.75, 1.0, 1.3, 1.8]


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


def main():
    d = np.load(CACHE); tokens = d["tokens"]
    h = torch.from_numpy(d["h"][:N_TOK]).to("cuda", torch.float32)
    x = torch.from_numpy(d["x"][:N_TOK]).to("cuda", torch.float32)
    z = torch.from_numpy(d["z"][:N_TOK]).to("cuda", torch.bfloat16)
    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    gu = get_tensor(idx_w, f"{key}.experts.gate_up_proj").to("cuda", torch.float32)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous(); U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous(); del gu
    dw = get_tensor(idx_w, f"{key}.experts.down_proj").to("cuda", torch.float32)
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous(); del dw
    Wr = get_tensor(idx_w, f"{key}.gate.weight").to("cuda", torch.float32)
    sg = get_tensor(idx_w, f"{key}.shared_expert.gate_proj.weight").to("cuda", torch.float32)
    su = get_tensor(idx_w, f"{key}.shared_expert.up_proj.weight").to("cuda", torch.float32)
    sd = get_tensor(idx_w, f"{key}.shared_expert.down_proj.weight").to("cuda", torch.float32)
    sw = get_tensor(idx_w, f"{key}.shared_expert_gate.weight").to("cuda", torch.float32)
    e_of_k = torch.arange(NK, device="cuda") // INTER
    Wd = torch.from_numpy(np.load(DATA / "tune/exam1/weights/layer_39_all_W.npy").astype(np.float32)).to("cuda")
    bd = torch.from_numpy(np.load(DATA / "tune/exam1/weights/layer_39_all_b.npy").astype(np.float32)).to("cuda")
    with torch.inference_mode():
        shared = torch.sigmoid(F.linear(x, sw)) * F.linear(
            F.silu(F.linear(x, sg)) * F.linear(x, su), sd)
        diff_hat = x @ Wd + bd
        del sg, su, sd, sw, Wd, bd
        torch.cuda.empty_cache()
    xf = np.load(LAYERS / "layer_39.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
    rng = np.random.default_rng(123)
    Xcal = np.ascontiguousarray(xf[rng.permutation(N_ALL)[:256]])
    xc = torch.from_numpy(Xcal).to("cuda", torch.float32)
    with torch.inference_mode():
        gate_x_c = F.linear(xc, G); up_x_c = F.linear(xc, U)
        act = F.silu(gate_x_c) * up_x_c
        probs = torch.softmax(F.linear(xc, Wr), dim=-1)
        tw, ti = torch.topk(probs, 8, dim=-1); tw = tw / tw.sum(-1, keepdim=True)
        wn = torch.zeros(xc.shape[0], 256, dtype=torch.float32, device="cuda")
        wn.scatter_(1, ti, tw)
        target_c = ((act.view(xc.shape[0], 256, INTER) * wn[:, :, None]).reshape(xc.shape[0], NK) @ D)

    from transformers import Qwen3_5MoeForConditionalGeneration
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual; model.eval(); torch.inference_mode().__enter__()
    lm = model.model.language_model; lm_head = model.lm_head
    lm.norm.to("cuda"); lm_head.to("cuda")
    res = {"normal": eval_hidden(z, tokens, lm, lm_head)}
    print("normal", res["normal"], flush=True)

    for a_val in SCALES:
        with torch.inference_mode():
            # calibration C for self-normalized combined f
            yc = F.linear(xc, G); rc = F.linear(xc, Wr); re_c = rc[:, e_of_k]
            comb_c = f_piece(a_val * yc + 2.0 * re_c)
            o_c = ((comb_c / comb_c.sum(1, keepdim=True)) * up_x_c) @ D
            C = float((o_c * target_c).sum() / (o_c * o_c).sum().clamp_min(1e-12))
            out_self = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
            out_A = torch.empty_like(out_self)
            for st in range(0, N_TOK, 128):
                en = min(st + 128, N_TOK)
                xb = x[st:en]
                y = F.linear(xb, G); r = F.linear(xb, Wr); re = r[:, e_of_k]; upx = F.linear(xb, U)
                Z2 = torch.exp(2.0 * r).sum(dim=1, keepdim=True)
                fa = f_piece(a_val * y)
                gr = fa * torch.exp(2.0 * re)
                out_A[st:en] = ((gr / Z2) * upx) @ D
                comb = f_piece(a_val * y + 2.0 * re)
                out_self[st:en] = ((comb / comb.sum(1, keepdim=True)) * upx) @ D
        v_self = eval_hidden((h + shared + C * out_self + diff_hat).to(torch.bfloat16), tokens, lm, lm_head)
        v_A = eval_hidden((h + shared + out_A + diff_hat).to(torch.bfloat16), tokens, lm, lm_head)
        res[str(a_val)] = {"C": C, "selfnorm_diff": v_self, "gate_router_A_diff": v_A}
        print(f"a={a_val:<6g} C={C:8.2f} | selfnorm+diff top1={v_self['top1']:.4f} "
              f"mean={v_self['mean']:6.1f} soft={v_self['soft']:.3f} | "
              f"A+diff top1={v_A['top1']:.4f} mean={v_A['mean']:6.1f}", flush=True)
    RES.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
