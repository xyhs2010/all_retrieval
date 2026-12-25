"""exam13 ffn consistency: select topk by linear(log_w+2*router_w,x), log_w=gate_w*scale, weight=exam2 rw*linear(gate_w,x)+diff."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
LAYERS = DATA / "moe_as_ivf/layers"
DIFF = DATA / "tune/exam1/weights"
OUT = ROOT / "exam/tune/results/exam13_consistency.json"
HIDDEN, INTER, E, NK = 2048, 512, 256, 256 * 512
SPARSE_K = int(round(NK * 0.01))
SCALE = 1.0
N_ALL, NTOK = 32 * 4096, 256


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def main():
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    e_of_k = torch.arange(NK, device="cuda") // INTER
    rng = np.random.default_rng(123)
    tok = rng.permutation(N_ALL)[:NTOK]
    rows = []
    for l in range(40):
        key = f"model.language_model.layers.{l}.mlp"
        gu = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.float32)
        G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
        U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous(); del gu
        dw = get_tensor(idx, f"{key}.experts.down_proj").to("cuda", torch.float32)
        D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous(); del dw
        Wr = get_tensor(idx, f"{key}.gate.weight").to("cuda", torch.float32)
        Wd = torch.from_numpy(np.load(DIFF / f"layer_{l:02d}_all_W.npy").astype(np.float32)).to("cuda")
        bd = torch.from_numpy(np.load(DIFF / f"layer_{l:02d}_all_b.npy").astype(np.float32)).to("cuda")
        Xmm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
        x = torch.from_numpy(np.ascontiguousarray(Xmm[tok])).to("cuda", torch.float32)
        with torch.inference_mode():
            y = F.linear(x, G); r = F.linear(x, Wr); upx = F.linear(x, U)
            probs = torch.softmax(r, dim=-1)
            tw, ti = torch.topk(probs, 8, dim=-1); tw = tw / tw.sum(-1, keepdim=True)
            wn = torch.zeros(NTOK, E, dtype=torch.float32, device="cuda"); wn.scatter_(1, ti, tw)
            act_silu = F.silu(y) * upx
            normal = ((act_silu.view(NTOK, E, INTER) * wn[:, :, None]).reshape(NTOK, NK) @ D)
            p2 = probs.pow(2); p2 = p2 / p2.sum(-1, keepdim=True)
            p2k = p2[:, e_of_k]
            # exam13 selection: topk by linear(log_w + 2*router_w, x), scale=1
            sel_score = SCALE * y + 2.0 * r[:, e_of_k]
            sel = torch.topk(sel_score, SPARSE_K, dim=-1, largest=True, sorted=False).indices
            ws = torch.zeros(NTOK, NK, dtype=torch.float32, device="cuda")
            ws.scatter_(1, sel, p2k.gather(1, sel))
            out_nosilu = ((y * ws) * upx) @ D      # weight = rw * linear(gate,x)
            out_silu = (act_silu * ws) @ D         # weight = rw * silu(linear(gate,x))
            diff_hat = x @ Wd + bd
        def mt(pred):
            rel = float((pred - normal).norm() / normal.norm())
            cos = float(F.cosine_similarity(pred, normal, dim=-1).mean())
            return rel, cos
        rn, cn = mt(out_nosilu); rs, cs = mt(out_silu)
        rnd, cnd = mt(out_nosilu + diff_hat); rsd, csd = mt(out_silu + diff_hat)
        rows.append({"layer": l, "nosilu_rel": rn, "nosilu_cos": cn,
                     "silu_rel": rs, "silu_cos": cs,
                     "nosilu_diff_rel": rnd, "nosilu_diff_cos": cnd,
                     "silu_diff_rel": rsd, "silu_diff_cos": csd})
        if l in (0, 10, 20, 30, 39):
            print(f"L{l:02d}: nosilu cos/rel={cn:.4f}/{rn:.4f} +diff={cnd:.4f}/{rnd:.4f} | "
                  f"silu cos/rel={cs:.4f}/{rs:.4f} +diff={csd:.4f}/{rsd:.4f}", flush=True)
        del G, U, D, Wr, Wd, bd
        torch.cuda.empty_cache()
    for key in ["nosilu_cos", "nosilu_rel", "silu_cos", "silu_rel",
                "nosilu_diff_cos", "nosilu_diff_rel", "silu_diff_cos", "silu_diff_rel"]:
        v = np.array([r[key] for r in rows])
        print(key, "mean/median/min/max", [round(float(x),4) for x in
              (v.mean(), np.median(v), v.min(), v.max())], flush=True)
    OUT.write_text(json.dumps({"layers": rows}, indent=2))


if __name__ == "__main__":
    main()
