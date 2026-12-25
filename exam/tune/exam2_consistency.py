"""Check exam2 consistency: cos/relative error of (ffn_sparse + exam1 diff) vs ffn_normal."""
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
OUT = ROOT / "exam/tune/results/exam2_consistency.json"
HIDDEN, INTER, E, NK = 2048, 512, 256, 256 * 512
SPARSE_K = int(round(NK * 0.01))
N_ALL = 32 * 4096
NTOK = 256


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
            act = F.silu(y) * upx
            probs = torch.softmax(r, dim=-1)
            tw, ti = torch.topk(probs, 8, dim=-1); tw = tw / tw.sum(-1, keepdim=True)
            wn = torch.zeros(NTOK, E, dtype=torch.float32, device="cuda"); wn.scatter_(1, ti, tw)
            normal = ((act.view(NTOK, E, INTER) * wn[:, :, None]).reshape(NTOK, NK) @ D)
            p2 = probs.pow(2); p2 = p2 / p2.sum(-1, keepdim=True)
            imp = p2[:, e_of_k] * y
            sel = torch.topk(imp, SPARSE_K, dim=-1, largest=True, sorted=False).indices
            ws = torch.zeros(NTOK, NK, dtype=torch.float32, device="cuda")
            ws.scatter_(1, sel, p2.gather(1, sel // INTER))
            sparse = ((act * ws) @ D)
            diff_hat = x @ Wd + bd
        def metrics(pred):
            rel = float((pred - normal).norm() / normal.norm())
            cos = float(F.cosine_similarity(pred, normal, dim=-1).mean())
            mse = float(((pred - normal) ** 2).mean())
            return rel, cos, mse
        rel_s, cos_s, mse_s = metrics(sparse)
        rel_d, cos_d, mse_d = metrics(sparse + diff_hat)
        rows.append({"layer": l, "sparse_rel": rel_s, "sparse_cos": cos_s, "sparse_mse": mse_s,
                     "diff_rel": rel_d, "diff_cos": cos_d, "diff_mse": mse_d})
        if l in (0, 10, 20, 30, 39):
            print(f"L{l:02d}: sparse rel/cos={rel_s:.4f}/{cos_s:.4f} | "
                  f"+diff rel/cos={rel_d:.4f}/{cos_d:.4f}", flush=True)
        del G, U, D, Wr, Wd, bd
        torch.cuda.empty_cache()
    def summary(key):
        v = np.array([r[key] for r in rows])
        return {"mean": float(v.mean()), "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}
    for k in ["sparse_rel", "sparse_cos", "diff_rel", "diff_cos"]:
        print(k, summary(k), flush=True)
    OUT.write_text(json.dumps({"layers": rows}, indent=2))


if __name__ == "__main__":
    main()
