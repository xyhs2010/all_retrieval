"""Find the exam1 selected pair with y=13.25 and test rotating its gate vector."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
LAYERS = DATA / "moe_as_ivf/layers"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
HIDDEN, INTER, E = 2048, 512, 256
NK = E * INTER
SPARSE_K = int(round(NK * 0.01))
N_ALL = 32 * 4096
N_TOK = 2048
CHUNK = 256


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def main():
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    rng = np.random.default_rng(0)
    tok_idx = rng.permutation(N_ALL)[:N_TOK]
    e_of_k = torch.arange(NK, device="cuda") // INTER
    best = {"val": -1e9}
    for l in range(40):
        key = f"model.language_model.layers.{l}.mlp"
        gu = get_tensor(idx, f"{key}.experts.gate_up_proj")
        G = gu[:, :INTER].reshape(NK, HIDDEN).to("cuda", torch.bfloat16).contiguous()
        del gu
        Wr = get_tensor(idx, f"{key}.gate.weight").to("cuda", torch.bfloat16)
        Xmm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
        with torch.inference_mode():
            for st in range(0, N_TOK, CHUNK):
                en = min(st + CHUNK, N_TOK)
                ids = tok_idx[st:en]
                x = torch.from_numpy(np.ascontiguousarray(Xmm[ids])).to("cuda", torch.bfloat16)
                gx = F.linear(x, G).float()
                p = torch.softmax(F.linear(x, Wr).float(), dim=-1)
                p2 = p.pow(2)
                p2 = p2 / p2.sum(-1, keepdim=True)
                imp = p2[:, e_of_k] * gx
                sel = torch.topk(imp, SPARSE_K, dim=-1, largest=True, sorted=False).indices
                vals = gx.gather(1, sel)
                mx = float(vals.max().item())
                if mx > best["val"]:
                    pos = int(vals.argmax().item())
                    row = int(pos // SPARSE_K)
                    col = int(pos % SPARSE_K)
                    tok_global = int(ids[row])
                    neuron = int(sel[row, col].item())
                    best = {"val": mx, "layer": l, "token_idx": tok_global, "neuron": neuron}
        del G, Wr
        torch.cuda.empty_cache()
    print("best:", best, flush=True)

    l = best["layer"]
    key = f"model.language_model.layers.{l}.mlp"
    gu = get_tensor(idx, f"{key}.experts.gate_up_proj")
    G = gu[:, :INTER].reshape(NK, HIDDEN).to("cuda", torch.float32)
    del gu
    Xmm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
    x0 = Xmm[best["token_idx"]].astype(np.float32)
    w = G[best["neuron"]].cpu().numpy().astype(np.float32)
    # find x1 with w·x ~= 0.6 among all tokens of this layer
    Xall = np.asarray(Xmm, dtype=np.float32)
    dots = Xall @ w
    j1 = int(np.argmin(np.abs(dots - 0.6)))
    # exclude outlier token if it happens to match
    if j1 == best["token_idx"]:
        dots2 = dots.copy(); dots2[j1] = 1e9
        j1 = int(np.argmin(np.abs(dots2 - 0.6)))
    x1 = Xall[j1]
    d0 = float(w @ x0)
    d1 = float(w @ x1)
    print(f"layer={l} neuron={best['neuron']} x0_dot={d0:.4f} (stored bf16 value {best['val']:.4f}) "
          f"x1_idx={j1} x1_dot={d1:.4f} ||w||={np.linalg.norm(w):.4f} "
          f"||x0||={np.linalg.norm(x0):.4f} ||x1||={np.linalg.norm(x1):.4f}", flush=True)

    rng2 = np.random.default_rng(42)
    results = []
    for deg in [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 45.0]:
        th = np.deg2rad(deg)
        vals0, vals1 = [], []
        for s in range(10):
            u = rng2.standard_normal(HIDDEN).astype(np.float32)
            v = u - (u @ w) / (w @ w) * w
            v = v / np.linalg.norm(v)
            w1 = w * np.cos(th) + np.linalg.norm(w) * v * np.sin(th)
            vals0.append(float(w1 @ x0))
            vals1.append(float(w1 @ x1))
        results.append({
            "deg": deg,
            "x0_mean": float(np.mean(vals0)), "x0_std": float(np.std(vals0)),
            "x0_min": float(np.min(vals0)), "x0_max": float(np.max(vals0)),
            "x1_mean": float(np.mean(vals1)), "x1_std": float(np.std(vals1)),
            "x1_min": float(np.min(vals1)), "x1_max": float(np.max(vals1)),
        })
        r = results[-1]
        print(f"theta={deg:5.1f}deg: x0 {r['x0_mean']:7.3f}±{r['x0_std']:.3f} "
              f"[{r['x0_min']:.3f},{r['x0_max']:.3f}] | "
              f"x1 {r['x1_mean']:6.3f}±{r['x1_std']:.3f} [{r['x1_min']:.3f},{r['x1_max']:.3f}]",
              flush=True)
    out = {"best": best, "x0_dot": d0, "x1_idx": j1, "x1_dot": d1,
           "w_norm": float(np.linalg.norm(w)), "x0_norm": float(np.linalg.norm(x0)),
           "x1_norm": float(np.linalg.norm(x1)), "rotations": results}
    (ROOT / "exam/tune/results/exam11_rotation_test.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
