"""exam14: fit s by direct loss || y - exp(y - s*z) ||^2 instead of log-space MSE."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"; MODEL = DATA / "model/Qwen3.5-35B-A3B"; LAYERS = DATA / "moe_as_ivf/layers"
HIDDEN, INTER, E, NK = 2048, 512, 256, 256 * 512
N_ALL = 32 * 4096

def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="*", default=[0, 20, 39])
    ap.add_argument("--neurons", type=int, default=100)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smax", type=float, default=0.05)
    ap.add_argument("--grid", type=int, default=1001)
    args = ap.parse_args()
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    rng = np.random.default_rng(args.seed)
    s_grid = torch.linspace(0.0, args.smax, args.grid, device="cuda", dtype=torch.float32)
    all_rows = []
    for l in args.layers:
        key = f"model.language_model.layers.{l}.mlp"
        G = get_tensor(idx, f"{key}.experts.gate_up_proj")[:, :INTER].reshape(NK, HIDDEN).to("cuda", torch.float32)
        alive = (G.norm(dim=1) > 0.1).nonzero().flatten()
        pick = alive[torch.randperm(len(alive), device="cuda", generator=torch.Generator(device="cuda").manual_seed(args.seed))[:args.neurons]]
        Gs = G[pick].contiguous()
        Xmm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
        tok = rng.permutation(N_ALL)[:args.tokens]
        X = torch.from_numpy(np.ascontiguousarray(Xmm[tok])).to("cuda", torch.float32)
        rels=[]; cors=[]; bests=[]; nvalid=0
        with torch.inference_mode():
            Y = F.linear(X, Gs)
            for j in range(args.neurons):
                y = Y[:, j]
                vals, ii = torch.topk(y, args.K, largest=True, sorted=False)
                w = torch.softmax(vals, dim=0)
                xmean = (w[:, None] * X[ii]).sum(0)
                z = X @ xmean
                mask = y > 0.5
                if int(mask.sum()) < 10: continue
                ym = y[mask]; zm = z[mask]
                # grid search s minimizing sum (y - exp(y - s z))^2
                r = ym[:, None] - zm[:, None] * s_grid[None, :]
                pred = torch.exp(r.clamp(-30, 30))
                losses = ((ym[:, None] - pred) ** 2).sum(0)
                bi = int(losses.argmin().item())
                s_best = float(s_grid[bi].item())
                pred_y = torch.exp((ym - s_best * zm).clamp(-30, 30))
                rel = float((pred_y - ym).norm() / ym.norm().clamp_min(1e-12))
                cor = float(F.cosine_similarity(pred_y, ym, dim=0))
                rels.append(rel); cors.append(cor); bests.append(s_best); nvalid += 1
        rels=np.array(rels); cors=np.array(cors); bests=np.array(bests)
        row={"layer":l,"K":args.K,"valid":nvalid,
             "rel_mean":float(rels.mean()),"rel_median":float(np.median(rels)),
             "cos_mean":float(cors.mean()),"cos_median":float(np.median(cors)),
             "s_median":float(np.median(bests)),"s_min":float(bests.min()),"s_max":float(bests.max()),
             "s_at_max":int((bests >= args.smax*0.999).sum())}
        all_rows.append(row)
        print(f"L{l:02d} K={args.K}: valid={nvalid} rel_med={row['rel_median']:.4f} "
              f"cos_med={row['cos_median']:.4f} s_med={row['s_median']:.4g} "
              f"s_max={row['s_max']:.4g} hinmax={row['s_at_max']}", flush=True)
        del G, Gs, X, Y
        torch.cuda.empty_cache()
    (ROOT/"exam/tune/results/exam14_direct.json").write_text(json.dumps(all_rows, indent=2))

if __name__ == "__main__": main()
