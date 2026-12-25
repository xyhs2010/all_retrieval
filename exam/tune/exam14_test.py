"""exam14 probe: for sample neurons, x_mean over topK x by g.x, fit log_w = g - s*x_mean to log(g.x)."""
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
LAYERS = DATA / "moe_as_ivf/layers"
OUT = ROOT / "exam/tune/results/exam14_probe.json"
HIDDEN, INTER, E, NK = 2048, 512, 256, 256 * 512
N_ALL = 32 * 4096


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def fit_affine(y, ly):
    # y, ly 1D tensors on GPU
    n = y.numel()
    sy = y.sum(); sy2 = (y * y).sum(); sl = ly.sum(); syl = (y * ly).sum()
    det = n * sy2 - sy * sy
    if abs(float(det)) < 1e-9:
        return 0.0, float(sl / n)
    a = (n * syl - sy * sl) / det
    b = (sy2 * sl - sy * syl) / det
    return float(a), float(b)


def main():
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="*", default=[0, 20, 39])
    ap.add_argument("--neurons", type=int, default=100)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--ks", type=int, nargs="*", default=[16, 64, 256])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    rng = np.random.default_rng(args.seed)
    rows = []
    for l in args.layers:
        key = f"model.language_model.layers.{l}.mlp"
        gu = get_tensor(idx, f"{key}.experts.gate_up_proj")
        G = gu[:, :INTER].reshape(NK, HIDDEN).to("cuda", torch.float32)
        del gu
        gn = G.norm(dim=1)
        alive = (gn > 0.1).nonzero().flatten()
        pick = alive[torch.randperm(len(alive), device="cuda", generator=torch.Generator(device="cuda").manual_seed(args.seed))[:args.neurons]]
        Gs = G[pick].contiguous()  # (M, H)
        Xmm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
        tok = rng.permutation(N_ALL)[:args.tokens]
        X = torch.from_numpy(np.ascontiguousarray(Xmm[tok])).to("cuda", torch.float32)  # (N, H)
        with torch.inference_mode():
            Y = F.linear(X, Gs)  # (N, M): y = x . g
            for K in args.ks:
                improved = 0; improved_nb = 0; rmses=[]; rmses_aff=[]; rmses_nb=[]; ss=[]; xmnorms=[]; valid=0
                for j in range(args.neurons):
                    y = Y[:, j]
                    vals, ii = torch.topk(y, K, largest=True, sorted=False)
                    w = torch.softmax(vals, dim=0)
                    xmean = (w[:, None] * X[ii]).sum(0)
                    z = X @ xmean
                    mask = y > 0.5
                    if int(mask.sum()) < 10:
                        continue
                    ym = y[mask]; zm = z[mask]; lm = torch.log(ym.clamp_min(1e-12))
                    s = float((zm * (ym - lm)).sum() / zm.pow(2).sum().clamp_min(1e-12))
                    pred = ym - s * zm
                    rmse_s = float((pred - lm).pow(2).mean().sqrt())
                    a, b = fit_affine(ym, lm)
                    rmse_aff = float(((a * ym + b) - lm).pow(2).mean().sqrt())
                    a0 = float((ym * lm).sum() / ym.pow(2).sum().clamp_min(1e-12))
                    rmse_nb = float(((a0 * ym) - lm).pow(2).mean().sqrt())
                    rmses.append(rmse_s); rmses_aff.append(rmse_aff); rmses_nb.append(rmse_nb); ss.append(s)
                    xmnorms.append(float(xmean.norm())); valid += 1
                    if rmse_s < rmse_aff:
                        improved += 1
                    if rmse_s < rmse_nb:
                        improved_nb += 1
                rmses=np.array(rmses); rmses_aff=np.array(rmses_aff); rmses_nb=np.array(rmses_nb); ss=np.array(ss); xmnorms=np.array(xmnorms)
                row = {"layer": l, "K": K, "valid": valid,
                       "rmse_s_mean": float(rmses.mean()), "rmse_aff_mean": float(rmses_aff.mean()),
                       "rmse_s_median": float(np.median(rmses)), "rmse_aff_median": float(np.median(rmses_aff)),
                       "improved_frac": float(improved / max(valid,1)),
                       "rmse_nobias_median": float(np.median(rmses_nb)),
                       "improved_nobias_frac": float(improved_nb / max(valid,1)),
                       "s_median": float(np.median(ss)), "s_min": float(ss.min()), "s_max": float(ss.max()),
                       "xmean_norm_median": float(np.median(xmnorms))}
                rows.append(row)
                print(f"L{l:02d} K={K:3d}: valid={valid} rmse_s={row['rmse_s_median']:.4f} "
                      f"vs affine={row['rmse_aff_median']:.4f} vs nobias_aff={row['rmse_nobias_median']:.4f} "
                      f"improved(aff/nb)={row['improved_frac']:.2f}/{row['improved_nobias_frac']:.2f} "
                      f"s_med={row['s_median']:.3g} |xmean|_med={row['xmean_norm_median']:.1f}", flush=True)
        del G, Gs, X, Y
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
