"""exam14: error vs magnitude of predicted linear(log_w,x) = y - s*z."""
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
    args = ap.parse_args()
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    rng = np.random.default_rng(args.seed)
    bins = [-1e9, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 1e9]
    names = ["<0", "0-0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", ">3"]
    all_preds = []
    for l in args.layers:
        key = f"model.language_model.layers.{l}.mlp"
        G = get_tensor(idx, f"{key}.experts.gate_up_proj")[:, :INTER].reshape(NK, HIDDEN).to("cuda", torch.float32)
        alive = (G.norm(dim=1) > 0.1).nonzero().flatten()
        pick = alive[torch.randperm(len(alive), device="cuda", generator=torch.Generator(device="cuda").manual_seed(args.seed))[:args.neurons]]
        Gs = G[pick].contiguous()
        Xmm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
        tok = rng.permutation(N_ALL)[:args.tokens]
        X = torch.from_numpy(np.ascontiguousarray(Xmm[tok])).to("cuda", torch.float32)
        counts = np.zeros(len(names)); sumsq = np.zeros(len(names)); sumerr = np.zeros(len(names))
        cors = []; slopes = []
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
                ym=y[mask]; zm=z[mask]; lm=torch.log(ym.clamp_min(1e-12))
                s=float((zm*(ym-lm)).sum()/zm.pow(2).sum().clamp_min(1e-12))
                pred=ym - s*zm
                resid=pred-lm
                p=pred.cpu().numpy(); r=resid.cpu().numpy()
                all_preds.append(p[:512])
                for bi in range(len(names)):
                    m=(p>=bins[bi]) & (p<bins[bi+1])
                    counts[bi]+=m.sum(); sumsq[bi]+=(r[m]**2).sum(); sumerr[bi]+=r[m].sum()
                cors.append(float(np.corrcoef(p, lm.cpu().numpy())[0,1]))
        print(f"=== layer {l} (K={args.K}) mean_corr={np.mean(cors):.3f} ===", flush=True)
        for bi,name in enumerate(names):
            if counts[bi]==0: print(f"{name:8s}: count=0"); continue
            rmse=(sumsq[bi]/counts[bi])**0.5; me=sumerr[bi]/counts[bi]
            print(f"{name:8s}: frac={counts[bi]/counts.sum():.3f} rmse={rmse:.3f} bias={me:+.3f}", flush=True)
        del G, Gs, X, Y
        torch.cuda.empty_cache()
    allp=np.concatenate(all_preds)
    print("pred distribution quantiles", np.percentile(allp,[0,1,5,25,50,75,95,99,100]))

if __name__=="__main__": main()
