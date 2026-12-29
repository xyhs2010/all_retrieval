"""exam3: per-token raw linear combo s = g + b*u + c*r vs |w| ranking on significant entries."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from scipy.stats import rankdata

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
OUT = DATA / "softmax/grad_exam2"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
T, L0 = 2048, 30


def get_tensor(key):
    wm = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    with safe_open(str(MODEL / wm[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=39)
    ap.add_argument("--samples", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--taus", type=float, nargs="*", default=[0.05, 0.02, 0.01])
    ap.add_argument("--fit-tokens", type=int, default=256)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    l = args.layer
    x_mm = np.load(OUT / "x.npy", mmap_mode="r")
    w_mm = np.load(OUT / f"w_layer{l:02d}.npy", mmap_mode="r")
    gu = get_tensor(f"model.language_model.layers.{l}.mlp.experts.gate_up_proj")
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    rw = get_tensor(f"model.language_model.layers.{l}.mlp.gate.weight")
    N = len(args.samples) * T
    g = np.empty((N, NK), dtype=np.float32)
    u = np.empty((N, NK), dtype=np.float32)
    r = np.empty((N, NK), dtype=np.float32)
    wabs = np.empty((N, NK), dtype=np.float16)
    row = 0
    for s in args.samples:
        for p0 in range(0, T, 128):
            p1 = p0 + 128
            xt = torch.from_numpy(x_mm[l - L0, s, p0:p1].astype(np.float32))
            g[row:row + 128] = (xt @ G.T).numpy()
            u[row:row + 128] = (xt @ U.T).numpy()
            r[row:row + 128] = (xt @ rw.T).repeat_interleave(INTER, dim=1).numpy()
            wabs[row:row + 128] = np.abs(w_mm[s, p0:p1])
            row += 128
    print(f"features {time.time() - t0:.1f}s N={N}", flush=True)

    def make_targets(tau):
        idxs, tzs = [], []
        for t in range(N):
            idx = np.nonzero(wabs[t] >= tau)[0]
            rk = np.argsort(np.argsort(wabs[t, idx])).astype(np.float32)
            rk -= rk.mean()
            rk /= rk.std() + 1e-12
            idxs.append(idx)
            tzs.append(rk)
        return idxs, tzs

    def eval_sp(a, b, c, idxs, tzs, tok_ids):
        tot = 0.0
        for t in tok_ids:
            idx = idxs[t]
            sc = a * g[t, idx] + b * u[t, idx] + c * r[t, idx]
            rk = rankdata(sc, method="average").astype(np.float32)
            rk -= rk.mean()
            rk /= rk.std() + 1e-12
            tot += float(np.dot(rk, tzs[t]) / len(idx))
        return tot / len(tok_ids)

    fit = np.linspace(0, N - 1, args.fit_tokens).astype(int)
    results = {}
    for tau in args.taus:
        idxs, tzs = make_targets(tau)
        best = (-2, 0.0, 0.0)
        for b in np.linspace(-2, 2, 17):
            for c in np.linspace(-1, 5, 25):
                v = eval_sp(1.0, b, c, idxs, tzs, fit)
                if v > best[0]:
                    best = (v, b, c)
        _, b0, c0 = best
        for b in np.linspace(b0 - 0.25, b0 + 0.25, 11):
            for c in np.linspace(c0 - 0.25, c0 + 0.25, 11):
                v = eval_sp(1.0, b, c, idxs, tzs, fit)
                if v > best[0]:
                    best = (v, b, c)
        _, b, c = best
        sp = eval_sp(1.0, b, c, idxs, tzs, range(N))
        singles = {name: round(eval_sp(*abc, idxs, tzs, range(N)), 4)
                   for name, abc in [("g", (1.0, 0.0, 0.0)), ("u", (0.0, 1.0, 0.0)), ("r", (0.0, 0.0, 1.0))]}
        results[str(tau)] = {"b": round(float(b), 3), "c": round(float(c), 4), "spearman": round(sp, 4),
                             "entries_per_tok": round(float(np.mean([len(i) for i in idxs])), 1),
                             "single": singles}
        print(f"tau={tau}: b={b:.3f} c={c:.3f} sp={sp:.4f} "
              f"entries/tok={results[str(tau)]['entries_per_tok']} single={singles}", flush=True)
    out = {"layer": l, "samples": args.samples, "n_tokens": N, "results": results}
    json.dump(out, open(ROOT / f"exam/grad/exam3_layer{l}.json", "w"), indent=1)
    print(f"ALL DONE {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
