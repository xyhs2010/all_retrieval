"""log exam0: val error vs training sample count (same 10 neurons, ridge swept per size)."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
MODEL = ROOT / "data/model/Qwen3.5-35B-A3B"
X8 = ROOT / "data/moe_as_ivf/layers/layer_39.npy"
XEX = ROOT / "data/fitlog/exam0/x_layer39_extra.npy"
RES = ROOT / "exam/fitlog/results_exam0_curve.json"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
VAL_S, THR = 7, 0.7
SIZES = [1, 2, 4, 7, 14, 21, 28, 31]
SEEDS = [0, 1, 2]
LAMS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]


def load_gate(ids):
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp.experts.gate_up_proj"
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        gu = f.get_tensor(key).to("cuda", torch.float32)[:, :INTER].reshape(NK, HIDDEN)
    return gu[ids].contiguous()


def eval_w_rel(xm_va, w_va, y_va, y2_va, W, b):
    pred = xm_va @ W + b
    return float((w_va * (y_va - pred).pow(2)).sum() / y2_va)


def main():
    base = json.load(open(ROOT / "exam/fitlog/results_exam0.json"))
    ids = np.array([r["neuron"] for r in base["neurons"]])
    ids_t = torch.from_numpy(ids)
    x8 = np.load(X8, mmap_mode="r")
    xex = np.load(XEX, mmap_mode="r")
    samples = [np.array(x8[s]) for s in range(len(x8))] + [np.array(xex[s]) for s in range(len(xex))]
    x_va = torch.from_numpy(samples[VAL_S]).to("cuda", torch.float32)
    pool = [s for s in range(len(samples)) if s != VAL_S]
    G = load_gate(ids_t)

    # precompute val masked tensors per neuron
    val_data = []
    for j in range(len(ids)):
        a = x_va @ G[j]
        m = a > THR
        xm, am = x_va[m], a[m]
        y = am.log()
        val_data.append((xm, am, y, (am * y.pow(2)).sum()))

    # per (size, seed) mean over neurons for each lam
    table = {}
    for n in SIZES:
        vals = np.zeros((len(SEEDS), len(ids), len(LAMS)))
        for sd_i, seed in enumerate(SEEDS):
            order = pool.copy()
            np.random.RandomState(seed).shuffle(order)
            sel = order[:n]
            x_tr = torch.stack([torch.from_numpy(samples[s]) for s in sel]).to(
                "cuda", torch.float32).reshape(-1, HIDDEN)
            for j in range(len(ids)):
                a = x_tr @ G[j]
                m = a > THR
                xm, am = x_tr[m], a[m]
                y = am.log()
                w = am
                ws = w.sum()
                xbar = (w @ xm) / ws
                ybar = (w @ y) / ws
                xc, yc = xm - xbar, y - ybar
                Cxx = ((xc * w[:, None]).T @ xc).double().cpu() / ws.item()
                Cxy = ((xc * w[:, None]).T @ yc).double().cpu() / ws.item()
                ev, V = torch.linalg.eigh(Cxx)
                VtCxy = V.T @ Cxy
                scale = float(Cxx.trace() / Cxx.shape[0])
                xb, yb = xbar.double().cpu(), float(ybar.item())
                xm_va, w_va, y_va, y2_va = val_data[j]
                for li, lam in enumerate(LAMS):
                    W = (V @ (VtCxy / (ev + lam * scale))).float()
                    b = torch.tensor(yb - float(xb @ W.double()), dtype=torch.float32, device="cuda")
                    vals[sd_i, j, li] = eval_w_rel(xm_va, w_va, y_va, y2_va, W.to("cuda"), b)
            print(f"size={n:2d} seed={seed} done", flush=True)
        # mean over seeds & neurons
        mean_lam = vals.mean(axis=(0, 1))
        bi = int(mean_lam.argmin())
        table[n] = {"mean_by_lam": {str(l): float(mean_lam[k]) for k, l in enumerate(LAMS)},
                    "best_lam": LAMS[bi], "best_mean_w_rel": float(mean_lam[bi]),
                    "per_seed_best": [float(vals[s, :, bi].mean()) for s in range(len(SEEDS))]}
        print(f"size={n:2d} best lam={LAMS[bi]:g}: mean val w_rel={mean_lam[bi]:.4f} "
              f"(seed means {[round(float(vals[s,:,bi].mean()),4) for s in range(len(SEEDS))]})",
              flush=True)
    RES.write_text(json.dumps({"sizes": SIZES, "seeds": SEEDS, "lams": LAMS,
                               "table": {str(k): v for k, v in table.items()}}, indent=2))


if __name__ == "__main__":
    main()
