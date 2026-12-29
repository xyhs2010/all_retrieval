"""log exam0 v2: same 10 neurons, train on 31 samples (all but val sample 7), ridge sweep."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
MODEL = ROOT / "data/model/Qwen3.5-35B-A3B"
X8 = ROOT / "data/moe_as_ivf/layers/layer_39.npy"
XEX = ROOT / "data/fitlog/exam0/x_layer39_extra.npy"
OUT = ROOT / "data/fitlog/exam0_v2"
BASE = ROOT / "exam/fitlog/results_exam0.json"
RES = ROOT / "exam/fitlog/results_exam0_v2.json"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
VAL_S, THR = 7, 0.7
LAMS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]


def load_gate(ids):
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp.experts.gate_up_proj"
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        gu = f.get_tensor(key).to("cuda", torch.float32)[:, :INTER].reshape(NK, HIDDEN)
    return gu[ids].contiguous()


def fit_sweep(x, a, lams):
    m = a > THR
    xm, am = x[m], a[m]
    y = am.log()
    w = am
    ws = w.sum()
    xbar = (w @ xm) / ws
    ybar = (w @ y) / ws
    xc, yc = xm - xbar, y - ybar
    Cxx = ((xc * w[:, None]).T @ xc).double().cpu() / ws.item()
    Cxy = ((xc * w[:, None]).T @ yc).double().cpu() / ws.item()
    s, V = torch.linalg.eigh(Cxx)
    VtCxy = V.T @ Cxy
    scale = float(Cxx.trace() / Cxx.shape[0])
    xb, yb = xbar.double().cpu(), float(ybar.item())
    return {lam: (V @ (VtCxy / (s + lam * scale))).float() for lam in lams}, xb, yb


def val_metrics(x, a, W, b):
    m = a > THR
    xm, am = x[m], a[m]
    y = am.log()
    pred = xm @ W + b
    return {"n": int(m.sum().item()),
            "w_rel": float((am * (y - pred).pow(2)).sum() / (am * y.pow(2)).sum()),
            "rel": float((y - pred).pow(2).sum() / y.pow(2).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", type=float, nargs="+", default=LAMS)
    args = ap.parse_args()
    base = json.load(open(BASE))
    rows = base["neurons"]
    ids = np.array([r["neuron"] for r in rows])
    base_map = {r["neuron"]: r["val"] for r in rows}

    x8 = np.load(X8, mmap_mode="r")
    parts = [np.array(x8[s]) for s in range(len(x8)) if s != VAL_S]
    if XEX.exists():
        xex = np.load(XEX, mmap_mode="r")
        parts += [np.array(xex[s]) for s in range(len(xex))]
        print(f"extra samples loaded: {len(xex)}", flush=True)
    n_tr_s = len(parts)
    x_tr = torch.from_numpy(np.concatenate(parts)).to("cuda", torch.float32).reshape(-1, HIDDEN)
    x_va = torch.from_numpy(np.array(x8[VAL_S])).to("cuda", torch.float32)
    print(f"train tokens={len(x_tr)} ({n_tr_s} samples), val tokens={len(x_va)}", flush=True)
    G = load_gate(torch.from_numpy(ids))

    fits, val_a, rows_out = [], [], []
    for j, i in enumerate(ids):
        a_tr = x_tr @ G[j]
        a_va = x_va @ G[j]
        Ws, xb, yb = fit_sweep(x_tr, a_tr, args.lams)
        fits.append((Ws, xb, yb))
        val_a.append(a_va)
        rec = {"neuron": int(i), "base_val_w_rel": base_map[int(i)]["w_rel"], "val": {}}
        for lam in args.lams:
            W = Ws[lam].to("cuda")
            b = torch.tensor(float(yb - xb @ Ws[lam].double()), dtype=torch.float32, device="cuda")
            rec["val"][str(lam)] = val_metrics(x_va, a_va, W, b)
        rows_out.append(rec)
        print(f"neuron {i:6d} base={rec['base_val_w_rel']:.4f} " +
              " ".join(f"{lam}:{rec['val'][str(lam)]['w_rel']:.4f}" for lam in args.lams), flush=True)

    best_lam = min(args.lams, key=lambda lam: np.mean([r["val"][str(lam)]["w_rel"] for r in rows_out]))
    mean_base = np.mean([r["base_val_w_rel"] for r in rows_out])
    mean_best = np.mean([r["val"][str(best_lam)]["w_rel"] for r in rows_out])
    print(f"BEST lam={best_lam}: mean val w_rel {mean_base:.4f} -> {mean_best:.4f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    Ws_all, bs = [], []
    for j, i in enumerate(ids):
        Ws, xb, yb = fits[j]
        W = Ws[best_lam]
        b = float(yb - xb @ W.double())
        Ws_all.append(W.numpy())
        bs.append(b)
        # overwrite per-neuron val metric at best lam with train summary too
        rows_out[j]["best_lam"] = best_lam
    np.save(OUT / "gate1_proj.npy", np.stack(Ws_all))
    np.save(OUT / "bias.npy", np.array(bs, dtype=np.float32))
    RES.write_text(json.dumps({"train_samples": n_tr_s, "val_sample": VAL_S,
                               "best_lam": best_lam, "lams": args.lams,
                               "mean_val_w_rel": {"base": float(mean_base), "best": float(mean_best)},
                               "neurons": rows_out}, indent=2))


if __name__ == "__main__":
    main()
