"""log exam0: per-neuron weighted fit of log(gate_proj·x) by linear(gate1,x)+bias on a>0.7."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
MODEL = ROOT / "data/model/Qwen3.5-35B-A3B"
XFILE = ROOT / "data/moe_as_ivf/layers/layer_39.npy"
OUT = ROOT / "data/fitlog/exam0"
RES = ROOT / "exam/fitlog/results_exam0.json"
HIDDEN, INTER, N_EXPERTS = 2048, 512, 256
NK = N_EXPERTS * INTER
N_SAMPLES = 8
THR = 0.7
MIN_CNT = 2048
N_NEURONS = 10


def load_gate():
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp.experts.gate_up_proj"
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        gu = f.get_tensor(key).to("cuda", torch.float32)
    return gu[:, :INTER].reshape(NK, HIDDEN).contiguous()


def weighted_fit(x, a, lam_rel):
    m = a > THR
    xm, am = x[m], a[m]
    y = am.log()
    w = am
    wsum = w.sum()
    xbar = (w @ xm) / wsum
    ybar = (w @ y) / wsum
    xc, yc = xm - xbar, y - ybar
    Cxx = ((xc * w[:, None]).T @ xc).double().cpu() / wsum.item()
    Cxy = ((xc * w[:, None]).T @ yc).double().cpu() / wsum.item()
    lam = lam_rel * float(Cxx.trace() / Cxx.shape[0])
    W = torch.linalg.solve(Cxx + lam * torch.eye(Cxx.shape[0], dtype=torch.float64), Cxy)
    b = ybar.double().cpu() - xbar.double().cpu() @ W
    return W.float(), b.float()


def metrics(x, a, W, b):
    m = a > THR
    xm, am = x[m], a[m]
    y = am.log()
    pred = xm @ W + b
    w = am
    return {
        "n": int(m.sum().item()),
        "w_rel": float((w * (y - pred).pow(2)).sum() / (w * y.pow(2)).sum()),
        "rel": float((y - pred).pow(2).sum() / y.pow(2).sum()),
        "cos": float(F.cosine_similarity(pred, y, dim=0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam-rel", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    X = np.load(XFILE, mmap_mode="r")
    x_tr = torch.from_numpy(np.array(X[:N_SAMPLES - 1])).to("cuda", torch.float32).reshape(-1, HIDDEN)
    x_va = torch.from_numpy(np.array(X[N_SAMPLES - 1:])).to("cuda", torch.float32).reshape(-1, HIDDEN)
    G = load_gate()

    cnt = torch.zeros(NK, dtype=torch.int64, device="cuda")
    with torch.no_grad():
        for st in range(0, len(x_tr), 256):
            cnt += (F.linear(x_tr[st:st + 256], G) > THR).sum(0)
    eligible = torch.nonzero(cnt >= MIN_CNT).squeeze(1).cpu().numpy()
    print(f"eligible neurons (train count >= {MIN_CNT}): {len(eligible)}/{NK}", flush=True)
    ids = np.sort(np.random.choice(eligible, N_NEURONS, replace=False))

    rows, Ws, bs = [], [], []
    for i in ids:
        g = G[i]
        a_tr = x_tr @ g
        a_va = x_va @ g
        W, b = weighted_fit(x_tr, a_tr, args.lam_rel)
        Wg, bg = W.to("cuda"), b.to("cuda")
        row = {"neuron": int(i), "train": metrics(x_tr, a_tr, Wg, bg),
               "val": metrics(x_va, a_va, Wg, bg)}
        rows.append(row)
        Ws.append(W.numpy())
        bs.append(float(b))
        print(f"neuron {i:6d} tr n={row['train']['n']:5d} w_rel={row['train']['w_rel']:.4f} "
              f"rel={row['train']['rel']:.4f} | va n={row['val']['n']:4d} "
              f"w_rel={row['val']['w_rel']:.4f} rel={row['val']['rel']:.4f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "gate1_proj.npy", np.stack(Ws))
    np.save(OUT / "bias.npy", np.array(bs, dtype=np.float32))
    res = {"layer": 39, "thr": THR, "min_cnt": MIN_CNT, "lam_rel": args.lam_rel,
           "seed": args.seed, "neurons": rows}
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(res, indent=2))
    print(f"mean val w_rel={np.mean([r['val']['w_rel'] for r in rows]):.4f} "
          f"rel={np.mean([r['val']['rel'] for r in rows]):.4f}")


if __name__ == "__main__":
    main()
