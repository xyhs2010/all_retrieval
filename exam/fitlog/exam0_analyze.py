"""log exam0: per-neuron fit bias across y = log(a) bins (a > 0.7)."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
MODEL = ROOT / "data/model/Qwen3.5-35B-A3B"
OUT = ROOT / "data/fitlog/exam0"
RES = ROOT / "exam/fitlog/results_exam0.json"
XFILE = ROOT / "data/moe_as_ivf/layers/layer_39.npy"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
N_SAMPLES = 8
THR = 0.7
EDGES = [-0.357, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 2.0]


def main():
    res = json.load(open(RES))
    ids = [r["neuron"] for r in res["neurons"]]
    W = torch.from_numpy(np.load(OUT / "gate1_proj.npy")).to("cuda", torch.float32)
    b = torch.from_numpy(np.load(OUT / "bias.npy")).to("cuda", torch.float32)
    X = np.load(XFILE, mmap_mode="r")
    x_tr = torch.from_numpy(np.array(X[:N_SAMPLES - 1])).to("cuda", torch.float32).reshape(-1, HIDDEN)
    x_va = torch.from_numpy(np.array(X[N_SAMPLES - 1:])).to("cuda", torch.float32).reshape(-1, HIDDEN)
    wmap = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp.experts.gate_up_proj"
    with safe_open(str(MODEL / wmap[key]), framework="pt", device="cpu") as f:
        G = f.get_tensor(key).to("cuda", torch.float32)[:, :INTER].reshape(NK, HIDDEN)
    Ga = G[ids]
    nb = len(EDGES) - 1

    def bin_stats(x):
        a = F.linear(x, Ga)
        y = torch.log(a.clamp_min(1e-9))
        pred = F.linear(x, W) + b
        r = pred - y
        mask = a > THR
        out = np.zeros((len(ids), nb, 3), dtype=np.float64)  # count, wsum, wsum*r
        for k in range(nb):
            m_k = mask & (y >= EDGES[k]) & (y < EDGES[k + 1])
            cnt = m_k.sum(0).cpu().numpy().astype(float)
            w = torch.where(m_k, a, torch.zeros_like(a))
            ws = w.sum(0).cpu().numpy()
            wr = (w * r).sum(0).cpu().numpy()
            out[:, k] = np.stack([cnt, ws, wr], -1)
        return out

    out = {"edges": EDGES, "neurons": ids, "split": {}}
    for name, x in [("train", x_tr), ("val", x_va)]:
        s = bin_stats(x)  # (N, bins, 3)
        rec = []
        for j, i in enumerate(ids):
            bins = []
            for k in range(nb):
                n, ws, wr = s[j, k]
                bins.append({"n": int(n), "wmean": float(wr / ws) if ws > 0 else None})
            rec.append({"neuron": int(i), "bins": bins})
        out["split"][name] = rec
        print(f"\n== {name} weighted mean residual (pred - y) [n] ==")
        print("neuron  " + " ".join(f"[{EDGES[k]:.2f},{EDGES[k+1]:.2f})".rjust(16) for k in range(nb)))
        for j, i in enumerate(ids):
            cells = []
            for k in range(nb):
                n, ws, wr = s[j, k]
                cells.append(f"{(wr/ws if ws>0 else float('nan')):+.3f} ({int(n):5d})".rjust(16))
            print(f"{i:6d}  " + " ".join(cells))
        # pooled across neurons
        tot = np.nansum(s, axis=0)
        cells = [f"{(tot[k,2]/tot[k,1] if tot[k,1]>0 else float('nan')):+.3f} ({int(tot[k,0]):6d})".rjust(16)
                 for k in range(nb)]
        print("  pool  " + " ".join(cells))
        out["split"][name + "_pooled"] = [
            {"n": int(tot[k, 0]), "wmean": float(tot[k, 2] / tot[k, 1]) if tot[k, 1] > 0 else None}
            for k in range(nb)]
    (ROOT / "exam/fitlog/results_exam0_bias.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
