"""Evaluate train w_rel for all fitted neurons using saved gate1_proj/bias."""
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/root/all_retrieval")
OUT = ROOT / "data/fitlog/exam0_all"
X8 = ROOT / "data/moe_as_ivf/layers/layer_39.npy"
XEX = ROOT / "data/fitlog/exam0/x_layer39_extra.npy"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
VAL_S, THR = 7, 0.7
BATCH = 128


def main():
    import sys
    sys.path.insert(0, str(ROOT / "exam/fitlog"))
    import exam0_all as ea
    x8 = np.load(X8, mmap_mode="r")
    parts = [np.array(x8[s]) for s in range(len(x8)) if s != VAL_S]
    xex = np.load(XEX, mmap_mode="r")
    parts += [np.array(xex[s]) for s in range(len(xex))]
    x_tr = torch.from_numpy(np.concatenate(parts)).to("cuda", torch.float32).reshape(-1, HIDDEN)
    G = ea.load_gate()
    W_mm = np.load(OUT / "gate1_proj.npy", mmap_mode="r")
    b_all = np.load(OUT / "bias.npy")
    cnt = np.load(OUT / "train_count.npy")
    vwr = np.load(OUT / "val_wrel.npy").astype(np.float64)
    vc = np.load(OUT / "val_count.npy")
    twr = np.empty(NK, dtype=np.float32)
    for st in range(0, NK, BATCH):
        en = min(st + BATCH, NK)
        Gb = G[st:en]
        Wb = torch.from_numpy(np.ascontiguousarray(W_mm[st:en])).to("cuda", torch.float32)
        bb = torch.from_numpy(b_all[st:en]).to("cuda", torch.float32)
        A = Gb @ x_tr.T
        P = Wb @ x_tr.T + bb.unsqueeze(1)
        m = A > THR
        w = torch.where(m, A, torch.zeros_like(A))
        y = torch.where(m, torch.log(A.clamp_min(1e-9)), torch.zeros_like(A))
        num = (w * (y - P).pow(2)).sum(1)
        den = (w * y.pow(2)).sum(1)
        t = torch.where(den > 0, num / den, torch.full_like(den, float("nan")))
        twr[st:en] = t.cpu().numpy()
        if (st // BATCH) % 32 == 0 or en == NK:
            print(f"{en}/{NK}", flush=True)
    np.save(OUT / "train_wrel.npy", twr)

    def stats(a, sel):
        v = a.astype(np.float64)[sel & np.isfinite(a)]
        return {"neurons": int(sel.sum()), "valid": int(len(v)),
                "mean": float(v.mean()) if len(v) else None,
                "median": float(np.median(v)) if len(v) else None,
                "p10": float(np.percentile(v, 10)) if len(v) else None,
                "p90": float(np.percentile(v, 90)) if len(v) else None}
    out = {}
    for name, sel in [("all", np.ones(NK, bool)), ("cnt>=512", cnt >= 512),
                      ("cnt>=2048", cnt >= 2048), ("cnt>=4096", cnt >= 4096)]:
        out[name] = {"train": stats(twr, sel),
                     "val": stats(vwr, sel & (vc > 0))}
    print(json.dumps(out, indent=2))
    (ROOT / "exam/fitlog/results_exam0_all_train.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
