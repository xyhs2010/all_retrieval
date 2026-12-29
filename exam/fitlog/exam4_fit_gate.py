"""Fit exam0 gate1_proj/bias for layer38 on 31 training samples from captured x38."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
X38 = DATA / "fitlog/exam4/cache/x38_main.npy"
OUT = DATA / "fitlog/exam4/layer_38"
RES = ROOT / "exam/fitlog/results_exam4_gate38.json"
HIDDEN, INTER, N_EXPERTS = 2048, 512, 256
NK = N_EXPERTS * INTER
VAL_S = 7
LAM_REL = 0.0003
BATCH = 64

sys.path.insert(0, str(ROOT / "exam/fitlog"))
import exam0_all as ea


def main():
    t0 = time.time()
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.38.mlp.experts.gate_up_proj"
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        gu = f.get_tensor(key).to("cuda", torch.bfloat16)[:, :INTER]
    G = gu.reshape(NK, HIDDEN).float().contiguous()
    del gu
    xall = np.load(X38, mmap_mode="r")
    parts = [np.array(xall[s])[:4095] for s in range(len(xall)) if s != VAL_S]
    x_tr = torch.from_numpy(np.concatenate(parts)).to("cuda", torch.float32).reshape(-1, HIDDEN)
    x_va = torch.from_numpy(np.array(xall[VAL_S])[:4095]).to("cuda", torch.float32)
    print(f"loaded: train tokens={len(x_tr)} x={len(x_va)} t={time.time()-t0:.1f}s", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    W_mm = np.lib.format.open_memmap(OUT / "gate1_proj.npy", mode="w+", dtype=np.float32,
                                     shape=(NK, HIDDEN))
    b_mm = np.lib.format.open_memmap(OUT / "bias.npy", mode="w+", dtype=np.float32, shape=(NK,))
    cnt_mm = np.lib.format.open_memmap(OUT / "train_count.npy", mode="w+", dtype=np.int32, shape=(NK,))
    vwr_mm = np.lib.format.open_memmap(OUT / "val_wrel.npy", mode="w+", dtype=np.float32, shape=(NK,))
    vc_mm = np.lib.format.open_memmap(OUT / "val_count.npy", mode="w+", dtype=np.int32, shape=(NK,))
    for st in range(0, NK, BATCH):
        en = min(st + BATCH, NK)
        W, bias, counts, val_wrel, val_cnt = ea.fit_batch(x_tr, x_va, G[st:en], LAM_REL)
        W_mm[st:en] = W.cpu().numpy()
        b_mm[st:en] = bias.cpu().numpy()
        cnt_mm[st:en] = counts.cpu().numpy()
        vwr_mm[st:en] = val_wrel.cpu().numpy()
        vc_mm[st:en] = val_cnt.cpu().numpy()
        if (st // BATCH) % 32 == 0 or en == NK:
            el = time.time() - t0
            print(f"{en:6d}/{NK} elapsed={el:.1f}s eta={(NK-en)*el/en:.0f}s", flush=True)
    for a in (W_mm, b_mm, cnt_mm, vwr_mm, vc_mm):
        a.flush()
    cnt = np.array(cnt_mm)
    vwr = np.array(vwr_mm, dtype=np.float64)
    vc = np.array(vc_mm)
    stats = {}
    for name, sel in [("all", np.ones(NK, bool)), ("cnt>=2048", cnt >= 2048),
                      ("cnt>=4096", cnt >= 4096)]:
        v = vwr[sel & (vc > 0)]
        v = v[np.isfinite(v)]
        stats[name] = {"neurons": int(sel.sum()), "val_valid": int(len(v)),
                       "mean": float(v.mean()) if len(v) else None,
                       "median": float(np.median(v)) if len(v) else None}
    print(json.dumps(stats, indent=2), flush=True)
    RES.write_text(json.dumps({"layer": 38, "lam_rel": LAM_REL, "stats": stats}, indent=2))


if __name__ == "__main__":
    main()
