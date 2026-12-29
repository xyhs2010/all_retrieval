"""Fit all 131072 layer39 neurons on GPU: weighted LS of log(g·x) on {g·x>0.7}, ridge + Cholesky."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
MODEL = ROOT / "data/model/Qwen3.5-35B-A3B"
X8 = ROOT / "data/moe_as_ivf/layers/layer_39.npy"
XEX = ROOT / "data/fitlog/exam0/x_layer39_extra.npy"
OUT = ROOT / "data/fitlog/exam0_all"
RES = ROOT / "exam/fitlog/results_exam0_all.json"
HIDDEN, INTER, N_EXPERTS = 2048, 512, 256
NK = N_EXPERTS * INTER
VAL_S, THR = 7, 0.7
LAM_REL = 0.0003
BATCH, SBS = 64, 16


def load_gate():
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp.experts.gate_up_proj"
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        gu = f.get_tensor(key).to("cuda", torch.bfloat16)[:, :INTER]
    G = gu.reshape(NK, HIDDEN).float().contiguous()
    del gu
    return G


def fit_batch(x_tr, x_va, Gb, lam_rel, sbs=SBS):
    B = Gb.shape[0]
    A = Gb @ x_tr.T  # (B, N)
    M = A > THR
    counts = M.sum(1).to(torch.int32)
    clist = counts.tolist()
    W = torch.empty(B, HIDDEN, device=x_tr.device, dtype=torch.float32)
    bias = torch.empty(B, device=x_tr.device, dtype=torch.float32)
    for st in range(0, B, sbs):
        en = min(st + sbs, B)
        bs = en - st
        C = torch.zeros(bs, HIDDEN, HIDDEN, device=x_tr.device, dtype=torch.float32)
        Cxy = torch.zeros(bs, HIDDEN, device=x_tr.device, dtype=torch.float32)
        lams = torch.zeros(bs, device=x_tr.device, dtype=torch.float32)
        xbar = torch.zeros(bs, HIDDEN, device=x_tr.device, dtype=torch.float32)
        ybar = torch.zeros(bs, device=x_tr.device, dtype=torch.float32)
        for j in range(st, en):
            jj = j - st
            if clist[j] == 0:
                C[jj].diagonal().fill_(1.0)
                Cxy[jj] = Gb[j] / THR
                ybar[jj] = float(np.log(THR) - 1.0)
                continue
            m = M[j]
            a = A[j][m]
            if clist[j] == 1:
                xm = x_tr[m]
                C[jj].diagonal().fill_(1.0)
                Cxy[jj] = Gb[j] / a[0]
                xbar[jj] = xm[0]
                ybar[jj] = torch.log(a[0])
                continue
            xm = x_tr[m]
            y = torch.log(a)
            w = a
            ws = w.sum()
            xb_ = (w @ xm) / ws
            yb_ = (w @ y) / ws
            xc, yc = xm - xb_, y - yb_
            Cm = (xc * w[:, None]).T @ xc
            Cm = 0.5 * (Cm + Cm.T)
            tr = torch.trace(Cm)
            lam = torch.maximum(lam_rel * tr / HIDDEN, 1e-6 * tr).clamp_min(1e-8)
            a0 = (a * a).sum() / ws
            C[jj] = Cm
            Cxy[jj] = (xc * w[:, None]).T @ yc + lam * (Gb[j] / a0)
            lams[jj] = lam
            xbar[jj] = xb_
            ybar[jj] = yb_
        C.diagonal(dim1=-2, dim2=-1).add_(lams.unsqueeze(1))
        L, info = torch.linalg.cholesky_ex(C)
        Wb = torch.cholesky_solve(Cxy.unsqueeze(-1), L).squeeze(-1)
        bad = (info != 0).nonzero().squeeze(1)
        if bad.numel():
            Wb[bad] = torch.linalg.solve(
                C[bad].double(), Cxy[bad].double().unsqueeze(-1)).squeeze(-1).float()
        bb = ybar - (xbar * Wb).sum(-1)
        W[st:en] = Wb
        bias[st:en] = bb
    A_va = Gb @ x_va.T
    pred_va = W @ x_va.T + bias.unsqueeze(1)
    m_va = A_va > THR
    w_va = torch.where(m_va, A_va, torch.zeros_like(A_va))
    y_va = torch.where(m_va, torch.log(A_va.clamp_min(1e-9)), torch.zeros_like(A_va))
    num = (w_va * (y_va - pred_va).pow(2)).sum(1)
    den = (w_va * y_va.pow(2)).sum(1)
    val_wrel = torch.where(den > 0, num / den, torch.full_like(den, float("nan")))
    return W, bias, counts, val_wrel, m_va.sum(1).to(torch.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam-rel", type=float, default=LAM_REL)
    args = ap.parse_args()
    x8 = np.load(X8, mmap_mode="r")
    parts = [np.array(x8[s]) for s in range(len(x8)) if s != VAL_S]
    xex = np.load(XEX, mmap_mode="r")
    parts += [np.array(xex[s]) for s in range(len(xex))]
    x_tr = torch.from_numpy(np.concatenate(parts)).to("cuda", torch.float32).reshape(-1, HIDDEN)
    x_va = torch.from_numpy(np.array(x8[VAL_S])).to("cuda", torch.float32)
    G = load_gate()
    print(f"loaded: train tokens={len(x_tr)}, val tokens={len(x_va)}, lam_rel={args.lam_rel}",
          flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    W_mm = np.lib.format.open_memmap(OUT / "gate1_proj.npy", mode="w+", dtype=np.float32,
                                     shape=(NK, HIDDEN))
    b_mm = np.lib.format.open_memmap(OUT / "bias.npy", mode="w+", dtype=np.float32, shape=(NK,))
    cnt_mm = np.lib.format.open_memmap(OUT / "train_count.npy", mode="w+", dtype=np.int32, shape=(NK,))
    vwr_mm = np.lib.format.open_memmap(OUT / "val_wrel.npy", mode="w+", dtype=np.float32, shape=(NK,))
    vc_mm = np.lib.format.open_memmap(OUT / "val_count.npy", mode="w+", dtype=np.int32, shape=(NK,))
    t0 = time.time()
    for st in range(0, NK, BATCH):
        en = min(st + BATCH, NK)
        W, bias, counts, val_wrel, val_cnt = fit_batch(x_tr, x_va, G[st:en], args.lam_rel)
        W_mm[st:en] = W.cpu().numpy()
        b_mm[st:en] = bias.cpu().numpy()
        cnt_mm[st:en] = counts.cpu().numpy()
        vwr_mm[st:en] = val_wrel.cpu().numpy()
        vc_mm[st:en] = val_cnt.cpu().numpy()
        if (st // BATCH) % 32 == 0 or en == NK:
            el = time.time() - t0
            print(f"{en:6d}/{NK} elapsed={el:.1f}s rate={en/el:.0f}/s eta={(NK-en)*el/en:.0f}s",
                  flush=True)
    for a in (W_mm, b_mm, cnt_mm, vwr_mm, vc_mm):
        a.flush()
    cnt = np.array(cnt_mm)
    vwr = np.array(vwr_mm, dtype=np.float64)
    vc = np.array(vc_mm)
    stats = {}
    for name, sel in [("all", np.ones(NK, bool)), ("cnt>=512", cnt >= 512),
                      ("cnt>=2048", cnt >= 2048), ("cnt>=4096", cnt >= 4096)]:
        v = vwr[sel & (vc > 0)]
        v = v[np.isfinite(v)]
        stats[name] = {"neurons": int(sel.sum()), "val_valid": int(len(v)),
                       "mean": float(v.mean()) if len(v) else None,
                       "median": float(np.median(v)) if len(v) else None,
                       "p10": float(np.percentile(v, 10)) if len(v) else None,
                       "p90": float(np.percentile(v, 90)) if len(v) else None}
    print(json.dumps(stats, indent=2), flush=True)
    RES.write_text(json.dumps({"lam_rel": args.lam_rel, "train_tokens": int(len(x_tr)),
                               "val_tokens": int(len(x_va)), "time_s": round(time.time() - t0, 1),
                               "stats": stats}, indent=2))


if __name__ == "__main__":
    main()
