"""One-layer MoE sparse loss experiment."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
LAYERS = DATA / "moe_as_ivf/layers"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
OUT = ROOT / "exam/one_layer_sparse_loss/results"

N_LAYERS, N_SAMPLES, SEQ_LEN, HIDDEN = 40, 32, 4096, 2048
N_EXPERTS, INTER = 256, 512
N_ROUTED = N_EXPERTS * INTER
M = N_ROUTED + INTER
N = N_SAMPLES * SEQ_LEN
BATCH = 1024
KS = (256, 512, 1024, 2048)
HIST_SAMPLE = 512
LOG_MIN, LOG_MAX, HIST_BINS = -10.0, 6.0, 160


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def load_layer(idx, l):
    pre = f"model.language_model.layers.{l}.mlp"
    gu = get_tensor(idx, f"{pre}.experts.gate_up_proj").to("cuda", torch.float32)
    g_r = gu[:, :INTER, :].reshape(N_ROUTED, HIDDEN)
    u_r = gu[:, INTER:, :].reshape(N_ROUTED, HIDDEN)
    del gu
    sg = get_tensor(idx, f"{pre}.shared_expert.gate_proj.weight").to("cuda", torch.float32)
    su = get_tensor(idx, f"{pre}.shared_expert.up_proj.weight").to("cuda", torch.float32)
    G = torch.cat([g_r, sg], 0)
    U = torch.cat([u_r, su], 0)
    del g_r, u_r, sg, su
    dr = get_tensor(idx, f"{pre}.experts.down_proj").to("cuda", torch.float32)
    d_r = dr.permute(1, 0, 2).reshape(HIDDEN, N_ROUTED)
    del dr
    sd = get_tensor(idx, f"{pre}.shared_expert.down_proj.weight").to("cuda", torch.float32)
    D = torch.cat([d_r, sd], 1)
    del d_r, sd
    rw = get_tensor(idx, f"{pre}.gate.weight").to("cuda", torch.float32)
    sw = get_tensor(idx, f"{pre}.shared_expert_gate.weight").to("cuda", torch.float32)
    return G.contiguous(), U.contiguous(), D.contiguous(), rw, sw


def score_hist(Xf, G, U):
    idxs = np.arange(0, N, N // HIST_SAMPLE)
    xs = torch.from_numpy(np.array(Xf[idxs])).float().to("cuda")
    pos = torch.zeros(HIST_BINS, dtype=torch.float64)
    neg = torch.zeros(HIST_BINS, dtype=torch.float64)
    n_tot = n_pos = n_neg = n_zero = 0
    sum_v = abs_sum = sq_sum = 0.0
    mn, mx = float("inf"), -float("inf")
    for st in range(0, len(xs), 128):
        xb = xs[st:st + 128]
        d = F.silu(F.linear(xb, G))
        d.mul_(F.linear(xb, U))
        pos_mask = d > 0
        neg_mask = d < 0
        n_tot += d.numel()
        n_pos += int(pos_mask.sum())
        n_neg += int(neg_mask.sum())
        n_zero += int((d == 0).sum())
        sum_v += float(d.sum())
        abs_sum += float(d.abs().sum())
        sq_sum += float(d.square().sum())
        mn = min(mn, float(d.min()))
        mx = max(mx, float(d.max()))
        loga = torch.log10(d.abs().clamp_(1e-10, 1e6))
        pos += torch.histc(loga[pos_mask], bins=HIST_BINS, min=LOG_MIN, max=LOG_MAX).cpu().double()
        neg += torch.histc(loga[neg_mask], bins=HIST_BINS, min=LOG_MIN, max=LOG_MAX).cpu().double()
    mean = sum_v / n_tot
    std = max(sq_sum / n_tot - mean * mean, 0.0) ** 0.5
    return {
        "sample_tokens": int(len(xs)),
        "mean": mean,
        "std": std,
        "abs_mean": abs_sum / n_tot,
        "min": mn,
        "max": mx,
        "pos_frac": n_pos / n_tot,
        "neg_frac": n_neg / n_tot,
        "zero_frac": n_zero / n_tot,
        "hist_pos": pos.tolist(),
        "hist_neg": neg.tolist(),
    }


def summarize(acc):
    mean = float(acc.mean())
    med = float(np.median(acc))
    p95 = float(np.percentile(acc, 95))
    return mean, med, p95


def process_layer(idx, l):
    t0 = time.time()
    G, U, D, rw, sw = load_layer(idx, l)
    X = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r")
    Xf = X.reshape(N, HIDDEN)
    hist = score_hist(Xf, G, U)

    all_acc = {k: np.empty(N, np.float32) for k in ("abs", "rel", "cos")}
    top_acc = {k: {kk: np.empty(N, np.float32) for kk in ("abs", "rel", "cos", "mass")} for k in KS}

    with torch.inference_mode():
        for st in range(0, N, BATCH):
            en = min(st + BATCH, N)
            b = en - st
            x = torch.from_numpy(np.array(Xf[st:en])).float().to("cuda")
            dist = F.silu(F.linear(x, G))
            dist.mul_(F.linear(x, U))
            raw_y = F.linear(dist, D)

            order = dist.abs().topk(max(KS), dim=-1).indices
            vals = dist.gather(1, order)
            abs_sum = dist.abs().sum(-1).clamp_min(1e-12)
            cum = vals.abs().cumsum(1)
            masses = {k: cum[:, k - 1] / abs_sum for k in KS}
            tmp = torch.empty_like(dist)
            yks = {}
            for k in KS:
                tmp.zero_()
                tmp.scatter_(1, order[:, :k], vals[:, :k])
                yks[k] = F.linear(tmp, D)
            del tmp, order, vals, cum

            p = torch.softmax(F.linear(x, rw), dim=-1)
            sw_v = torch.sigmoid(F.linear(x, sw))
            dist.view(b, N_EXPERTS + 1, INTER)[:, :N_EXPERTS].mul_(p.unsqueeze(-1))
            dist.view(b, N_EXPERTS + 1, INTER)[:, N_EXPERTS].mul_(sw_v)
            gt = F.linear(dist, D)

            gt_norm = gt.norm(dim=-1).clamp_min(1e-12)
            raw_norm = raw_y.norm(dim=-1).clamp_min(1e-12)
            y_all = raw_y * (gt_norm / raw_norm).unsqueeze(1)
            err = y_all - gt
            abs_e = err.norm(dim=-1)
            out = torch.stack([abs_e, abs_e / gt_norm, (y_all * gt).sum(-1) / (gt_norm * gt_norm)], 1).cpu().numpy()
            all_acc["abs"][st:en], all_acc["rel"][st:en], all_acc["cos"][st:en] = out.T

            for k in KS:
                yk = yks[k]
                yk = yk * (gt_norm / yk.norm(dim=-1).clamp_min(1e-12)).unsqueeze(1)
                err = yk - y_all
                abs_e = err.norm(dim=-1)
                out = torch.stack([
                    abs_e,
                    abs_e / gt_norm,
                    (yk * y_all).sum(-1) / (gt_norm * gt_norm),
                    masses[k],
                ], 1).cpu().numpy()
                acc = top_acc[k]
                acc["abs"][st:en], acc["rel"][st:en], acc["cos"][st:en], acc["mass"][st:en] = out.T
            del yks

    all_row = {"layer": l}
    for k in ("abs", "rel", "cos"):
        all_row[f"{k}_mean"], all_row[f"{k}_median"], all_row[f"{k}_p95"] = summarize(all_acc[k])
    top_rows = []
    for k in KS:
        row = {"layer": l, "k": k}
        for kk in ("abs", "rel", "cos", "mass"):
            row[f"{kk}_mean"], row[f"{kk}_median"], row[f"{kk}_p95"] = summarize(top_acc[k][kk])
        top_rows.append(row)

    del G, U, D, rw, sw
    torch.cuda.empty_cache()
    print(
        f"layer {l:02d} ({time.time() - t0:.1f}s): "
        f"all rel={all_row['rel_mean']:.4f} abs={all_row['abs_mean']:.4f} cos={all_row['cos_mean']:.4f} | "
        + " ".join(f"k{r['k']}:rel={r['rel_mean']:.4f}" for r in top_rows),
        flush=True,
    )
    return hist, all_row, top_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    layers = [int(a) for a in sys.argv[1:]] or list(range(N_LAYERS))

    hist_path = OUT / "score_hist.json"
    hist_doc = {
        "config": {
            "hist_type": "sign x log10(|dist|)",
            "log10_edges": np.linspace(LOG_MIN, LOG_MAX, HIST_BINS + 1).tolist(),
            "sample_tokens": HIST_SAMPLE,
        },
        "layers": [],
    }
    f_all = open(OUT / "errors_all.csv", "w")
    f_top = open(OUT / "errors_topk.csv", "w")
    all_cols = ["layer", "abs_mean", "abs_median", "abs_p95", "rel_mean", "rel_median", "rel_p95", "cos_mean"]
    top_cols = ["layer", "k", "abs_mean", "abs_median", "abs_p95", "rel_mean", "rel_median", "rel_p95",
                "cos_mean", "mass_mean", "mass_median", "mass_p95"]
    f_all.write(",".join(all_cols) + "\n")
    f_top.write(",".join(top_cols) + "\n")

    for l in layers:
        hist, all_row, top_rows = process_layer(idx, l)
        hist["layer"] = l
        hist_doc["layers"].append(hist)
        hist_path.write_text(json.dumps(hist_doc))
        f_all.write(",".join(str(all_row.get(c, "")) for c in all_cols) + "\n")
        for row in top_rows:
            f_top.write(",".join(str(row.get(c, "")) for c in top_cols) + "\n")
        f_all.flush()
        f_top.flush()
    f_all.close()
    f_top.close()


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    main()
