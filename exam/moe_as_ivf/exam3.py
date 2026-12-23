"""exam3: repeat the initial top-8 overlap experiment, but rank clusters by silu(mean_gate.x) only."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from analyze import (BATCH, DEV, HIDDEN, N_LAYERS, N_SAMPLES, LAYERS, ROOT, SEQ_LEN, TOPK,
                     center, get_tensor, load_weights)

OUT = ROOT / "exam/moe_as_ivf/results/exam3"
N = N_SAMPLES * SEQ_LEN


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx = load_weights()
    orig = {r["layer"]: r for r in json.load(open(ROOT / "exam/moe_as_ivf/results/metrics.json"))["layers"]}
    rows = []
    for l in range(N_LAYERS):
        pre = f"model.language_model.layers.{l}.mlp"
        gu = get_tensor(idx, f"{pre}.experts.gate_up_proj").float()
        G, _ = center(gu[:, :512, :])
        del gu
        G = G.to(DEV)
        X = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r").reshape(N, HIDDEN)
        R = np.load(LAYERS / f"router_topk_{l:02d}.npy", mmap_mode="r").reshape(N, TOPK)
        overlaps = np.empty(N, dtype=np.int8)
        counts = np.zeros(256, dtype=np.int64)
        with torch.inference_mode():
            for st in range(0, N, BATCH):
                en = min(st + BATCH, N)
                x = torch.from_numpy(np.ascontiguousarray(X[st:en])).to(DEV, non_blocking=True).float()
                r = torch.from_numpy(np.ascontiguousarray(R[st:en])).to(DEV, non_blocking=True).long()
                score = F.silu(x @ G.T)
                nidx = score.topk(TOPK, dim=-1).indices
                overlap = (nidx[:, :, None] == r[:, None, :]).sum(dim=(1, 2))
                overlaps[st:en] = overlap.cpu().numpy()
                counts += np.bincount(nidx.cpu().numpy().ravel(), minlength=256)
        ov = overlaps.reshape(N_SAMPLES, SEQ_LEN)
        hist = np.bincount(ov.ravel(), minlength=TOPK + 1).tolist()
        per_sample = ov.mean(axis=1)
        rate = counts / N
        row = {
            "layer": l,
            "overlap_mean": float(ov.mean()),
            "overlap_std": float(ov.std()),
            "overlap_rate": float(ov.mean() / TOPK),
            "full_match_rate": float(hist[TOPK] / N),
            "hist": hist,
            "per_sample_mean": per_sample.tolist(),
            "ivf_max_rate": float(rate.max()),
            "ivf_gt50": int((rate > 0.5).sum()),
            "ivf_neff": float(np.exp(-((counts / counts.sum())[counts > 0] *
                                        np.log((counts / counts.sum())[counts > 0])).sum())),
            "orig_overlap_mean": orig[l]["overlap_mean"],
            "delta": float(ov.mean() - orig[l]["overlap_mean"]),
        }
        rows.append(row)
        print(f"layer {l:02d}: overlap={row['overlap_mean']:.4f}/8 (orig {row['orig_overlap_mean']:.4f}, "
              f"delta {row['delta']:+.4f}) max_rate={row['ivf_max_rate']:.3f} "
              f"gt50={row['ivf_gt50']} neff={row['ivf_neff']:.1f}", flush=True)
        del G
        torch.cuda.empty_cache()
    res = {
        "config": {"score": "silu(mean_gate.x)", "n_samples": N_SAMPLES, "seq_len": SEQ_LEN,
                   "n_experts": 256, "topk": TOPK, "random_baseline_overlap": TOPK * TOPK / 256},
        "overall_overlap_mean": float(np.mean([r["overlap_mean"] for r in rows])),
        "orig_overall_overlap_mean": float(np.mean([r["orig_overlap_mean"] for r in rows])),
        "layers": rows,
    }
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    print(f"overall exam3={res['overall_overlap_mean']:.4f}/8 vs orig={res['orig_overall_overlap_mean']:.4f}/8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
