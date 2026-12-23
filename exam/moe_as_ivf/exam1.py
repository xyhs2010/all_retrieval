"""exam1: distributions of the two components silu(mean_gate.x) and mean_up.x."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from analyze import (BATCH, DEV, HIDDEN, N_EXPERTS, N_LAYERS, N_SAMPLES, LAYERS, ROOT, SEQ_LEN,
                     TOPK, center, get_tensor, load_weights)

OUT = ROOT / "exam/moe_as_ivf/results/exam1"
N = N_SAMPLES * SEQ_LEN
QUANTS = [0.1, 1, 5, 25, 50, 75, 95, 99, 99.9]


def stats(v):
    v = v.ravel()
    mean = float(v.mean(dtype=np.float64))
    n = v.size
    s2 = s3 = s4 = 0.0
    neg = 0
    for st in range(0, n, 2_000_000):
        d = v[st:st + 2_000_000].astype(np.float64) - mean
        d2 = d * d
        s2 += float(d2.sum())
        s3 += float((d2 * d).sum())
        s4 += float((d2 * d2).sum())
        neg += int((v[st:st + 2_000_000] < 0).sum())
    var = s2 / n
    std = var ** 0.5
    return {
        "mean": mean,
        "std": float(std),
        "mean_abs_over_std": float(abs(mean) / std) if std > 0 else 0.0,
        "skew": float((s3 / n) / std ** 3) if std > 0 else 0.0,
        "kurtosis": float((s4 / n) / var ** 2) if var > 0 else 0.0,
        "kurtosis_over_normal": float(((s4 / n) / var ** 2) / 3.0) if var > 0 else 0.0,
        "neg_frac": float(neg / n),
        "quantiles": dict(zip([str(q) for q in QUANTS],
                              [float(x) for x in np.percentile(v, QUANTS)])),
        "abs_lt_0.01std": float((np.abs(v) < 0.01 * std).mean()),
        "abs_lt_0.05std": float((np.abs(v) < 0.05 * std).mean()),
        "abs_lt_0.1std": float((np.abs(v) < 0.1 * std).mean()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx = load_weights()
    rows = []
    hist_data = {}
    for l in range(N_LAYERS):
        pre = f"model.language_model.layers.{l}.mlp"
        gu = get_tensor(idx, f"{pre}.experts.gate_up_proj").float()
        G, _ = center(gu[:, :512, :])
        U, _ = center(gu[:, 512:, :])
        del gu
        G, U = G.to(DEV), U.to(DEV)

        X = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r")
        Xf = X.reshape(N, HIDDEN)
        gate_act = np.empty((N, N_EXPERTS), dtype=np.float32)
        up_act = np.empty((N, N_EXPERTS), dtype=np.float32)
        with torch.inference_mode():
            for st in range(0, N, BATCH):
                en = min(st + BATCH, N)
                x = torch.from_numpy(np.ascontiguousarray(Xf[st:en])).to(DEV, non_blocking=True).float()
                gate_act[st:en] = F.silu(x @ G.T).cpu().numpy()
                up_act[st:en] = (x @ U.T).cpu().numpy()

        sg, su = stats(gate_act), stats(up_act)
        row = {"layer": l, "silu_gate": sg, "up": su}
        for name, arr in [("silu_gate", gate_act), ("up", up_act)]:
            lo, hi = np.percentile(arr, [0.1, 99.9])
            r = max(abs(lo), abs(hi))
            edges = np.linspace(-r, r, 201)
            counts, _ = np.histogram(arr, bins=edges)
            hist_data[f"{name}_edges_{l:02d}"] = edges.astype(np.float32)
            hist_data[f"{name}_counts_{l:02d}"] = counts.astype(np.int64)
        rows.append(row)
        print(f"layer {l:02d} | silu_gate mean={sg['mean']:.4f} std={sg['std']:.4f} "
              f"kurt={sg['kurtosis']:.2f} neg={sg['neg_frac']:.3f} | "
              f"up mean={su['mean']:.4f} std={su['std']:.4f} |mean|/std={su['mean_abs_over_std']:.4f} "
              f"kurt={su['kurtosis']:.2f} ({su['kurtosis_over_normal']:.2f}x normal) "
              f"neg={su['neg_frac']:.3f}", flush=True)
        del G, U, gate_act, up_act
        torch.cuda.empty_cache()

    np.savez_compressed(OUT / "hist.npz", **hist_data)
    result = {"n_tokens": N, "n_experts": N_EXPERTS, "layers": rows}
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2))
    with open(OUT / "per_layer.csv", "w") as f:
        f.write("layer,silu_mean,silu_std,silu_kurt,silu_neg,up_mean,up_std,up_abs_mean_over_std,"
                "up_kurt,up_kurt_over_normal,up_skew,up_neg\n")
        for r in rows:
            a, b = r["silu_gate"], r["up"]
            f.write(f"{r['layer']},{a['mean']:.6f},{a['std']:.6f},{a['kurtosis']:.4f},{a['neg_frac']:.6f},"
                    f"{b['mean']:.6f},{b['std']:.6f},{b['mean_abs_over_std']:.6f},{b['kurtosis']:.4f},"
                    f"{b['kurtosis_over_normal']:.4f},{b['skew']:.4f},{b['neg_frac']:.6f}\n")

    # representative raw histograms, log-y to show near-zero density
    sel = [0, 20, 34, 39]
    fig, axes = plt.subplots(len(sel), 2, figsize=(11, 2.6 * len(sel)), constrained_layout=True)
    colors = {"silu_gate": "#2a78d6", "up": "#eb6834"}
    for row_i, l in enumerate(sel):
        for col_i, name in enumerate(["silu_gate", "up"]):
            ax = axes[row_i, col_i]
            edges = hist_data[f"{name}_edges_{l:02d}"]
            counts = hist_data[f"{name}_counts_{l:02d}"]
            centers = (edges[:-1] + edges[1:]) / 2
            width = edges[1] - edges[0]
            ax.bar(centers, counts, width=width, color=colors[name], edgecolor="none")
            ax.set_yscale("log")
            ax.axvline(0, color="#52514e", linewidth=1, linestyle="--")
            ax.set_title(f"layer {l}: {name}")
            ax.set_xlabel("value")
            ax.set_ylabel("count (log)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e5e5e2", linewidth=0.6)
    fig.suptitle("exam1: distributions of cluster-center score components (32×4096 tokens × 256 clusters)")
    fig.savefig(OUT / "hist_representative_layers.png", dpi=150)
    plt.close(fig)

    # summary curves
    layers = [r["layer"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), constrained_layout=True)
    axes[0].plot(layers, [r["up"]["mean_abs_over_std"] for r in rows], color=colors["up"], lw=2)
    axes[0].set_title("|mean(up.x)| / std(up.x) by layer")
    axes[0].set_xlabel("layer"); axes[0].set_ylabel("ratio")
    axes[1].plot(layers, [r["up"]["kurtosis"] for r in rows], color=colors["up"], lw=2)
    axes[1].axhline(3.0, color="#52514e", lw=1, ls="--")
    axes[1].text(layers[-1], 3.0, " normal=3", va="bottom", ha="right", color="#52514e", fontsize=8)
    axes[1].set_title("kurtosis of up.x by layer")
    axes[1].set_xlabel("layer"); axes[1].set_ylabel("kurtosis")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e2", linewidth=0.6)
    fig.savefig(OUT / "summary_by_layer.png", dpi=150)
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
