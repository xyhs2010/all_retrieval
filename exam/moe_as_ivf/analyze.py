"""Construct normalized cluster centers per layer and measure top-8 overlap
between router experts and nearest cluster centers."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
LAYERS = DATA / "moe_as_ivf/layers"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
OUT = ROOT / "exam/moe_as_ivf/results"
N_LAYERS, N_EXPERTS, N_SAMPLES, SEQ_LEN, HIDDEN, TOPK, INTER = 40, 256, 32, 4096, 2048, 8, 512
BATCH = 8192
DEV = "cuda:0"


def center(rows):
    """rows: (..., 512, 2048) fp32 -> normalized center (..., 2048) and norm_ratio (...,)."""
    m = rows.mean(dim=-2)
    s = rows.norm(dim=-1).mean(dim=-1)
    m_norm = m.norm(dim=-1)
    c = m * (s / m_norm).unsqueeze(-1)
    return c, m_norm / s


def load_weights():
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    return idx


def get_tensor(idx, key):
    fn = MODEL / idx[key]
    with safe_open(str(fn), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx = load_weights()
    per_layer = []
    for l in range(N_LAYERS):
        pre = f"model.language_model.layers.{l}.mlp"
        gu = get_tensor(idx, f"{pre}.experts.gate_up_proj").float()  # (256, 1024, 2048)
        G, ratio_g = center(gu[:, :INTER, :])
        U, ratio_u = center(gu[:, INTER:, :])
        del gu
        sg = get_tensor(idx, f"{pre}.shared_expert.gate_proj.weight").float()  # (512, 2048)
        su = get_tensor(idx, f"{pre}.shared_expert.up_proj.weight").float()
        _, sratio_g = center(sg)
        _, sratio_u = center(su)
        G, U = G.to(DEV), U.to(DEV)

        X = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r")  # (32, 4096, 2048) fp16
        R = np.load(LAYERS / f"router_topk_{l:02d}.npy", mmap_mode="r")  # (32, 4096, 8) int16
        assert X.shape == (N_SAMPLES, SEQ_LEN, HIDDEN) and R.shape == (N_SAMPLES, SEQ_LEN, TOPK)
        N = N_SAMPLES * SEQ_LEN
        overlaps = np.empty(N, dtype=np.int8)
        Xf = X.reshape(N, HIDDEN)
        Rf = R.reshape(N, TOPK)
        with torch.inference_mode():
            for st in range(0, N, BATCH):
                en = min(st + BATCH, N)
                x = torch.from_numpy(np.ascontiguousarray(Xf[st:en])).to(DEV, non_blocking=True).float()
                r = torch.from_numpy(np.ascontiguousarray(Rf[st:en])).to(DEV, non_blocking=True).long()
                a = x @ G.T
                b = x @ U.T
                nidx = (F.silu(a) * b).topk(TOPK, dim=-1).indices
                overlap = (nidx[:, :, None] == r[:, None, :]).sum(dim=(1, 2))
                overlaps[st:en] = overlap.cpu().numpy()
        ov = overlaps.reshape(N_SAMPLES, SEQ_LEN)
        hist = np.bincount(ov.ravel(), minlength=TOPK + 1).tolist()
        per_sample = ov.mean(axis=1)
        row = {
            "layer": l,
            "overlap_mean": float(ov.mean()),
            "overlap_std": float(ov.std()),
            "overlap_rate": float(ov.mean() / TOPK),
            "full_match_rate": float(hist[TOPK] / N),
            "hist": hist,
            "per_sample_mean": per_sample.tolist(),
            "gate_ratio_min": float(ratio_g.min()),
            "gate_ratio_med": float(ratio_g.median()),
            "up_ratio_min": float(ratio_u.min()),
            "up_ratio_med": float(ratio_u.median()),
            "shared_gate_ratio": float(sratio_g),
            "shared_up_ratio": float(sratio_u),
        }
        per_layer.append(row)
        print(
            f"layer {l:02d}: overlap={row['overlap_mean']:.4f}/8 ({row['overlap_rate']:.3f}) "
            f"full={row['full_match_rate']:.3f} sample_std={per_sample.std():.4f} "
            f"ratio_min g/u={row['gate_ratio_min']:.4f}/{row['up_ratio_min']:.4f}",
            flush=True,
        )
        del G, U
        torch.cuda.empty_cache()

    result = {
        "config": {
            "n_samples": N_SAMPLES, "seq_len": SEQ_LEN, "n_layers": N_LAYERS,
            "n_experts": N_EXPERTS, "topk": TOPK, "intermediate": INTER, "hidden": HIDDEN,
            "fixed_cluster_in_topk": False, "score": "raw silu(mean_gate.x) * (mean_up.x)",
            "random_baseline_overlap": TOPK * TOPK / N_EXPERTS,
        },
        "overall_overlap_mean": float(np.mean([r["overlap_mean"] for r in per_layer])),
        "layers": per_layer,
    }
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2))
    with open(OUT / "per_layer.csv", "w") as f:
        f.write("layer,overlap_mean,overlap_std,overlap_rate,full_match_rate,"
                "gate_ratio_min,up_ratio_min,shared_gate_ratio,shared_up_ratio\n")
        for r in per_layer:
            f.write(f"{r['layer']},{r['overlap_mean']:.6f},{r['overlap_std']:.6f},"
                    f"{r['overlap_rate']:.6f},{r['full_match_rate']:.6f},"
                    f"{r['gate_ratio_min']:.6f},{r['up_ratio_min']:.6f},"
                    f"{r['shared_gate_ratio']:.6f},{r['shared_up_ratio']:.6f}\n")
    print(
        f"overall overlap mean={result['overall_overlap_mean']:.4f}/8 "
        f"(random baseline={result['config']['random_baseline_overlap']:.4f}/8)"
    )
    print("saved", OUT)


if __name__ == "__main__":
    main()
