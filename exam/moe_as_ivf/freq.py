"""Compare router vs IVF cluster-center expert selection frequencies."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from analyze import (BATCH, DEV, HIDDEN, N_EXPERTS, N_LAYERS, N_SAMPLES, OUT, SEQ_LEN, TOPK,
                     center, get_tensor, load_weights)

N = N_SAMPLES * SEQ_LEN


def summarize(counts):
    rate = counts / N  # fraction of tokens in which expert enters top-8
    total = counts.sum()
    p = counts / total
    nz = p[p > 0]
    eff = float(np.exp(-(nz * np.log(nz)).sum()))
    order = np.argsort(counts)[::-1]
    return {
        "max_rate": float(rate.max()),
        "min_rate": float(rate.min()),
        "gt50": int((rate > 0.5).sum()),
        "gt90": int((rate > 0.9).sum()),
        "eq1": int((rate == 1.0).sum()),
        "never": int((counts == 0).sum()),
        "top10_share": float(counts[order[:10]].sum() / total),
        "effective_experts": eff,
        "top5": [[int(i), float(rate[i])] for i in order[:5]],
    }


def main():
    idx = load_weights()
    rows = []
    all_ivf = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.int64)
    all_router = np.zeros((N_LAYERS, N_EXPERTS), dtype=np.int64)
    for l in range(N_LAYERS):
        pre = f"model.language_model.layers.{l}.mlp"
        gu = get_tensor(idx, f"{pre}.experts.gate_up_proj").float()
        G, _ = center(gu[:, :512, :])
        U, _ = center(gu[:, 512:, :])
        del gu
        G, U = G.to(DEV), U.to(DEV)

        X = np.load(OUT.parent.parent.parent / "data/moe_as_ivf/layers" / f"layer_{l:02d}.npy", mmap_mode="r")
        R = np.load(OUT.parent.parent.parent / "data/moe_as_ivf/layers" / f"router_topk_{l:02d}.npy", mmap_mode="r")
        Xf, Rf = X.reshape(N, HIDDEN), R.reshape(N, TOPK)

        router_counts = np.bincount(Rf.ravel().astype(np.int64), minlength=N_EXPERTS)
        ivf_counts = np.zeros(N_EXPERTS, dtype=np.int64)
        ivf_sample = np.zeros((N_SAMPLES, N_EXPERTS), dtype=np.int64)
        with torch.inference_mode():
            for st in range(0, N, BATCH):
                en = min(st + BATCH, N)
                x = torch.from_numpy(np.ascontiguousarray(Xf[st:en])).to(DEV, non_blocking=True).float()
                a = x @ G.T
                b = x @ U.T
                nidx = (F.silu(a) * b).topk(TOPK, dim=-1).indices.cpu().numpy()
                ivf_counts += np.bincount(nidx.ravel(), minlength=N_EXPERTS)
                for j in range(nidx.shape[0] // SEQ_LEN):
                    s = st // SEQ_LEN + j
                    ivf_sample[s] += np.bincount(nidx[j * SEQ_LEN:(j + 1) * SEQ_LEN].ravel(), minlength=N_EXPERTS)
        all_ivf[l] = ivf_counts
        all_router[l] = router_counts

        rs, isum = summarize(router_counts), summarize(ivf_counts)
        corr = float(np.corrcoef(router_counts, ivf_counts)[0, 1])
        row = {
            "layer": l, "corr": corr,
            "router": rs, "ivf": isum,
            "ivf_sample_max_rate_med": float(np.median(ivf_sample.max(axis=1) / SEQ_LEN)),
            "ivf_always_experts": np.flatnonzero(ivf_sample.min(axis=0) == SEQ_LEN).tolist(),
        }
        rows.append(row)
        print(
            f"layer {l:02d}: ivf max={isum['max_rate']:.3f} >50%={isum['gt50']} >90%={isum['gt90']} "
            f"==1={isum['eq1']} eff={isum['effective_experts']:.1f} top10={isum['top10_share']:.3f} | "
            f"router max={rs['max_rate']:.3f} eff={rs['effective_experts']:.1f} top10={rs['top10_share']:.3f} "
            f"| corr={corr:.3f}",
            flush=True,
        )
        del G, U
        torch.cuda.empty_cache()

    np.save(OUT / "ivf_counts.npy", all_ivf)
    np.save(OUT / "router_counts.npy", all_router)
    result = {"n_tokens": N, "topk": TOPK, "layers": rows}
    (OUT / "freq.json").write_text(json.dumps(result, indent=2))
    print("saved", OUT / "freq.json")


if __name__ == "__main__":
    main()
