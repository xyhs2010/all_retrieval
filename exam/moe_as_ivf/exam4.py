"""exam4: correlation between router rows and matched vs non-matched expert mean_gate centers."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from analyze import DEV, HIDDEN, N_EXPERTS, N_LAYERS, ROOT, center, get_tensor, load_weights

OUT = ROOT / "exam/moe_as_ivf/results/exam4"


def matrix_stats(mat):
    diag = mat.diagonal()
    off = mat[~torch.eye(N_EXPERTS, dtype=torch.bool, device=mat.device)]
    return diag, off


def qstats(t):
    t = t.detach().float().cpu().numpy()
    q = np.percentile(t, [0, 1, 50, 99, 100])
    return {"mean": float(t.mean()), "std": float(t.std()), "min": float(q[0]),
            "p1": float(q[1]), "median": float(q[2]), "p99": float(q[3]), "max": float(q[4])}


def row_center(a):
    return a - a.mean(dim=-1, keepdim=True)


def row_pearson(A, B):
    Ac, Bc = row_center(A), row_center(B)
    An = Ac.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    Bn = Bc.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return (Ac @ Bc.T) / (An @ Bn.T)


def row_cosine(A, B):
    An = A.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    Bn = B.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return (A @ B.T) / (An @ Bn.T)


def summarize(mat):
    diag, off = matrix_stats(mat)
    rank = (mat > mat.diagonal().unsqueeze(1)).sum(1)  # 0 = matched center is the argmax
    return {
        "diag": qstats(diag),
        "offdiag": qstats(off),
        "diag_minus_offdiag_mean": float(diag.mean() - off.mean()),
        "top1_match_rate": float((rank == 0).float().mean()),
        "rank": qstats(rank.float()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx = load_weights()
    rows = []
    for l in range(N_LAYERS):
        pre = f"model.language_model.layers.{l}.mlp"
        gu = get_tensor(idx, f"{pre}.experts.gate_up_proj").float()
        G, _ = center(gu[:, :512, :])  # (256, 2048) mean_gate (modulus normalized)
        del gu
        W = get_tensor(idx, f"{pre}.gate.weight").float()  # (256, 2048)
        G, W = G.to(DEV), W.to(DEV)
        pcorr = row_pearson(W, G)
        coss = row_cosine(W, G)
        dot = W @ G.T
        row = {"layer": l, "pearson": summarize(pcorr), "cosine": summarize(coss), "dot": summarize(dot)}
        rows.append(row)
        print(f"layer {l:02d}: pearson diag={row['pearson']['diag']['mean']:.4f} "
              f"off={row['pearson']['offdiag']['mean']:.4f} diff={row['pearson']['diag_minus_offdiag_mean']:+.4f} "
              f"top1={row['pearson']['top1_match_rate']:.3f} | "
              f"cosine diag={row['cosine']['diag']['mean']:.4f} off={row['cosine']['offdiag']['mean']:.4f}",
              flush=True)
        del G, W, pcorr, coss, dot
        torch.cuda.empty_cache()
    res = {"n_experts": N_EXPERTS, "layers": rows}
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    with open(OUT / "per_layer.csv", "w") as f:
        f.write("layer,pearson_diag_mean,pearson_offdiag_mean,pearson_diff,pearson_top1,"
                "cosine_diag_mean,cosine_offdiag_mean,cosine_diff,cosine_top1,"
                "dot_diag_mean,dot_offdiag_mean,dot_top1\n")
        for r in rows:
            p, c, d = r["pearson"], r["cosine"], r["dot"]
            f.write(f"{r['layer']},{p['diag']['mean']:.6f},{p['offdiag']['mean']:.6f},"
                    f"{p['diag_minus_offdiag_mean']:.6f},{p['top1_match_rate']:.6f},"
                    f"{c['diag']['mean']:.6f},{c['offdiag']['mean']:.6f},"
                    f"{c['diag_minus_offdiag_mean']:.6f},{c['top1_match_rate']:.6f},"
                    f"{d['diag']['mean']:.8f},{d['offdiag']['mean']:.8f},{d['top1_match_rate']:.6f}\n")
    for key in ["pearson", "cosine", "dot"]:
        dm = np.mean([r[key]["diag"]["mean"] for r in rows])
        om = np.mean([r[key]["offdiag"]["mean"] for r in rows])
        top1 = np.mean([r[key]["top1_match_rate"] for r in rows])
        print(f"overall {key}: diag={dm:.6f} offdiag={om:.6f} diff={dm-om:+.6f} top1={top1:.4f}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
