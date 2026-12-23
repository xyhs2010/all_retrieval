"""exam2: gate_proj intra/inter cluster dot similarity: MoE experts vs spherical k-means(k=512)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from analyze import DEV, HIDDEN, get_tensor, load_weights

ROOT = Path("/root/all_retrieval")
OUT = ROOT / "exam/moe_as_ivf/results/exam2"
LAYERS_TO_RUN = [2, 3, 15, 16, 22, 26, 27, 32]
K = 512
PER_EXPERT = 512
N_CLUSTERS = 257
MAX_ITER = 100


def kmeans_plus_plus(X, k, seed=0):
    N = X.shape[0]
    g = torch.Generator(device=X.device).manual_seed(seed)
    x_norm2 = (X * X).sum(1)
    idx = torch.randint(N, (1,), device=X.device, generator=g)[0]
    centers = [X[idx]]
    min_d2 = (x_norm2 - 2 * (X @ centers[0]) + (centers[0] * centers[0]).sum()).clamp_min(0)
    for _ in range(1, k):
        probs = min_d2 / min_d2.sum()
        nxt = torch.multinomial(probs, 1, generator=g)[0]
        c = X[nxt]
        centers.append(c)
        d2 = (x_norm2 - 2 * (X @ c) + (c * c).sum()).clamp_min(0)
        min_d2 = torch.minimum(min_d2, d2)
    return torch.stack(centers)


def spherical_kmeans(X_unit, k, seed=0, max_iter=MAX_ITER):
    """K-means on L2-normalized vectors with unit-norm centroids (cosine/dot assignment)."""
    N, D = X_unit.shape
    C = kmeans_plus_plus(X_unit, k, seed)
    C = C / C.norm(dim=1, keepdim=True).clamp_min(1e-12)
    prev = None
    iters = 0
    for it in range(max_iter):
        iters = it + 1
        scores = X_unit @ C.T
        assign = scores.argmax(1)
        if prev is not None and torch.equal(assign, prev):
            break
        prev = assign
        counts = torch.bincount(assign, minlength=k)
        sums = torch.zeros(k, D, device=X_unit.device)
        sums.index_add_(0, assign, X_unit)
        empty = (counts == 0).nonzero().squeeze(1)
        if empty.numel() > 0:
            # move points with largest distance to their assigned centroid (lowest dot)
            best = scores[torch.arange(N, device=X_unit.device), assign]
            pts = torch.topk(-best, empty.numel()).indices
            assign[pts] = empty
            counts = torch.bincount(assign, minlength=k)
            sums = torch.zeros(k, D, device=X_unit.device)
            sums.index_add_(0, assign, X_unit)
        C = sums / sums.norm(dim=1, keepdim=True).clamp_min(1e-12)
    scores = X_unit @ C.T
    assign = scores.argmax(1)
    return assign, C, iters


def qstats(t):
    t = t.detach().float().cpu().numpy()
    q = np.percentile(t, [0, 1, 50, 99, 100])
    return {"mean": float(t.mean()), "std": float(t.std()), "min": float(q[0]),
            "p1": float(q[1]), "median": float(q[2]), "p99": float(q[3]), "max": float(q[4])}


def partition_stats(X, labels, k, total_sum):
    """X raw (un-normalized) vectors; labels partition; similarity = raw dot product."""
    N, D = X.shape
    dev = X.device
    labels = labels.long()
    counts = torch.bincount(labels, minlength=k)
    sums = torch.zeros(k, D, device=dev)
    sums.index_add_(0, labels, X)
    x2 = (X * X).sum(1)
    x4 = x2 * x2
    sn2 = torch.zeros(k, device=dev)
    sn4 = torch.zeros(k, device=dev)
    sn2.index_add_(0, labels, x2)
    sn4.index_add_(0, labels, x4)
    s_norm2 = (sums * sums).sum(1)
    pair_cnt = counts.double() * (counts - 1).double() / 2
    pair_sum = (s_norm2.double() - sn2.double()) / 2

    order = torch.argsort(labels)
    Xs = X[order]
    bounds = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), counts.cumsum(0)])
    pair_sumsq = torch.zeros(k, dtype=torch.float64, device=dev)
    for c in range(k):
        n = int(counts[c].item())
        if n < 2:
            continue
        Xc = Xs[int(bounds[c].item()):int(bounds[c + 1].item())]
        if n <= D:
            G = Xc @ Xc.T
            q = (G * G).sum().double()
        else:
            H = Xc.T @ Xc
            q = (H * H).sum().double()
        pair_sumsq[c] = (q - sn4[c].double()) / 2

    within_sum = pair_sum.sum()
    within_sumsq = pair_sumsq.sum()
    within_pairs = pair_cnt.sum()
    total_pairs = torch.tensor(N * (N - 1) / 2, dtype=torch.float64)
    total_sq = (torch.linalg.matrix_norm(X.T @ X) ** 2 - x4.sum().double()) / 2
    between_pairs = total_pairs - within_pairs
    between_sum = total_sum - within_sum
    between_sumsq = total_sq - within_sumsq
    wm = within_sum / within_pairs
    wv = within_sumsq / within_pairs - wm * wm
    bm = between_sum / between_pairs
    bv = between_sumsq / between_pairs - bm * bm

    active = counts > 0
    centroids = sums[active] / counts[active][:, None].float()
    Gc = centroids @ centroids.T
    off = Gc[~torch.eye(int(active.sum()), dtype=torch.bool, device=dev)]
    per_cluster_w = pair_sum[pair_cnt > 0] / pair_cnt[pair_cnt > 0]
    return {
        "k": int(active.sum()),
        "size": {"min": int(counts.min()), "max": int(counts.max()),
                 "median": float(counts.median()), "mean": float(counts.float().mean()),
                 "empty": int((counts == 0).sum())},
        "pair_within": {"mean": float(wm), "std": float(torch.sqrt(wv.clamp_min(0))),
                        "sum": float(within_sum), "sumsq": float(within_sumsq),
                        "pairs": float(within_pairs)},
        "pair_between": {"mean": float(bm), "std": float(torch.sqrt(bv.clamp_min(0))),
                         "sum": float(between_sum), "sumsq": float(between_sumsq),
                         "pairs": float(between_pairs)},
        "centroid_between": qstats(off),
        "per_cluster_within_mean": qstats(per_cluster_w),
    }


def load_gate(l, idx):
    pre = f"model.language_model.layers.{l}.mlp"
    gu = get_tensor(idx, f"{pre}.experts.gate_up_proj").float()
    routed = gu[:, :PER_EXPERT, :].reshape(-1, HIDDEN)
    del gu
    shared = get_tensor(idx, f"{pre}.shared_expert.gate_proj.weight").float()
    X = torch.cat([routed, shared], 0)
    labels = torch.arange(N_CLUSTERS, device=X.device).repeat_interleave(PER_EXPERT)
    return X, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=str, default="")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")] if args.layers else LAYERS_TO_RUN
    OUT.mkdir(parents=True, exist_ok=True)
    idx = load_weights()
    rows = []
    for l in layers:
        X, expert_labels = load_gate(l, idx)
        X = X.to(DEV)
        expert_labels = expert_labels.to(DEV)
        norms = X.norm(dim=1)
        zero_rows = int((norms < 1e-6).sum())
        keep = norms >= 1e-6
        Xn = X[keep]
        ex_lab = expert_labels[keep]
        N, D = Xn.shape
        total_sum = ((Xn.sum(0) ** 2).sum() - (Xn * Xn).sum()) / 2
        print(f"layer {l:02d}: nonzero vectors={N} zero_rows_excluded={zero_rows}", flush=True)
        expert_stats = partition_stats(Xn, ex_lab, N_CLUSTERS, total_sum)
        print(f"  experts: within={expert_stats['pair_within']['mean']:.6f} "
              f"between={expert_stats['pair_between']['mean']:.6f}", flush=True)
        X_unit = Xn / norms[keep][:, None]
        km_labels, _, n_iter = spherical_kmeans(X_unit, K, seed=1000 + l)
        print(f"  spherical kmeans iters={n_iter} sizes "
              f"min/med/max={int(torch.bincount(km_labels).min())}/"
              f"{float(torch.bincount(km_labels).median())}/"
              f"{int(torch.bincount(km_labels).max())}", flush=True)
        km_stats = partition_stats(Xn, km_labels, K, total_sum)
        rows.append({"layer": l, "zero_rows_excluded": zero_rows, "n_vectors": N,
                     "kmeans_iters": n_iter, "expert": expert_stats, "kmeans": km_stats})
        np.save(OUT / f"kmeans_labels_layer_{l:02d}.npy", km_labels.cpu().numpy().astype(np.int16))
        print(f"  layer {l:02d}: expert w/b={expert_stats['pair_within']['mean']:.6f}/"
              f"{expert_stats['pair_between']['mean']:.6f} | kmeans w/b="
              f"{km_stats['pair_within']['mean']:.6f}/{km_stats['pair_between']['mean']:.6f}",
              flush=True)
        del X, Xn, X_unit, expert_labels, ex_lab, km_labels
        torch.cuda.empty_cache()
    (OUT / "metrics.json").write_text(json.dumps({"k": K, "layers": rows}, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
