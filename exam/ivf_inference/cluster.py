"""Cluster routed gate vectors per layer (spherical k-means, k=256) and save labels + normalized centers."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
MODEL = ROOT / "data/model/Qwen3.5-35B-A3B"
OUT = ROOT / "exam/ivf_inference/results/clusters"
DEV = "cuda:0"

N_LAYERS, N_EXPERTS, INTER, HIDDEN, K = 40, 256, 512, 2048, 256
N = N_EXPERTS * INTER
KMEANS_MAX_ITER = 100
KMEANS_SUB = 16384


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def kmeans(X, k, seed=0, max_iter=KMEANS_MAX_ITER):
    """Spherical k-means: assign by inner product on unit-norm vectors."""
    X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    N_, D = X.shape
    g = torch.Generator(device=X.device).manual_seed(seed)
    if N_ > KMEANS_SUB:
        sub = X[torch.randperm(N_, generator=g, device=X.device)[:KMEANS_SUB]]
    else:
        sub = X
    centers = torch.empty(k, D, dtype=torch.float32, device=X.device)
    centers[0] = sub[torch.randint(sub.shape[0], (), generator=g, device=X.device)]
    d2 = (2 - 2 * (sub @ centers[0])).clamp_min(0)
    for i in range(1, k):
        j = torch.multinomial(d2 / d2.sum().clamp_min(1e-12), 1, generator=g)
        centers[i] = sub[j]
        d2 = torch.minimum(d2, (2 - 2 * (sub @ centers[i])).clamp_min(0))
    del sub, d2

    prev = None
    for it in range(max_iter):
        scores = X @ centers.T
        labels = scores.argmax(1)
        counts = torch.bincount(labels, minlength=k)
        empty = (counts == 0).nonzero().flatten()
        if empty.numel() > 0:
            best = scores[torch.arange(N_, device=X.device), labels]
            far = torch.topk(-best, empty.numel()).indices
            labels[far] = empty
            counts = torch.bincount(labels, minlength=k)
        sums = torch.zeros(k, D, dtype=torch.float32, device=X.device)
        sums.index_add_(0, labels, X)
        centers = sums / sums.norm(dim=1, keepdim=True).clamp_min(1e-12)
        if prev is not None and torch.equal(labels, prev):
            break
        prev = labels
    del scores, sums
    return labels, it + 1


def final_centers(X, labels, k):
    """mean vector * mean member norm / norm(mean vector), on raw gate vectors."""
    counts = torch.bincount(labels, minlength=k).float()
    sums = torch.zeros(k, X.shape[1], dtype=torch.float32, device=X.device)
    sums.index_add_(0, labels, X)
    m = sums / counts.unsqueeze(1)
    norms = X.norm(dim=1)
    mean_norm = torch.zeros(k, dtype=torch.float32, device=X.device)
    mean_norm.index_add_(0, labels, norms)
    mean_norm /= counts
    return m * (mean_norm / m.norm(dim=1).clamp_min(1e-12)).unsqueeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="*")
    args = ap.parse_args()
    layers = args.layers if args.layers else list(range(N_LAYERS))

    OUT.mkdir(parents=True, exist_ok=True)
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    meta = []
    for l in layers:
        t0 = time.time()
        key = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
        gu = get_tensor(idx, key)
        X = gu[:, :INTER, :].reshape(N, HIDDEN).to(DEV, torch.float32).contiguous()
        del gu
        alive = X.norm(dim=1) > 1e-10
        Xa = X[alive]
        indices = alive.nonzero().flatten()
        del X
        labels, iters = kmeans(Xa, K)
        centers = final_centers(Xa, labels, K)
        sizes = torch.bincount(labels, minlength=K)
        np.save(OUT / f"layer_{l:02d}_idx.npy", indices.cpu().numpy().astype(np.int32))
        np.save(OUT / f"layer_{l:02d}_labels.npy", labels.cpu().numpy().astype(np.uint8))
        np.save(OUT / f"layer_{l:02d}_centers.npy", centers.cpu().numpy().astype(np.float32))
        row = {
            "layer": l,
            "alive": int(len(indices)),
            "dead": int(N - len(indices)),
            "iters": iters,
            "size_min": int(sizes.min().item()),
            "size_median": int(sizes.median().item()),
            "size_max": int(sizes.max().item()),
            "empty": int((sizes == 0).sum().item()),
        }
        meta.append(row)
        print(f"layer {l:02d} ({time.time() - t0:.1f}s): alive={row['alive']} iters={iters} "
              f"size min/med/max={row['size_min']}/{row['size_median']}/{row['size_max']}",
              flush=True)
        del Xa, indices, labels, centers, sizes
        torch.cuda.empty_cache()
    (OUT / "meta.json").write_text(json.dumps({"k": K, "layers": meta}, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
