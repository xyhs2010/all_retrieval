"""tail exam1: cluster one expert's 512 down_proj vectors into 16 buckets, compare
within-bucket w_j(x)=tail(g_j.x)*(u_j.x) distribution against random buckets."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
HIDDEN, INTER, TOPK = 2048, 512, 8


def load_expert(layer, e):
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    pre = f"model.language_model.layers.{layer}.mlp"
    def get(key):
        with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key)
    gu = get(f"{pre}.experts.gate_up_proj")[e].to("cuda", torch.float32)
    D = get(f"{pre}.experts.down_proj")[e].to("cuda", torch.float32)  # (2048,512)
    Wr = get(f"{pre}.gate.weight").to("cuda", torch.float32)
    return gu[:INTER].contiguous(), gu[INTER:].contiguous(), D.contiguous(), Wr


def kmeans(X, k, restarts=20, iters=100, seed=0):
    g = torch.Generator(device=X.device).manual_seed(seed)
    xn = X.pow(2).sum(1)
    best_inertia, best_assign = None, None
    for _ in range(restarts):
        C = X[torch.randperm(len(X), generator=g, device=X.device)[:k]].clone()
        prev = None
        for _ in range(iters):
            dist = xn[:, None] + C.pow(2).sum(1)[None, :] - 2.0 * (X @ C.T)
            assign = dist.argmin(1)
            if prev is not None and torch.equal(assign, prev):
                break
            prev = assign.clone()
            sumc = torch.zeros_like(C).index_add_(0, assign, X)
            cnt = torch.bincount(assign, minlength=k).clamp_min(1)
            C = sumc / cnt[:, None]
        inertia = (dist.min(1).values).sum().item()
        if best_inertia is None or inertia < best_inertia:
            best_inertia, best_assign = inertia, assign
    return best_assign, best_inertia


def random_partitions(n, k, trials, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randperm(n, generator=g) % k for _ in range(trials)]


def w_metrics(w, assign, k):
    # w: (n,512), assign: (512,)
    n = w.shape[0]
    cnt = torch.bincount(assign, minlength=k).float()
    s = torch.zeros(n, k, device=w.device).index_add_(1, assign, w)
    mean_b = s / cnt
    e_tot = w.pow(2).sum(1)
    e_bucket = (s.pow(2) / cnt).sum(1)
    sse_ratio = 1.0 - e_bucket / e_tot.clamp_min(1e-12)
    mabs = torch.zeros(n, k, device=w.device).index_add_(1, assign, w.abs()) / cnt
    cancel = (mean_b.abs() / mabs.clamp_min(1e-12)).mean(1)
    pos = torch.zeros(n, k, device=w.device).index_add_(1, assign, (w > 0).float())
    sign_cons = torch.maximum(pos, cnt - pos).div(cnt).mean(1)
    # bucket-wise std: sqrt(mean(w^2) - mean(w)^2)
    sq = torch.zeros(n, k, device=w.device).index_add_(1, assign, w.pow(2)) / cnt
    std_b = (sq - mean_b.pow(2)).clamp_min(0).sqrt()
    cv_mat = std_b / mean_b.abs().clamp_min(1e-12)
    return {"sse_ratio": sse_ratio, "cancel": cancel, "sign_cons": sign_cons,
            "cv_med": cv_mat.median(1).values}


def agg(x):
    x = x.double()
    return {"mean": float(x.mean()), "median": float(x.median()),
            "p10": float(x.quantile(0.1)), "p90": float(x.quantile(0.9))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=39)
    ap.add_argument("--expert", type=int, default=35)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--random-trials", type=int, default=50)
    ap.add_argument("--out", type=str, default=str(ROOT / "exam/tail/results_exam1.json"))
    args = ap.parse_args()
    torch.manual_seed(0)

    G, U, D, Wr = load_expert(args.layer, args.expert)
    k = args.k
    Dn = D / D.norm(dim=0, keepdim=True)  # columns unit norm (2048,512)
    norms = D.norm(dim=0)
    cos = (Dn.T @ Dn).clamp(-1, 1)
    off = cos[~torch.eye(INTER, dtype=torch.bool, device="cuda")]
    # down_proj 512 columns norms/spectrum
    sv = torch.linalg.svdvals(D)
    p = (sv.pow(2) / sv.pow(2).sum())
    eff_rank = float(1.0 / p.pow(2).sum())

    assign, inertia = kmeans(Dn.T.contiguous(), k)
    counts = torch.bincount(assign, minlength=k).tolist()
    same_c = assign[:, None] == assign[None, :]
    eye = torch.eye(INTER, dtype=torch.bool, device="cuda")
    m_c = same_c & ~eye
    within_cos_k = cos[m_c].mean()
    # random balanced baseline (buckets of 32 for 512/16 -> sizes 32)
    within_cos_r = []
    for rp in random_partitions(INTER, k, args.random_trials, seed=1):
        rp = rp.cuda()
        mr = (rp[:, None] == rp[None, :]) & ~eye
        within_cos_r.append(cos[mr].mean().item())
    # how much of down_proj energy is in the 16 centroids
    C = torch.zeros(k, HIDDEN, device="cuda").index_add_(0, assign, D.T) / \
        torch.tensor(counts, device="cuda", dtype=torch.float32)[:, None]
    e_frac = float((C.pow(2).sum(1) * torch.tensor(counts, device="cuda")).sum().item() /
                   D.pow(2).sum().item())

    # collect x where expert is selected, from val8
    xv = np.load(DATA / "fitlog/exam0/x_layer39_val8.npy", mmap_mode="r")
    xs_all = []
    with torch.no_grad():
        for s in range(len(xv)):
            x = torch.from_numpy(np.array(xv[s])).to("cuda", torch.float32).reshape(-1, HIDDEN)
            top = torch.topk(x @ Wr.T, TOPK, dim=-1).indices
            m = (top == args.expert).any(1)
            if m.any():
                xs_all.append(x[m])
        xs = torch.cat(xs_all)
        if len(xs) > args.tokens:
            xs = xs[torch.randperm(len(xs), device="cuda")[:args.tokens]]
        g = F.linear(xs, G)
        u = F.linear(xs, U)
        w = g / (1.0 + torch.exp(g.abs())) * u
    nt = len(xs)
    metrics_k = w_metrics(w, assign, k)
    rand_metrics = {m: [] for m in metrics_k}
    for rp in random_partitions(INTER, k, args.random_trials, seed=2):
        rm = w_metrics(w, rp.cuda(), k)
        for m in rand_metrics:
            rand_metrics[m].append(rm[m])

    # cross-token correlation of w_j inside same bucket
    z = w - w.mean(0)
    z = z / z.std(0).clamp_min(1e-8)
    corr = z.T @ z / nt
    co = corr[m_c].mean().item()
    corr_r = []
    for rp in random_partitions(INTER, k, args.random_trials, seed=3):
        rp = rp.cuda()
        mr = (rp[:, None] == rp[None, :]) & ~eye
        corr_r.append(corr[mr].mean().item())

    out = {
        "layer": args.layer, "expert": args.expert, "k": k, "n_tokens": nt,
        "down_basic": {
            "col_norm": {"mean": float(norms.mean()), "min": float(norms.min()),
                         "max": float(norms.max())},
            "cos_offdiag": {"mean": float(off.mean()), "median": float(off.median()),
                            "p10": float(off.quantile(0.1)), "p90": float(off.quantile(0.9)),
                            "p99": float(off.quantile(0.99)),
                            "frac_gt_0.1": float((off > 0.1).float().mean())},
            "sv_top5": [float(v) for v in sv[:5]],
            "sv_bottom5": [float(v) for v in sv[-5:]],
            "effective_rank": eff_rank,
            "cluster_sizes": counts,
            "within_cos_cluster": float(within_cos_k),
            "within_cos_random": float(np.mean(within_cos_r)),
            "down_energy_in_centroids": e_frac,
        },
        "w_within_bucket_cluster": {m: agg(v) for m, v in metrics_k.items()},
        "w_within_bucket_random": {m: agg(torch.cat(v)) for m, v in rand_metrics.items()},
        "w_cross_token_corr": {
            "cluster": co,
            "random": float(np.mean(corr_r)),
            "random_std": float(np.std(corr_r)),
        },
        "example_token": {
            "bucket_means": (
                torch.zeros(k, device="cuda").index_add_(0, assign, w[0]) /
                torch.bincount(assign, minlength=k).float().cuda()
            ).tolist(),
            "bucket_stds": (
                (torch.zeros(k, device="cuda").index_add_(0, assign, w[0].pow(2)) /
                 torch.bincount(assign, minlength=k).float().cuda()
                 - (torch.zeros(k, device="cuda").index_add_(0, assign, w[0]) /
                    torch.bincount(assign, minlength=k).float().cuda()).pow(2)).clamp_min(0).sqrt()
            ).tolist(),
        },
    }
    print(json.dumps(out, indent=2))
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
