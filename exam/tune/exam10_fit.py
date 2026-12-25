"""exam10: fit linear(log_w, x) ~= log(linear(gate_w, x)) on high-weight tokens."""
import argparse
import json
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
METRICS = ROOT / "exam/tune/results/exam10_metrics.json"

HIDDEN, INTER, N_EXPERTS = 2048, 512, 256
NK = N_EXPERTS * INTER
N_ALL_TOKENS = 32 * 4096


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=39)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--val-tokens", type=int, default=512)
    ap.add_argument("--select-quantile", type=float, default=0.75)
    ap.add_argument("--y-thresh", type=float, default=0.5)
    ap.add_argument("--rand-seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = f"model.language_model.layers.{args.layer}.mlp"
    gu = get_tensor(idx_w, f"{key}.experts.gate_up_proj")
    G = gu[:, :INTER].reshape(NK, HIDDEN).to("cuda", torch.float32).contiguous()
    del gu
    Wr = get_tensor(idx_w, f"{key}.gate.weight").to("cuda", torch.float32)
    x_file = np.load(LAYERS / f"layer_{args.layer:02d}.npy", mmap_mode="r").reshape(N_ALL_TOKENS, HIDDEN)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(N_ALL_TOKENS)
    tr_tok = perm[:args.tokens]
    va_tok = perm[args.tokens:args.tokens + args.val_tokens]
    Xtr = np.ascontiguousarray(x_file[tr_tok])
    Xva = np.ascontiguousarray(x_file[va_tok])
    tor_rng = torch.Generator(device="cuda").manual_seed(args.rand_seed)
    r_vec = torch.randn(HIDDEN, device="cuda", generator=tor_rng)
    e_of_k = torch.arange(NK, device="cuda") // INTER

    # router p2 for train and per-expert thresholds
    with torch.inference_mode():
        p2_tr_chunks = []
        for st in range(0, len(Xtr), 512):
            en = min(st + 512, len(Xtr))
            x = torch.from_numpy(Xtr[st:en]).to("cuda", torch.float32)
            p = torch.softmax(F.linear(x, Wr), dim=-1)
            p2 = p.pow(2)
            p2 = p2 / p2.sum(-1, keepdim=True)
            p2_tr_chunks.append(p2.cpu())
        p2_tr = torch.cat(p2_tr_chunks, 0)  # (Ntr, E)
        thr = torch.quantile(p2_tr, args.select_quantile, dim=0, keepdim=True)  # (1, E)
        p2_va_list = []
        for st in range(0, len(Xva), 512):
            en = min(st + 512, len(Xva))
            x = torch.from_numpy(Xva[st:en]).to("cuda", torch.float32)
            p = torch.softmax(F.linear(x, Wr), dim=-1)
            p2 = p.pow(2)
            p2 = p2 / p2.sum(-1, keepdim=True)
            p2_va_list.append(p2.cpu())
        p2_va = torch.cat(p2_va_list, 0)

    # accumulate weighted least squares stats per neuron (features 1, y, z)
    names = ["n", "sy", "sy2", "sz", "syz", "sz2", "sl", "syl", "szl"]
    st = {k: torch.zeros(NK, dtype=torch.float64, device="cuda") for k in names}
    t0 = time.time()
    with torch.inference_mode():
        for st0 in range(0, len(Xtr), args.chunk):
            en = min(st0 + args.chunk, len(Xtr))
            x = torch.from_numpy(Xtr[st0:en]).to("cuda", torch.float32)
            nn = x.shape[0]
            y = F.linear(x, G)  # fp32
            z = x @ r_vec  # (n,)
            p2 = p2_tr[st0:en].to("cuda")
            sel_e = p2 >= thr.to("cuda")
            mask = (y > args.y_thresh) & sel_e[:, e_of_k]
            del sel_e
            yf = y.to(torch.float64)
            ly = torch.log(yf.clamp_min(1e-30))
            zf = z.double()[:, None]
            mf = mask.double()
            st["n"] += mf.sum(0)
            st["sy"] += (yf * mf).sum(0)
            st["sy2"] += (yf * yf * mf).sum(0)
            st["sz"] += (zf * mf).sum(0)
            st["syz"] += (yf * zf * mf).sum(0)
            st["sz2"] += (zf * zf * mf).sum(0)
            st["sl"] += (ly * mf).sum(0)
            st["syl"] += (yf * ly * mf).sum(0)
            st["szl"] += (zf * ly * mf).sum(0)
            del y, z, p2, mask, yf, ly, zf, mf
    print(f"fit stats done {time.time() - t0:.1f}s", flush=True)
    n, sy, sy2, sz, syz, sz2, sl, syl, szl = [st[k] for k in names]
    valid = n >= 5
    print(f"selected samples per neuron: valid={int(valid.sum())}/{NK} "
          f"min={float(n.min()):.0f} med={float(n.median()):.0f} max={float(n.max()):.0f}", flush=True)

    # single direction + bias: [1, y]
    a1 = torch.zeros(NK, dtype=torch.float64, device="cuda")
    b1 = torch.zeros(NK, dtype=torch.float64, device="cuda")
    det = n * sy2 - sy * sy
    good = valid & (det.abs() > 1e-12)
    a1[good] = (n[good] * syl[good] - sy[good] * sl[good]) / det[good]
    b1[good] = (sy2[good] * sl[good] - sy[good] * syl[good]) / det[good]
    b1[~good & valid] = sl[~good & valid] / n[~good & valid]
    # through-origin fit: log y ~= a0 * y
    a0 = torch.zeros(NK, dtype=torch.float64, device="cuda")
    good0 = valid & (sy2 > 1e-12)
    a0[good0] = syl[good0] / sy2[good0]

    # two directions + bias: [1, y, z]
    A = torch.zeros(NK, 3, 3, dtype=torch.float64, device="cuda")
    rhs = torch.zeros(NK, 3, dtype=torch.float64, device="cuda")
    A[:, 0, 0] = n; A[:, 0, 1] = sy; A[:, 0, 2] = sz
    A[:, 1, 0] = sy; A[:, 1, 1] = sy2; A[:, 1, 2] = syz
    A[:, 2, 0] = sz; A[:, 2, 1] = syz; A[:, 2, 2] = sz2
    rhs[:, 0] = sl; rhs[:, 1] = syl; rhs[:, 2] = szl
    # regularize tiny systems
    A = A + torch.eye(3, dtype=torch.float64, device="cuda")[None] * 1e-9
    coef = torch.linalg.solve(A, rhs[..., None]).squeeze(-1)  # (K,3): b, a, c
    coef[~valid] = 0
    b2, a2, c2 = coef[:, 0], coef[:, 1], coef[:, 2]

    # evaluate on val tokens
    def eval_fit(a_vec, b_vec, c_vec=None):
        sse = tor = sw = 0.0
        mse_single_tokens = []
        p2_sel_va = None
        yfull = []
        log_all = []
        pred_all = []
        masks_sel = []
        with torch.inference_mode():
            for st0 in range(0, len(Xva), args.chunk):
                en = min(st0 + args.chunk, len(Xva))
                x = torch.from_numpy(Xva[st0:en]).to("cuda", torch.float32)
                y = F.linear(x, G)
                p2 = p2_va[st0:en].to("cuda")
                sel_e = p2 >= thr.to("cuda")
                mask = (y > args.y_thresh) & sel_e[:, e_of_k]
                z = x @ r_vec
                pred = (b_vec[None, :] + a_vec[None, :] * y)
                if c_vec is not None:
                    pred = pred + c_vec[None, :] * z[:, None]
                ly = torch.log(y.clamp_min(1e-30))
                resid = (pred - ly) * mask
                sse += float((resid * resid).sum())
                tor += float((ly * mask))
                # count
                cnt = float(mask.sum())
                if c_vec is None:
                    # collect for per-token mse? skip
                    pass
                # collect for per-token mse? skip
                sse_cnt = cnt
                # accumulate arrays in python? just store stats
                del y, p2, mask, z, pred, ly, resid
        # recompute rmse using total counts
        return sse

    def eval_stats(a_vec, b_vec, c_vec=None):
        sse = 0.0; cnt = 0; ysum = 0.0; lysum = 0.0
        with torch.inference_mode():
            for st0 in range(0, len(Xva), args.chunk):
                en = min(st0 + args.chunk, len(Xva))
                x = torch.from_numpy(Xva[st0:en]).to("cuda", torch.float32)
                y = F.linear(x, G)
                p2 = p2_va[st0:en].to("cuda")
                sel_e = p2 >= thr.to("cuda")
                mask = (y > args.y_thresh) & sel_e[:, e_of_k]
                z = x @ r_vec
                pred = b_vec[None, :] + a_vec[None, :] * y
                if c_vec is not None:
                    pred = pred + c_vec[None, :] * z[:, None]
                ly = torch.log(y.clamp_min(1e-30))
                resid = pred - ly
                sse += float(((resid * resid) * mask).sum())
                cnt += int(mask.sum())
                del y, p2, mask, z, pred, ly, resid
        # variance of log y on masked using approx from second pass is skipped; just report rmse
        return sse, cnt

    t1 = time.time()
    sse1, cnt1 = eval_stats(a1, b1)
    sse2, cnt2 = eval_stats(a2, b2, c2)
    zero_b = torch.zeros_like(b1)
    sse0, cnt0 = eval_stats(a0, zero_b)
    print(f"eval done {time.time()-t1:.1f}s", flush=True)
    rmse1 = (sse1 / max(cnt1, 1)) ** 0.5
    rmse2 = (sse2 / max(cnt2, 1)) ** 0.5
    rmse0 = (sse0 / max(cnt0, 1)) ** 0.5
    row = {
        "layer": args.layer, "tokens": args.tokens, "val_tokens": args.val_tokens,
        "select_quantile": args.select_quantile, "y_thresh": args.y_thresh,
        "valid_neurons": int(valid.sum()), "selected_min": float(n.min()), "selected_median": float(n.median()),
        "rmse_single": rmse1, "rmse_randdir": rmse2, "rmse_nobias": rmse0,
        "b1_mean": float(b1.mean()), "b1_std": float(b1.std()),
        "a1_abs_median": float(a1.abs().median()),
        "c2_std": float(c2.std()), "b2_mean": float(b2.mean()), "b2_std": float(b2.std()),
        "eval_count": cnt1,
    }
    print(json.dumps(row, indent=2), flush=True)
    out_dir = DATA / "tune/exam10"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"layer_{args.layer:02d}_a.npy", a1.float().cpu().numpy())
    np.save(out_dir / f"layer_{args.layer:02d}_b.npy", b1.float().cpu().numpy())
    np.save(out_dir / f"layer_{args.layer:02d}_a_nobias.npy", a0.float().cpu().numpy())
    m = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    tag = f"layer{args.layer}_q{args.select_quantile}_y{args.y_thresh}_seed{args.rand_seed}"
    m[tag] = row
    METRICS.write_text(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
