"""tail exam0: fit activated-expert output linear(down, tail(gate*x)*up*x) with per-expert
low-rank affine map w1(w2*x+b2)+b1, layer 39. tail(u)=u/(1+exp(|u|))."""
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
MODEL = DATA / "model/Qwen3.5-35B-A3B"
HIDDEN, INTER, NE, TOPK = 2048, 512, 256, 8
CHUNK = 4096


def load_layer(layer):
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    pre = f"model.language_model.layers.{layer}.mlp"
    def get(key):
        with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key)
    gu = get(f"{pre}.experts.gate_up_proj")
    G = gu[:, :INTER].to("cuda", torch.float32).contiguous()
    U = gu[:, INTER:].to("cuda", torch.float32).contiguous()
    D = get(f"{pre}.experts.down_proj").to("cuda", torch.float32).contiguous()
    Wr = get(f"{pre}.gate.weight").to("cuda", torch.float32).contiguous()
    return G, U, D, Wr


def tail_fn(u):
    return u / (1.0 + torch.exp(u.abs()))


def group_topk(x, Wr):
    probs = torch.softmax(x @ Wr.T, dim=-1)
    _, top = torch.topk(probs, TOPK, dim=-1)
    tok = torch.arange(x.shape[0], device=x.device)[:, None].expand_as(top).reshape(-1)
    exp = top.reshape(-1)
    order = torch.argsort(exp)
    return tok[order], exp[order]


def split_groups(tok, exp):
    counts = torch.bincount(exp, minlength=NE).tolist()
    starts = np.cumsum([0] + counts[:-1]).tolist()
    out = []
    for e, c in enumerate(counts):
        if c:
            out.append((e, tok[starts[e]:starts[e] + c]))
    return out


def train_pass(samples, G, U, D, Wr, lam_rel, dmax):
    Cxx = torch.zeros(NE, HIDDEN, HIDDEN, device="cuda")
    Cxh = torch.zeros(NE, HIDDEN, INTER, device="cuda")
    n = [0] * NE
    mx = torch.zeros(NE, HIDDEN, device="cuda")
    mh = torch.zeros(NE, INTER, device="cuda")
    t0 = time.time()
    with torch.no_grad():
        for si, arr in enumerate(samples):
            x = torch.from_numpy(np.array(arr)).to("cuda", torch.float32).reshape(-1, HIDDEN)
            tok, exp = group_topk(x, Wr)
            for e, idx in split_groups(tok, exp):
                xs = x[idx]
                xe = F.linear(xs, G[e])
                ue = F.linear(xs, U[e])
                hs = tail_fn(xe) * ue
                nb = xs.shape[0]
                bx, bh = xs.mean(0), hs.mean(0)
                xc, hc = xs - bx, hs - bh
                bxx = xc.T @ xc
                bxh = xc.T @ hc
                n0 = n[e]
                if n0 == 0:
                    mx[e], mh[e] = bx, bh
                    Cxx[e], Cxh[e] = bxx, bxh
                else:
                    w = n0 * nb / (n0 + nb)
                    dx, dh = bx - mx[e], bh - mh[e]
                    Cxx[e] += bxx + w * torch.outer(dx, dx)
                    Cxh[e] += bxh + w * torch.outer(dx, dh)
                    mx[e] += dx * (nb / (n0 + nb))
                    mh[e] += dh * (nb / (n0 + nb))
                n[e] = n0 + nb
            el = time.time() - t0
            print(f"train sample {si+1}/{len(samples)} {el:.0f}s", flush=True)
    M = torch.bmm(D.transpose(1, 2), D).contiguous()  # D^T D (NE,512,512)
    Lm = torch.linalg.cholesky(M + 1e-8 * torch.eye(INTER, device="cuda"))
    A_all = torch.empty(NE, HIDDEN, INTER, device="cuda")
    Q_all = torch.empty(NE, INTER, dmax, device="cuda")
    V_all = torch.empty(NE, HIDDEN, dmax, device="cuda")
    BS = 16
    for st in range(0, NE, BS):
        en = min(st + BS, NE)
        C = Cxx[st:en]
        tr = C.diagonal(dim1=-2, dim2=-1).mean(-1)
        lam = (lam_rel * tr).clamp_min(1e-8)
        Cf = C + lam[:, None, None] * torch.eye(HIDDEN, device="cuda")
        try:
            L = torch.linalg.cholesky(Cf)
            A = torch.cholesky_solve(Cxh[st:en], L)
        except Exception:
            A = torch.linalg.solve(Cf, Cxh[st:en])
        A_all[st:en] = A
        S = torch.bmm(Cxh[st:en].transpose(1, 2), A)
        Lb = Lm[st:en]
        B = torch.bmm(Lb.transpose(1, 2), torch.bmm(S, Lb))
        B = 0.5 * (B + B.transpose(1, 2))
        _, W = torch.linalg.eigh(B)
        W = W[:, :, -dmax:].flip(-1)
        Q = torch.bmm(Lb, W)
        u = torch.linalg.solve_triangular(Lb.transpose(1, 2), W, upper=True)
        V = torch.bmm(D[st:en], u)
        Q_all[st:en], V_all[st:en] = Q, V
    print(f"fit done {time.time()-t0:.0f}s", flush=True)
    del Cxx, Cxh
    torch.cuda.empty_cache()
    return A_all, Q_all, V_all, mx, mh, M, n


def val_pass(val_samples, G, U, Wr, A_all, Q_all, mx_tr, mh_tr, M, dims):
    dmax = max(dims)
    cnt = torch.zeros(NE, device="cuda")
    err = torch.zeros(NE, len(dims), device="cuda")
    cross = torch.zeros(NE, dmax, device="cuda")
    pred2 = torch.zeros(NE, dmax, device="cuda")
    y2 = torch.zeros(NE, device="cuda")
    err_full = torch.zeros(NE, device="cuda")
    tail2 = torch.zeros(NE, device="cuda")
    silu2 = torch.zeros(NE, device="cuda")
    ratio_sum = torch.zeros(NE, device="cuda")
    with torch.no_grad():
        for arr in val_samples:
            x = torch.from_numpy(np.array(arr)).to("cuda", torch.float32).reshape(-1, HIDDEN)
            tok, exp = group_topk(x, Wr)
            for e, idx in split_groups(tok, exp):
                xs = x[idx]
                xe = F.linear(xs, G[e])
                ue = F.linear(xs, U[e])
                hs = tail_fn(xe) * ue
                hs_silu = F.silu(xe) * ue
                Me = M[e]
                # raw output magnitude (differentiable metric: ||H D^T||^2 = H M H^T)
                t2 = ((hs @ Me) * hs).sum(-1)
                s2 = ((hs_silu @ Me) * hs_silu).sum(-1)
                tail2[e] += t2.sum()
                silu2[e] += s2.sum()
                ratio_sum[e] += (t2 / s2.clamp_min(1e-12)).sum()
                # centered by training stats
                xc = xs - mx_tr[e]
                hres = hs - mh_tr[e]
                y2[e] += ((hres @ Me) * hres).sum()
                h = xc @ A_all[e]
                diff = hres - h
                err_full[e] += ((diff @ Me) * diff).sum()
                a = hres @ Q_all[e]
                b = h @ Q_all[e]
                cross[e] += (a * b).sum(0)
                pred2[e] += (b * b).sum(0)
                cnt[e] += xs.shape[0]
        for j, d in enumerate(dims):
            c = cross[:, :d].sum(1)
            p = pred2[:, :d].sum(1)
            err[:, j] = y2 - 2 * c + p
    return dict(cnt=cnt, err=err, y2=y2, err_full=err_full, tail2=tail2, silu2=silu2,
                ratio_sum=ratio_sum)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=39)
    ap.add_argument("--train-samples", type=int, default=0)
    ap.add_argument("--val-samples", type=int, default=8)
    ap.add_argument("--dims", type=str, default="8,16,32,64,128,256")
    ap.add_argument("--lam-rel", type=float, default=1e-4)
    ap.add_argument("--out", type=str, default=str(ROOT / "exam/tail/results_exam0.json"))
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(0)

    x8 = np.load(DATA / "moe_as_ivf/layers/layer_39.npy", mmap_mode="r")
    xv = np.load(DATA / "fitlog/exam0/x_layer39_val8.npy", mmap_mode="r")
    sources = [(x8, s) for s in range(len(x8) - 1)]
    for name in ["x_layer39_extra", "x_layer39_extra2", "x_layer39_extra3", "x_layer39_extra4",
                 "x_layer39_more64", "x_layer39_more128", "x_layer39_more128b"]:
        f = np.load(DATA / f"fitlog/exam0/{name}.npy", mmap_mode="r")
        sources += [(f, s) for s in range(len(f))]
    if args.train_samples <= 0:
        args.train_samples = len(sources)
    train = [np.array(f[s]) for f, s in sources[:args.train_samples]]
    val = [np.array(xv[s]) for s in range(min(args.val_samples, len(xv)))]
    dims = [int(d) for d in args.dims.split(",")]
    print(f"train samples={len(train)} val samples={len(val)} dims={dims} layer={args.layer}",
          flush=True)

    G, U, D, Wr = load_layer(args.layer)
    A_all, Q_all, V_all, mx, mh, M, n_tr = train_pass(train, G, U, D, Wr, args.lam_rel, max(dims))
    r = val_pass(val, G, U, Wr, A_all, Q_all, mx, mh, M, dims)

    cnt = r["cnt"]
    valid = cnt > 0
    n_tr_t = torch.tensor(n_tr, device="cuda")
    y2_res, y2_raw = r["y2"], r["tail2"]
    out = {
        "layer": args.layer, "lam_rel": args.lam_rel,
        "train_samples": len(train), "val_samples": len(val),
        "train_pairs_median": float(np.median(n_tr)), "train_pairs_min": int(min(n_tr)),
        "val_pairs_median": float(cnt[valid].median().item()),
        "tail_silu_norm_ratio": float((r["ratio_sum"][valid] / cnt[valid]).median().item()),
        "tail_silu_energy_ratio": float((r["tail2"].sum() / r["silu2"].sum()).item()),
        "full_linear": {
            "rel_res": float((r["err_full"][valid].sum() / y2_res[valid].sum()).sqrt().item()),
            "rel_raw": float((r["err_full"][valid].sum() / y2_raw[valid].sum()).sqrt().item()),
        },
        "dims": {},
    }
    for j, d in enumerate(dims):
        e = r["err"][:, j]
        rel_exp = (e[valid] / y2_res[valid].clamp_min(1e-18)).sqrt()
        out["dims"][str(d)] = {
            "rel_res": float((e[valid].sum() / y2_res[valid].sum()).sqrt().item()),
            "rel_raw": float((e[valid].sum() / y2_raw[valid].sum()).sqrt().item()),
            "rel_res_median": float(rel_exp.median().item()),
            "rel_res_p10": float(rel_exp.quantile(0.1).item()),
            "rel_res_p90": float(rel_exp.quantile(0.9).item()),
        }
    out["by_train_pairs"] = {}
    for lo in [0, 2048, 8192, 32768]:
        sel = valid & (n_tr_t >= lo)
        if not sel.any():
            continue
        row = {"experts": int(sel.sum())}
        for j, d in enumerate(dims):
            row[str(d)] = float((r["err"][sel, j].sum() / y2_res[sel].sum()).sqrt().item())
        row["full"] = float((r["err_full"][sel].sum() / y2_res[sel].sum()).sqrt().item())
        out["by_train_pairs"][f">={lo}"] = row
    print(json.dumps(out, indent=2), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
