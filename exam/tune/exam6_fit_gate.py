"""exam6: hybrid topk + FFN-output loss for gate1_w (ffn_dist vs ffn_normal)."""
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
OUT = DATA / "tune/exam6"
METRICS = ROOT / "exam/tune/results/exam6_metrics.json"

N_LAYERS, N_EXPERTS, INTER, HIDDEN, TOPK = 40, 256, 512, 2048, 8
NK = N_EXPERTS * INTER
N_ALL_TOKENS = 32 * 4096
SPARSE_K = int(round(NK * 0.01))


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def expert_init_c(X_sel, Wr, chunk=256):
    a_sum = torch.zeros(N_EXPERTS, dtype=torch.float64, device="cuda")
    n = len(X_sel)
    with torch.inference_mode():
        for st in range(0, n, chunk):
            en = min(st + chunk, n)
            x = torch.from_numpy(X_sel[st:en]).to("cuda", torch.bfloat16)
            p = torch.softmax(F.linear(x, Wr).float(), dim=-1)
            a = p.pow(2)
            a = a / a.sum(-1, keepdim=True)
            a_sum += a.double().sum(0)
    return (a_sum / n).float()


def teacher_prep(X_sel, G, U, D, Wr, neg, target_kind="normal", topk_silu=False, chunk=128):
    n = len(X_sel)
    target = torch.empty(n, HIDDEN, dtype=torch.float32, device="cuda")
    pos = np.empty((n, SPARSE_K), dtype=np.int32)
    negs = np.empty((n, neg), dtype=np.int32) if neg > 0 else None
    with torch.inference_mode():
        for st in range(0, n, chunk):
            en = min(st + chunk, n)
            x = torch.from_numpy(X_sel[st:en]).to("cuda", torch.bfloat16)
            nn = x.shape[0]
            gate_x = F.linear(x, G)
            up_x = F.linear(x, U)
            act = F.silu(gate_x) * up_x
            probs = torch.softmax(F.linear(x, Wr).float(), dim=-1)
            p2 = probs.pow(2)
            p2 = p2 / p2.sum(-1, keepdim=True)
            gx = gate_x.view(nn, N_EXPERTS, INTER).float()
            if topk_silu:
                imp = F.silu(gx) * p2[:, :, None]
            else:
                imp = gx * p2[:, :, None]
            del gx
            idx = torch.topk(imp.reshape(nn, NK), SPARSE_K + neg, dim=-1, largest=True, sorted=True).indices
            pos[st:en] = idx[:, :SPARSE_K].cpu().numpy()
            if neg > 0:
                negs[st:en] = idx[:, SPARSE_K:SPARSE_K + neg].cpu().numpy()
            if target_kind in ("normal", "normal_minus_diff", "normal_joint_diff"):
                tw, ti = torch.topk(probs, TOPK, dim=-1)
                tw = tw / tw.sum(-1, keepdim=True)
                wn = torch.zeros(nn, N_EXPERTS, dtype=act.dtype, device="cuda")
                wn.scatter_(1, ti, tw.to(act.dtype))
                target[st:en] = ((act.view(nn, N_EXPERTS, INTER) * wn[:, :, None]).reshape(nn, NK) @ D).float()
            else:
                w = torch.zeros(nn, NK, dtype=act.dtype, device="cuda")
                sel = idx[:, :SPARSE_K]
                w.scatter_(1, sel, p2.gather(1, sel // INTER).to(act.dtype))
                target[st:en] = ((act * w) @ D).float()
    return target, pos, negs


def dist_ffn(x, W1, U, D, beta=None, alpha=None, full_softmax=False):
    t = F.linear(x, W1)
    u = F.linear(x, U)
    if full_softmax:
        w = F.softmax(t * beta, dim=1)
        if alpha is not None:
            w = w * alpha
        return t, (w * u) @ D
    vals, sel = torch.topk(t, SPARSE_K, dim=1, largest=True, sorted=False)
    if beta is None:
        w = vals
    else:
        w = F.softmax(vals * beta, dim=1)
        if alpha is not None:
            w = w * alpha
    coeff = torch.zeros_like(t).scatter_(1, sel, w * u.gather(1, sel))
    return t, coeff @ D


def eval_val(X_sel, target, W1, U, D, va_idx, chunk=128, Wd=None, bd=None, beta=None, alpha=None, full_softmax=False):
    se = 0.0
    cos = 0.0
    n = len(va_idx)
    with torch.inference_mode():
        for st in range(0, n, chunk):
            ii = va_idx[st:st + chunk]
            x = torch.from_numpy(X_sel[ii]).to("cuda", torch.float32)
            _, pred = dist_ffn(x, W1, U, D, beta=beta, alpha=alpha, full_softmax=full_softmax)
            if Wd is not None:
                pred = pred + x @ Wd + bd
            y = target[ii]
            se += ((pred - y) ** 2).sum().item()
            cos += F.cosine_similarity(pred, y, dim=-1).sum().item()
    return se / (n * HIDDEN), cos / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=39)
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--val-tokens", type=int, default=512)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--neg", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--target", choices=["normal", "sparse", "normal_minus_diff", "normal_joint_diff"], default="normal")
    ap.add_argument("--topk-silu", action="store_true")
    ap.add_argument("--pure-ffn", action="store_true")
    ap.add_argument("--diff-init-zero", action="store_true")
    ap.add_argument("--softmax-weight", action="store_true")
    ap.add_argument("--full-softmax", action="store_true")
    ap.add_argument("--beta-growth", type=float, default=1.0)
    ap.add_argument("--beta-mult", type=float, default=1.0)
    ap.add_argument("--freeze-beta", action="store_true")
    ap.add_argument("--freeze-alpha", action="store_true")
    args = ap.parse_args()

    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = f"model.language_model.layers.{args.layer}.mlp"
    gu = get_tensor(idx_w, f"{key}.experts.gate_up_proj")
    G = gu[:, :INTER].reshape(NK, HIDDEN).to("cuda", torch.bfloat16)
    U = gu[:, INTER:].reshape(NK, HIDDEN).to("cuda", torch.float32)
    del gu
    dw = get_tensor(idx_w, f"{key}.experts.down_proj")
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).to("cuda", torch.float32)
    del dw
    Wr = get_tensor(idx_w, f"{key}.gate.weight").to("cuda", torch.bfloat16)

    rng = np.random.default_rng(args.seed)
    token_idx = rng.permutation(N_ALL_TOKENS)[:args.tokens]
    Xmm = np.load(LAYERS / f"layer_{args.layer:02d}.npy", mmap_mode="r").reshape(N_ALL_TOKENS, HIDDEN)
    X_sel = np.ascontiguousarray(Xmm[token_idx])

    nval = args.val_tokens
    va_idx = np.arange(nval)
    tr_idx = np.arange(nval, args.tokens)
    t0 = time.time()
    target, pos, negs = teacher_prep(X_sel, G, U.to(torch.bfloat16), D.to(torch.bfloat16), Wr, args.neg, args.target, args.topk_silu)
    Wd_param = None
    bd_param = None
    if args.target == "normal_minus_diff":
        wd = torch.from_numpy(np.load(ROOT / "data/tune/exam1/weights" / f"layer_{args.layer:02d}_all_W.npy").astype(np.float32)).to("cuda")
        bd = torch.from_numpy(np.load(ROOT / "data/tune/exam1/weights" / f"layer_{args.layer:02d}_all_b.npy").astype(np.float32)).to("cuda")
        with torch.inference_mode():
            for st in range(0, len(X_sel), 256):
                en = min(st + 256, len(X_sel))
                xt = torch.from_numpy(X_sel[st:en]).to("cuda", torch.float32)
                target[st:en] -= xt @ wd + bd
        del wd, bd
        torch.cuda.empty_cache()
    if args.target == "normal_joint_diff":
        if args.diff_init_zero:
            Wd_param = torch.nn.Parameter(torch.zeros(HIDDEN, HIDDEN, device="cuda"))
            bd_param = torch.nn.Parameter(torch.zeros(HIDDEN, device="cuda"))
        else:
            wd0 = np.load(ROOT / "data/tune/exam1/weights" / f"layer_{args.layer:02d}_all_W.npy").astype(np.float32)
            bd0 = np.load(ROOT / "data/tune/exam1/weights" / f"layer_{args.layer:02d}_all_b.npy").astype(np.float32)
            Wd_param = torch.nn.Parameter(torch.from_numpy(wd0).to("cuda"))
            bd_param = torch.nn.Parameter(torch.from_numpy(bd0).to("cuda"))
    print(f"teacher ready ({time.time() - t0:.1f}s)", flush=True)
    c = expert_init_c(X_sel[tr_idx], Wr)
    del Wr
    W1_init = G.to(torch.float32)
    if args.softmax_weight or args.full_softmax:
        c = None
        print("softmax-weight mode: no per-expert init scaling", flush=True)
    else:
        W1_init.view(N_EXPERTS, INTER, HIDDEN).mul_(c[:, None, None])
    del G
    W1 = torch.nn.Parameter(W1_init)
    print(f"W1 params={W1.numel() / 1e6:.1f}M", flush=True)

    pos_t = torch.from_numpy(pos).to("cuda").long()
    neg_t = torch.from_numpy(negs).to("cuda").long() if negs is not None else None
    beta = None
    alpha = None
    if args.softmax_weight or args.full_softmax:
        with torch.inference_mode():
            ii = tr_idx[:256]
            xb = torch.from_numpy(X_sel[ii]).to("cuda", torch.float32)
            t0 = F.linear(xb, W1)
            u0 = F.linear(xb, U)
            if args.full_softmax:
                spread = float(t0.std().item())
                beta0 = args.beta_mult / max(spread, 1e-8)
                w0 = F.softmax(t0 * beta0, dim=1)
                raw = (w0 * u0) @ D
            else:
                vals0, sel0 = torch.topk(t0, SPARSE_K, dim=1, largest=True, sorted=False)
                spread = float((vals0[:, 0] - vals0[:, -1]).mean().item())
                beta0 = 2.0 / max(spread, 1e-8)
                w0 = F.softmax(vals0 * beta0, dim=1)
                coeff = torch.zeros_like(t0).scatter_(1, sel0, w0 * u0.gather(1, sel0))
                raw = coeff @ D
            ys = target[ii]
            a0 = float((raw * ys).sum() / raw.pow(2).sum().clamp_min(1e-12))
        beta = torch.nn.Parameter(torch.tensor(beta0, device="cuda"))
        alpha = torch.nn.Parameter(torch.tensor(a0, device="cuda"))
        print(f"softmax init: spread={spread:.4g} beta0={beta0:.4g} alpha0={a0:.4g}", flush=True)
    mse0, cos0 = eval_val(X_sel, target, W1, U, D, va_idx, Wd=Wd_param, bd=bd_param,
                          beta=beta, alpha=alpha, full_softmax=args.full_softmax)
    target_scale = float(target[va_idx].pow(2).mean().item())
    print(f"init val mse={mse0:.6g} cos={cos0:.4f} target_scale={target_scale:.6g}", flush=True)

    params = [W1]
    if Wd_param is not None:
        params += [Wd_param, bd_param]
    if beta is not None:
        if not args.freeze_beta:
            params += [beta]
        if not args.freeze_alpha:
            params += [alpha]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng_tr = np.random.default_rng(args.seed + 1)
    t1 = time.time()
    for step in range(1, args.steps + 1):
        progress = (step - 1) / max(args.steps - 1, 1)
        if args.pure_ffn or args.softmax_weight or args.full_softmax:
            w_topk, w_ffn = 0.0, 1.0
        else:
            w_topk = 1.0 - progress
            w_ffn = progress
        b = tr_idx[rng_tr.integers(0, len(tr_idx), size=args.batch)]
        x = torch.from_numpy(X_sel[b]).to("cuda", torch.float32)
        beta_eff = beta * (args.beta_growth ** progress) if beta is not None else None
        t, pred = dist_ffn(x, W1, U, D, beta=beta_eff, alpha=alpha, full_softmax=args.full_softmax)

        p = pos_t[b]
        lse = torch.logsumexp(t / args.temp, dim=-1)
        pos_mean = t.gather(1, p).mean(-1) / args.temp
        loss_ce = (lse - pos_mean).mean()
        if neg_t is not None:
            ns = t.gather(1, neg_t[b])
            loss_pair = F.softplus((ns - t.gather(1, p).mean(-1, keepdim=True) + args.margin) / args.temp).mean()
        else:
            loss_pair = torch.zeros((), device="cuda")
        loss_topk = loss_ce + loss_pair
        pred_total = pred + (x @ Wd_param + bd_param if Wd_param is not None else 0)
        loss_ffn = F.mse_loss(pred_total, target[b]) / max(target_scale, 1e-12)
        loss = w_topk * loss_topk + w_ffn * loss_ffn
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == 1:
            print(f"step {step:4d} total={loss.item():.4f} topk={loss_topk.item():.4f} "
                  f"ffn={loss_ffn.item():.4f} w=({w_topk:.2f},{w_ffn:.2f}) "
                  f"({time.time() - t1:.1f}s)", flush=True)
        del x, t, pred, loss
    val_mse, val_cos = eval_val(X_sel, target, W1.detach(), U, D, va_idx, Wd=Wd_param, bd=bd_param,
                                beta=(beta.detach() * args.beta_growth) if beta is not None else None,
                                alpha=alpha.detach() if alpha is not None else None,
                                full_softmax=args.full_softmax)
    print(f"after val mse={val_mse:.6g} cos={val_cos:.4f}", flush=True)
    row = {"layer": args.layer, "target": args.target, "topk_silu": args.topk_silu,
           "full_softmax": args.full_softmax, "beta_growth": args.beta_growth,
           "tokens": args.tokens, "steps": args.steps,
           "lr": args.lr, "init_val_mse": mse0, "init_val_cos": cos0,
           "val_mse": val_mse, "val_cos": val_cos, "target_scale": target_scale}
    m = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    m[f"layer{args.layer}_{args.target}_{'silu' if args.topk_silu else 'nosilu'}_lr{args.lr}_steps{args.steps}"] = row
    METRICS.write_text(json.dumps(m, indent=2))
    if args.save:
        OUT.mkdir(parents=True, exist_ok=True)
        suf = "_fullsoft" if args.full_softmax else ("_soft" if args.softmax_weight else ("_pure" if args.pure_ffn else ""))
        np.save(OUT / f"layer_{args.layer:02d}_{args.target}{suf}_W.npy", W1.detach().half().cpu().numpy())
        if beta is not None:
            np.save(OUT / f"layer_{args.layer:02d}_{args.target}{suf}_beta.npy",
                    np.array(float(beta.detach().cpu()) * args.beta_growth, dtype=np.float32))
            np.save(OUT / f"layer_{args.layer:02d}_{args.target}{suf}_alpha.npy",
                    alpha.detach().cpu().numpy())
        if Wd_param is not None:
            suf = "_fullsoft" if args.full_softmax else ("_soft" if args.softmax_weight else ("_pure" if args.pure_ffn else ""))
            np.save(OUT / f"layer_{args.layer:02d}_{args.target}{suf}_Wdiff.npy", Wd_param.detach().cpu().numpy())
            np.save(OUT / f"layer_{args.layer:02d}_{args.target}{suf}_bdiff.npy", bd_param.detach().cpu().numpy())


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    main()
