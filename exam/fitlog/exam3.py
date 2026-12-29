"""log exam3: exam2 sparse FFN + per-expert rank-1 router correction, init from diff then CE finetune."""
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
X8 = DATA / "moe_as_ivf/layers/layer_39.npy"
XEX = DATA / "fitlog/exam0/x_layer39_extra.npy"
XEX2 = DATA / "fitlog/exam0/x_layer39_extra2.npy"
XEX3 = DATA / "fitlog/exam0/x_layer39_extra3.npy"
XEX4 = DATA / "fitlog/exam0/x_layer39_extra4.npy"
H32 = DATA / "fitlog/exam2/h39_mid32.npy"
HEX = DATA / "fitlog/exam2/h39_mid_extra103.npy"
XMORE = DATA / "fitlog/exam0/x_layer39_more64.npy"
HMORE = DATA / "fitlog/exam2/h39_mid_more64.npy"
XMORE128 = DATA / "fitlog/exam0/x_layer39_more128.npy"
HMORE128 = DATA / "fitlog/exam2/h39_mid_more128.npy"
GATE1 = DATA / "fitlog/exam0_all/gate1_proj.npy"
BIAS0 = DATA / "fitlog/exam0_all/bias.npy"
EX2 = DATA / "fitlog/exam2/finetune"
OUT = DATA / "fitlog/exam3"
RES1 = ROOT / "exam/fitlog/results_exam1.json"
RES = ROOT / "exam/fitlog/results_exam3.json"
HIDDEN, INTER, N_EXPERTS, TOPK = 2048, 512, 256, 8
NK = N_EXPERTS * INTER
SPARSE_K = int(round(NK * 0.01))
N_POS, VAL_S, EVAL_S = 4095, 7, 0


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-scale", type=float, default=1e-2)
    ap.add_argument("--lr-c", type=float, default=None)
    ap.add_argument("--init-lam", type=float, default=0.01)
    ap.add_argument("--max-up-norm", type=float, default=0.0)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--wd-scale", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--lr-min-ratio", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nsamples", type=int, default=135)
    ap.add_argument("--ex2-dir", type=Path, default=EX2)
    ap.add_argument("--from-init", action="store_true")
    args = ap.parse_args()
    lr_c = args.lr if args.lr_c is None else args.lr_c
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    gu = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu
    dw = get_tensor(idx, f"{key}.experts.down_proj").to("cuda", torch.bfloat16)
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    Df = D.float()
    del dw
    Wr_bf = get_tensor(idx, f"{key}.gate.weight").to("cuda", torch.bfloat16)
    Wr_f = Wr_bf.float()
    sh_gate = get_tensor(idx, f"{key}.shared_expert.gate_proj.weight").to("cuda", torch.bfloat16)
    sh_up = get_tensor(idx, f"{key}.shared_expert.up_proj.weight").to("cuda", torch.bfloat16)
    sh_down = get_tensor(idx, f"{key}.shared_expert.down_proj.weight").to("cuda", torch.bfloat16)
    sh_gate2 = get_tensor(idx, f"{key}.shared_expert_gate.weight").to("cuda", torch.bfloat16)
    lm_head = get_tensor(idx, "lm_head.weight").to("cuda", torch.bfloat16)
    gamma = get_tensor(idx, "model.language_model.norm.weight").to("cuda", torch.float32) + 1.0
    gate1 = torch.from_numpy(np.load(GATE1)).to("cuda", torch.float32)
    bias0 = torch.from_numpy(np.load(BIAS0)).to("cuda", torch.float32)
    if args.from_init:
        s_gate0 = torch.ones(NK, device="cuda", dtype=torch.float32)
        s_router0 = torch.full((NK,), 2.0, device="cuda", dtype=torch.float32)
        bias_ex2 = bias0.clone()
        scale0 = float(json.load(open(RES1))["scale"])
    else:
        s_gate0 = torch.from_numpy(np.load(args.ex2_dir / "s_gate.npy")).to("cuda", torch.float32)
        s_router0 = torch.from_numpy(np.load(args.ex2_dir / "s_router.npy")).to("cuda", torch.float32)
        bias_ex2 = torch.from_numpy(np.load(args.ex2_dir / "bias.npy")).to("cuda", torch.float32)
        scale0 = float(np.load(args.ex2_dir / "scale.npy")[0])
    print(f"weights loaded {time.time()-t0:.1f}s scale0={scale0:.4f}", flush=True)

    x8 = np.load(X8, mmap_mode="r")
    xex = np.load(XEX, mmap_mode="r")
    xex2 = np.load(XEX2, mmap_mode="r")
    xex3 = np.load(XEX3, mmap_mode="r")
    xex4 = np.load(XEX4, mmap_mode="r")
    h32 = np.load(H32, mmap_mode="r")
    hex_ = np.load(HEX, mmap_mode="r")
    xmore = np.load(XMORE, mmap_mode="r") if args.nsamples > 135 else None
    hmore = np.load(HMORE, mmap_mode="r") if args.nsamples > 135 else None
    xmore2 = np.load(XMORE128, mmap_mode="r") if args.nsamples > 199 else None
    hmore2 = np.load(HMORE128, mmap_mode="r") if args.nsamples > 199 else None
    tok135 = np.load(DATA / "text/tokens135.npy")
    if args.nsamples <= 135:
        tokens = tok135[:args.nsamples]
    elif args.nsamples <= 199:
        tokens = np.concatenate([tok135, np.load(DATA / "text/tokens_more64.npy")[:args.nsamples - 135]])
    else:
        tokens = np.concatenate([tok135, np.load(DATA / "text/tokens_more64.npy"),
                                 np.load(DATA / "text/tokens_more128.npy")[:args.nsamples - 199]])

    def x_sample(s):
        if s < 8:
            arr = x8[s]
        elif s < 32:
            arr = xex[s - 8]
        elif s < 64:
            arr = xex2[s - 32]
        elif s < 72:
            arr = xex3[s - 64]
        elif s < 135:
            arr = xex4[s - 72]
        elif s < 199:
            arr = xmore[s - 135]
        else:
            arr = xmore2[s - 199]
        return np.array(arr)[:N_POS]

    def h_sample(s):
        if s < 32:
            arr = h32[s]
        elif s < 135:
            arr = hex_[s - 32]
        elif s < 199:
            arr = hmore[s - 135]
        else:
            arr = hmore2[s - 199]
        return np.array(arr)[:N_POS]

    def load_split(samples):
        n = len(samples) * N_POS
        x = torch.empty(n, HIDDEN, dtype=torch.float16, device="cuda")
        h = torch.empty(n, HIDDEN, dtype=torch.float16, device="cuda")
        tgt = torch.empty(n, dtype=torch.long, device="cuda")
        for k, s in enumerate(samples):
            a, b = k * N_POS, (k + 1) * N_POS
            x[a:b] = torch.from_numpy(x_sample(s)).to("cuda", torch.float16)
            h[a:b] = torch.from_numpy(h_sample(s)).to("cuda", torch.float16)
            tgt[a:b] = torch.from_numpy(tokens[s, 1:N_POS + 1].astype(np.int64)).to("cuda")
        return x, h, tgt

    samples_tr = [s for s in range(args.nsamples) if s != VAL_S]
    x_tr, h_tr, tgt_tr = load_split(samples_tr)
    x_va, h_va, tgt_va = load_split([VAL_S])
    x_s0, h_s0, tgt_s0 = load_split([EVAL_S])
    n_tr = len(x_tr)
    te_idx = torch.from_numpy(np.sort(np.random.RandomState(123).choice(n_tr, 4095, replace=False))).to("cuda")
    x_te, h_te, tgt_te = x_tr[te_idx], h_tr[te_idx], tgt_tr[te_idx]
    print(f"data ready: n_tr={n_tr}, val={len(x_va)} {time.time()-t0:.1f}s", flush=True)

    def shared_expert(xb_bf):
        sh = F.linear(F.silu(F.linear(xb_bf, sh_gate)) * F.linear(xb_bf, sh_up), sh_down)
        return (sh * torch.sigmoid(F.linear(xb_bf, sh_gate2))).float()

    def sparse_raw(xb_f, xb_bf, sg, sr, bb):
        gx = xb_f @ gate1.T
        r = xb_f @ Wr_f.T
        logits = sg.unsqueeze(0) * gx + (r.unsqueeze(2) * sr.view(N_EXPERTS, INTER).unsqueeze(0)).reshape(-1, NK) + bb
        vals, top = torch.topk(logits, SPARSE_K, dim=-1, sorted=False)
        w = torch.exp(vals)
        up_x = F.linear(xb_bf, U).float()
        coef = torch.zeros_like(logits).scatter(1, top, w * up_x.gather(1, top))
        return coef @ Df

    def top8_router(xb_bf):
        probs = torch.softmax(F.linear(xb_bf, Wr_bf).float(), dim=-1)
        tw, ti = torch.topk(probs, TOPK, dim=-1)
        return tw / tw.sum(-1, keepdim=True), ti

    def correction(xb_f, upper, downer):
        xb_bf = xb_f.to(torch.bfloat16)
        tw, ti = top8_router(xb_bf)
        u_sel = upper[ti]
        dot = (u_sel * xb_f.unsqueeze(1)).sum(-1)
        d_sel = downer[ti]
        return ((tw * dot).unsqueeze(-1) * d_sel).sum(1)

    # ---- initialize up_c/down_c from diff on training set ----
    print("computing train diff for correction init...", flush=True)
    diff_all = torch.empty(n_tr, HIDDEN, dtype=torch.float32, device="cuda")
    route_idx = np.empty((n_tr, TOPK), dtype=np.int16)
    route_w = np.empty((n_tr, TOPK), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, n_tr, 1024):
            en = min(st + 1024, n_tr)
            xb_f = x_tr[st:en].float()
            xb_bf = xb_f.to(torch.bfloat16)
            gx = F.linear(xb_bf, G)
            ux = F.linear(xb_bf, U)
            act = F.silu(gx) * ux
            probs = torch.softmax(F.linear(xb_bf, Wr_bf).float(), dim=-1)
            tw, ti = torch.topk(probs, TOPK, dim=-1)
            tw = tw / tw.sum(-1, keepdim=True)
            route_idx[st:en] = ti.cpu().numpy()
            route_w[st:en] = tw.cpu().numpy()
            wn = torch.zeros(en - st, N_EXPERTS, dtype=act.dtype, device="cuda")
            wn.scatter_(1, ti, tw.to(act.dtype))
            normal = ((act.view(-1, N_EXPERTS, INTER) * wn[:, :, None]).reshape(-1, NK) @ D).float()
            sparse = scale0 * sparse_raw(xb_f, xb_bf, s_gate0, s_router0, bias_ex2)
            diff_all[st:en] = normal - sparse
            del gx, ux, act, probs, wn, normal, sparse
    del G, D
    torch.cuda.empty_cache()
    print(f"diff ready {time.time()-t0:.1f}s", flush=True)

    up_np = np.zeros((N_EXPERTS, HIDDEN), dtype=np.float32)
    down_np = np.zeros((N_EXPERTS, HIDDEN), dtype=np.float32)
    eye = torch.eye(HIDDEN, device="cuda", dtype=torch.float32)
    for e in range(N_EXPERTS):
        mask = route_idx == e
        rows, slots = np.nonzero(mask)
        if len(rows) == 0:
            continue
        w_e = torch.from_numpy(route_w[rows, slots]).to("cuda", torch.float32)
        idx_t = torch.from_numpy(rows).to("cuda")
        X_e = x_tr[idx_t].float()
        Y_e = diff_all[idx_t]
        ww = w_e * w_e
        v = (Y_e * ww[:, None]).sum(0)
        nv = v.norm()
        if nv < 1e-8:
            v = torch.randn(HIDDEN, device="cuda")
            nv = v.norm()
        v = v / nv
        for _ in range(3):
            v = Y_e.T @ (ww * (Y_e @ v))
            nv = v.norm()
            if nv > 0:
                v = v / nv
        d = v
        Xw = X_e * w_e[:, None]
        A = Xw.T @ Xw
        A = 0.5 * (A + A.T)
        rk = min(max(len(rows) - 1, 1), HIDDEN)
        lam = args.init_lam * torch.trace(A) / rk
        L = torch.linalg.cholesky(A + lam * eye)
        u = torch.zeros(HIDDEN, device="cuda")
        for _ in range(5):
            b_u = X_e.T @ (ww * (Y_e @ d))
            u = torch.cholesky_solve(b_u.unsqueeze(-1), L).squeeze(-1)
            ux = X_e @ u
            c = ww * ux
            d_new = Y_e.T @ c
            den = (ww * ux * ux).sum()
            if den <= 0:
                break
            d_new = d_new / den
            nrm = d_new.norm()
            if nrm <= 0:
                break
            d = d_new / nrm
            u = u * nrm
        un = u.detach().cpu().numpy()
        if args.max_up_norm > 0:
            nn = float(np.linalg.norm(un))
            if nn > args.max_up_norm:
                un = un * (args.max_up_norm / nn)
        up_np[e] = un
        down_np[e] = d.detach().cpu().numpy()
        if e % 32 == 0:
            print(f"init expert {e}/{N_EXPERTS} tokens={len(rows)} t={time.time()-t0:.1f}s", flush=True)
    del diff_all
    torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "init").mkdir(exist_ok=True)
    np.save(OUT / "init/up_c.npy", up_np)
    np.save(OUT / "init/down_c.npy", down_np)
    print(f"correction init done {time.time()-t0:.1f}s", flush=True)

    s_gate = torch.nn.Parameter(s_gate0.clone())
    s_router = torch.nn.Parameter(s_router0.clone())
    bias = torch.nn.Parameter(bias_ex2.clone())
    scale = torch.nn.Parameter(torch.tensor(scale0, device="cuda", dtype=torch.float32))
    up_c = torch.nn.Parameter(torch.from_numpy(up_np).to("cuda"))
    down_c = torch.nn.Parameter(torch.from_numpy(down_np).to("cuda"))
    SR = s_router.view(N_EXPERTS, INTER)

    @torch.no_grad()
    def eval_split(x, h, tgt, chunk=256):
        ranks, soft = [], []
        for st in range(0, len(x), chunk):
            en = min(st + chunk, len(x))
            xb_f, hb_f = x[st:en].float(), h[st:en].float()
            xb_bf = xb_f.to(torch.bfloat16)
            ffn = scale * sparse_raw(xb_f, xb_bf, s_gate, SR, bias)
            corr = correction(xb_f, up_c, down_c)
            hidden = hb_f + shared_expert(xb_bf) + ffn + corr
            hb = hidden.to(torch.bfloat16)
            hf = hb.float()
            hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
            lg = F.linear(hn, lm_head).float()
            t = tgt[st:en]
            tl = lg.gather(1, t[:, None])
            ranks.append((lg > tl).sum(1).cpu())
            soft.append((tl.squeeze(1) - torch.logsumexp(lg, -1)).cpu())
        rk = torch.cat(ranks).numpy()
        ss = torch.cat(soft).numpy()
        return {"top1": float((rk < 1).mean()), "top10": float((rk < 10).mean()),
                "mean": float(rk.mean()), "soft_mean": float(ss.mean())}

    opt = torch.optim.AdamW([{"params": [s_gate, s_router, bias], "lr": args.lr},
                             {"params": [up_c, down_c], "lr": lr_c},
                             {"params": [scale], "lr": args.lr_scale}],
                            weight_decay=0.0)
    base_lrs = [args.lr, lr_c, args.lr_scale]
    inits = [(s_gate, s_gate.detach().clone(), args.lr),
             (s_router, s_router.detach().clone(), args.lr),
             (bias, bias.detach().clone(), args.lr),
             (scale, scale.detach().clone(), args.lr_scale),
             (up_c, up_c.detach().clone(), lr_c),
             (down_c, down_c.detach().clone(), lr_c)]
    all_params = (s_gate, s_router, bias, scale, up_c, down_c)
    use_ema = args.ema > 0
    ema_ps = [p.detach().clone() for p in all_params] if use_ema else None

    def eval_with(ps, x, h, tgt):
        if ps is None:
            return eval_split(x, h, tgt)
        saved = [p.data.clone() for p in all_params]
        with torch.no_grad():
            for p, q in zip(all_params, ps):
                p.data.copy_(q)
        res = eval_split(x, h, tgt)
        with torch.no_grad():
            for p, q in zip(all_params, saved):
                p.data.copy_(q)
        return res

    before = {"val": eval_with(ema_ps, x_va, h_va, tgt_va),
              "train_sub": eval_with(ema_ps, x_te, h_te, tgt_te),
              "sample0": eval_with(ema_ps, x_s0, h_s0, tgt_s0)}
    print(f"after init: val={before['val']} train_sub={before['train_sub']} "
          f"sample0={before['sample0']} t={time.time()-t0:.1f}s", flush=True)

    history = []
    best_soft = before["val"]["soft_mean"]
    best_state = (s_gate.detach().clone(), s_router.detach().clone(), bias.detach().clone(),
                  float(scale.item()), up_c.detach().clone(), down_c.detach().clone())
    torch.set_grad_enabled(True)
    for step in range(1, args.steps + 1):
        bi = torch.from_numpy(rng.integers(0, n_tr, size=args.batch)).to("cuda")
        xb_f, hb_f, t = x_tr[bi].float(), h_tr[bi].float(), tgt_tr[bi]
        xb_bf = xb_f.to(torch.bfloat16)
        with torch.no_grad():
            shared = shared_expert(xb_bf)
        ffn = scale * sparse_raw(xb_f, xb_bf, s_gate, SR, bias)
        corr = correction(xb_f, up_c, down_c)
        hidden = hb_f + shared + ffn + corr
        hb = hidden.to(torch.bfloat16)
        hf = hb.float()
        hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
        lg = F.linear(hn, lm_head).float()
        loss = F.cross_entropy(lg, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_([s_gate, s_router, bias, scale, up_c, down_c], args.clip)
        opt.step()
        if args.wd > 0 or args.wd_scale > 0:
            with torch.no_grad():
                for pr, p0, lrg in inits:
                    wd_eff = args.wd_scale if pr is scale else args.wd
                    if wd_eff > 0:
                        pr.data.add_(p0 - pr.data, alpha=lrg * wd_eff)
        if use_ema:
            with torch.no_grad():
                for e, p in zip(ema_ps, all_params):
                    e.mul_(args.ema).add_(p.detach(), alpha=1 - args.ema)
        if args.lr_min_ratio < 1.0:
            frac = 0.5 * (1 + np.cos(np.pi * step / args.steps))
            fac = args.lr_min_ratio + (1 - args.lr_min_ratio) * frac
            for pg, b_lr in zip(opt.param_groups, base_lrs):
                pg["lr"] = b_lr * fac
        if step % args.eval_every == 0 or step == 1 or step == args.steps:
            ev = eval_with(ema_ps, x_va, h_va, tgt_va)
            ev_tr = eval_with(ema_ps, x_te, h_te, tgt_te)
            row = {"step": step, "scale": float(scale.item()), "loss": float(loss.item()),
                   "val": ev, "train_sub": ev_tr, "time": round(time.time() - t0, 1)}
            history.append(row)
            print(f"step {step:4d} loss={loss.item():.4f} scale={scale.item():.3f} "
                  f"train top1={ev_tr['top1']:.4f} soft={ev_tr['soft_mean']:.4f} | "
                  f"val top1={ev['top1']:.4f} soft={ev['soft_mean']:.4f} "
                  f"t={time.time()-t0:.1f}s", flush=True)
            if ev["soft_mean"] > best_soft:
                best_soft = ev["soft_mean"]
                if use_ema:
                    best_state = (ema_ps[0].clone(), ema_ps[1].clone(), ema_ps[2].clone(),
                                  float(ema_ps[3].item()), ema_ps[4].clone(), ema_ps[5].clone())
                else:
                    best_state = (s_gate.detach().clone(), s_router.detach().clone(), bias.detach().clone(),
                                  float(scale.item()), up_c.detach().clone(), down_c.detach().clone())
        del ffn, corr, hidden, hb, hf, hn, lg, loss

    sg, sr, bb, bs, uc, dc = best_state
    s_gate.data.copy_(sg); s_router.data.copy_(sr); bias.data.copy_(bb); scale.data.fill_(bs)
    up_c.data.copy_(uc); down_c.data.copy_(dc)
    torch.set_grad_enabled(False)
    res = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "init_scale": scale0, "after_init": before,
           "best_val": eval_split(x_va, h_va, tgt_va),
           "best_train_sub": eval_split(x_te, h_te, tgt_te),
           "best_sample0": eval_split(x_s0, h_s0, tgt_s0),
           "best_scale": bs, "history": history}
    print(f"best: val={res['best_val']} train_sub={res['best_train_sub']} "
          f"sample0={res['best_sample0']} scale={bs:.3f}", flush=True)
    RES.write_text(json.dumps(res, indent=2))
    fin = OUT / "finetune"
    fin.mkdir(exist_ok=True)
    np.save(fin / "s_gate.npy", sg.cpu().numpy())
    np.save(fin / "s_router.npy", sr.cpu().numpy())
    np.save(fin / "bias.npy", bb.cpu().numpy())
    np.save(fin / "scale.npy", np.array([bs], dtype=np.float32))
    np.save(fin / "up_c.npy", uc.cpu().numpy())
    np.save(fin / "down_c.npy", dc.cpu().numpy())


if __name__ == "__main__":
    main()
