"""exam7: layer39 sparse FFN with softmax over all neurons, router weight + LoRA, CE+KD."""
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
XMORE128B = DATA / "fitlog/exam0/x_layer39_more128b.npy"
HMORE128B = DATA / "fitlog/exam2/h39_mid_more128b.npy"
VAL8_X = DATA / "fitlog/exam0/x_layer39_val8.npy"
VAL8_H = DATA / "fitlog/exam2/h39_mid_val8.npy"
VAL8_T = DATA / "text/tokens_val8.npy"
GATE1 = DATA / "fitlog/exam0_all/gate1_proj.npy"
BIAS0 = DATA / "fitlog/exam0_all/bias.npy"
RES1 = ROOT / "exam/fitlog/results_exam1.json"
OUT = DATA / "fitlog/exam2/finetune"
RES = ROOT / "exam/fitlog/results_exam2.json"
HIDDEN, INTER, N_EXPERTS = 2048, 512, 256
NK = N_EXPERTS * INTER
SPARSE_K = int(round(NK * 0.01))
N_POS, VAL_S, EVAL_S = 4095, 7, 0


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-scale", type=float, default=1e-2)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nsamples", type=int, default=135)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--wd-scale", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.0)
    ap.add_argument("--lr-min-ratio", type=float, default=1.0)
    ap.add_argument("--init-dir", type=Path, default=None)
    ap.add_argument("--aux-mse", type=float, default=0.0)
    ap.add_argument("--aux-mode", choices=["relmse", "cos"], default="relmse")
    ap.add_argument("--kd", type=float, default=0.0)
    ap.add_argument("--kd-temp", type=float, default=1.0)
    ap.add_argument("--extra-val", action="store_true")
    ap.add_argument("--cpu-data", action="store_true")
    ap.add_argument("--softmax-all", action="store_true")
    ap.add_argument("--softmax-topk", action="store_true")
    ap.add_argument("--top-pct", type=float, default=0.01)
    ap.add_argument("--s-mult", type=float, default=1.0)
    ap.add_argument("--reinit-scale", action="store_true")
    ap.add_argument("--train-router", action="store_true")
    ap.add_argument("--lora-r", type=int, default=0)
    ap.add_argument("--lr-router", type=float, default=None)
    ap.add_argument("--lr-lora", type=float, default=None)
    ap.add_argument("--wd-router", type=float, default=0.0)
    ap.add_argument("--wd-lora", type=float, default=0.0)
    ap.add_argument("--freeze-s", action="store_true")
    ap.add_argument("--out-root", type=Path, default=OUT)
    ap.add_argument("--res-file", type=Path, default=RES)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    gu = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    need_normal = args.aux_mse > 0 or args.kd > 0
    G_n = gu[:, :INTER].reshape(NK, HIDDEN).contiguous() if need_normal else None
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu
    dw = get_tensor(idx, f"{key}.experts.down_proj").to("cuda", torch.bfloat16)
    Df = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().float()
    del dw
    D_n = Df.to(torch.bfloat16) if need_normal else None
    Wr = get_tensor(idx, f"{key}.gate.weight").to("cuda", torch.float32)
    Wr_n = Wr.to(torch.bfloat16)
    sh_gate = get_tensor(idx, f"{key}.shared_expert.gate_proj.weight").to("cuda", torch.bfloat16)
    sh_up = get_tensor(idx, f"{key}.shared_expert.up_proj.weight").to("cuda", torch.bfloat16)
    sh_down = get_tensor(idx, f"{key}.shared_expert.down_proj.weight").to("cuda", torch.bfloat16)
    sh_gate2 = get_tensor(idx, f"{key}.shared_expert_gate.weight").to("cuda", torch.bfloat16)
    lm_head = get_tensor(idx, "lm_head.weight").to("cuda", torch.bfloat16)
    gamma = get_tensor(idx, "model.language_model.norm.weight").to("cuda", torch.float32) + 1.0
    gate1 = torch.from_numpy(np.load(GATE1)).to("cuda", torch.float32)
    bias0 = torch.from_numpy(np.load(BIAS0)).to("cuda", torch.float32)
    scale0 = json.load(open(RES1))["scale"]
    print(f"weights loaded {time.time()-t0:.1f}s, scale0={scale0:.4f}", flush=True)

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
    xmore3 = np.load(XMORE128B, mmap_mode="r") if args.nsamples > 327 else None
    hmore3 = np.load(HMORE128B, mmap_mode="r") if args.nsamples > 327 else None
    tok135 = np.load(DATA / "text/tokens135.npy")
    if args.nsamples <= 135:
        tokens = tok135[:args.nsamples]
    elif args.nsamples <= 199:
        tokens = np.concatenate([tok135, np.load(DATA / "text/tokens_more64.npy")[:args.nsamples - 135]])
    elif args.nsamples <= 327:
        tokens = np.concatenate([tok135, np.load(DATA / "text/tokens_more64.npy"),
                                 np.load(DATA / "text/tokens_more128.npy")[:args.nsamples - 199]])
    else:
        tokens = np.concatenate([tok135, np.load(DATA / "text/tokens_more64.npy"),
                                 np.load(DATA / "text/tokens_more128.npy"),
                                 np.load(DATA / "text/tokens_more128b.npy")[:args.nsamples - 327]])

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
        elif s < 327:
            arr = xmore2[s - 199]
        else:
            arr = xmore3[s - 327]
        return np.array(arr)[:N_POS]

    def h_sample(s):
        if s < 32:
            arr = h32[s]
        elif s < 135:
            arr = hex_[s - 32]
        elif s < 199:
            arr = hmore[s - 135]
        elif s < 327:
            arr = hmore2[s - 199]
        else:
            arr = hmore3[s - 327]
        return np.array(arr)[:N_POS]

    def load_split(samples):
        n = len(samples) * N_POS
        dev = "cpu" if args.cpu_data else "cuda"
        x = torch.empty(n, HIDDEN, dtype=torch.float16, device=dev)
        h = torch.empty(n, HIDDEN, dtype=torch.float16, device=dev)
        tgt = torch.empty(n, dtype=torch.long, device="cuda")
        for k, s in enumerate(samples):
            a, b = k * N_POS, (k + 1) * N_POS
            x[a:b] = torch.from_numpy(x_sample(s)).to(dev, torch.float16)
            h[a:b] = torch.from_numpy(h_sample(s)).to(dev, torch.float16)
            tgt[a:b] = torch.from_numpy(tokens[s, 1:N_POS + 1].astype(np.int64)).to("cuda")
        return x, h, tgt

    samples_tr = [s for s in range(args.nsamples) if s != VAL_S]
    x_tr, h_tr, tgt_tr = load_split(samples_tr)
    x_va, h_va, tgt_va = load_split([VAL_S])
    x_s0, h_s0, tgt_s0 = load_split([EVAL_S])
    x_v8 = h_v8 = tgt_v8 = None
    if args.extra_val:
        xv = np.load(VAL8_X, mmap_mode="r")
        hv = np.load(VAL8_H, mmap_mode="r")
        tv = np.load(VAL8_T)
        nv = len(xv) * N_POS
        x_v8 = torch.empty(nv, HIDDEN, dtype=torch.float16, device="cuda")
        h_v8 = torch.empty(nv, HIDDEN, dtype=torch.float16, device="cuda")
        tgt_v8 = torch.empty(nv, dtype=torch.long, device="cuda")
        for k in range(len(xv)):
            a, b = k * N_POS, (k + 1) * N_POS
            x_v8[a:b] = torch.from_numpy(np.array(xv[k])[:N_POS]).to("cuda", torch.float16)
            h_v8[a:b] = torch.from_numpy(np.array(hv[k])[:N_POS]).to("cuda", torch.float16)
            tgt_v8[a:b] = torch.from_numpy(tv[k, 1:N_POS + 1].astype(np.int64)).to("cuda")
    n_tr = len(x_tr)
    te_idx = torch.from_numpy(np.sort(np.random.RandomState(123).choice(n_tr, 4095, replace=False))).to("cuda")
    x_te, h_te, tgt_te = x_tr[te_idx], h_tr[te_idx], tgt_tr[te_idx]
    print(f"data ready: n_tr={n_tr}, val={len(x_va)} {time.time()-t0:.1f}s", flush=True)

    if args.init_dir is None:
        sg_init = torch.full((NK,), args.s_mult, device="cuda", dtype=torch.float32)
        sr_init = torch.full((NK,), 2.0 * args.s_mult, device="cuda", dtype=torch.float32)
        b_init = bias0.clone()
        sc_init = scale0
    else:
        sg_init = torch.from_numpy(np.load(args.init_dir / "s_gate.npy")).to("cuda", torch.float32)
        sr_init = torch.from_numpy(np.load(args.init_dir / "s_router.npy")).to("cuda", torch.float32)
        b_init = torch.from_numpy(np.load(args.init_dir / "bias.npy")).to("cuda", torch.float32)
        sc_init = float(np.load(args.init_dir / "scale.npy")[0])
    s_gate = torch.nn.Parameter(sg_init)
    s_router = torch.nn.Parameter(sr_init)
    bias = torch.nn.Parameter(b_init)
    if args.train_router:
        Wr_cur = torch.nn.Parameter(Wr.clone())
    else:
        Wr_cur = Wr
    if args.lora_r > 0:
        g = torch.Generator(device="cuda").manual_seed(args.seed + 1)
        lora_v = torch.nn.Parameter(
            torch.randn(args.lora_r, HIDDEN, device="cuda", generator=g, dtype=torch.float32) * 0.01)
        lora_u = torch.nn.Parameter(torch.zeros(NK, args.lora_r, device="cuda", dtype=torch.float32))
    else:
        lora_u = lora_v = None

    K_USE = max(1, int(round(NK * args.top_pct)))

    def sparse_raw(xb_f, xb_bf, Wr_cur_, lora_u_, lora_v_, up_x_=None, return_mass=False):
        with torch.no_grad():
            gx = xb_f @ gate1.T
        r = xb_f @ Wr_cur_.T
        logits = (s_gate.unsqueeze(0) * gx
                  + (r.unsqueeze(2) * s_router.view(N_EXPERTS, INTER).unsqueeze(0)).reshape(-1, NK)
                  + bias)
        if lora_u_ is not None:
            logits = logits + (xb_f @ lora_v_.T) @ lora_u_.T
        vals, top = torch.topk(logits, K_USE, dim=-1, sorted=False)
        if args.softmax_topk:
            w = torch.softmax(vals, dim=-1)
            mass = torch.ones(vals.shape[0], device=vals.device) if return_mass else None
        elif args.softmax_all:
            probs = torch.softmax(logits, dim=-1)
            w = probs.gather(1, top)
            mass = probs.gather(1, top).sum(1) if return_mass else None
        else:
            w = torch.exp(vals)
            mass = None
        up_x = up_x_ if up_x_ is not None else F.linear(xb_bf, U).float()
        coef = torch.zeros_like(logits).scatter(1, top, w * up_x.gather(1, top))
        raw = coef @ Df
        return (raw, mass) if return_mass else raw

    scale_init_val = sc_init
    if args.reinit_scale:
        assert need_normal, "reinit_scale requires normal target (enable kd)"
        sel_idx = torch.from_numpy(np.linspace(0, n_tr - 1, min(n_tr, 2048)).astype(np.int64)).to("cuda")
        num = torch.zeros((), device="cuda", dtype=torch.float64)
        den = torch.zeros((), device="cuda", dtype=torch.float64)
        mass_sum = 0.0
        nmass = 0
        with torch.no_grad():
            for st in range(0, len(sel_idx), 256):
                bi = sel_idx[st:st + 256]
                xb_f = x_tr[bi].to("cuda", torch.float32)
                xb_bf = xb_f.to(torch.bfloat16)
                ux_bf = F.linear(xb_bf, U)
                g_n = F.linear(xb_bf, G_n)
                act_n = F.silu(g_n) * ux_bf
                probs_n = torch.softmax(F.linear(xb_bf, Wr_n).float(), dim=-1)
                tw_n, ti_n = torch.topk(probs_n, 8, dim=-1)
                tw_n = tw_n / tw_n.sum(-1, keepdim=True)
                wn = torch.zeros(xb_f.shape[0], N_EXPERTS, dtype=act_n.dtype, device="cuda")
                wn.scatter_(1, ti_n, tw_n.to(act_n.dtype))
                normal = ((act_n.view(-1, N_EXPERTS, INTER) * wn[:, :, None]).reshape(-1, NK) @ D_n).float()
                raw, mass = sparse_raw(xb_f, xb_bf, Wr_cur, lora_u, lora_v,
                                       up_x_=ux_bf.float(), return_mass=True)
                num += (normal.double() * raw.double()).sum()
                den += raw.double().pow(2).sum()
                if mass is not None:
                    mass_sum += float(mass.mean().item()) * len(bi)
                    nmass += len(bi)
        scale_init_val = float(num / den)
        print(f"reinit scale={scale_init_val:.4f} top1_mass={mass_sum/max(nmass,1):.4f}",
              flush=True)
    scale0 = scale_init_val
    scale = torch.nn.Parameter(torch.tensor(scale0, device="cuda", dtype=torch.float32))
    SR = s_router.view(N_EXPERTS, INTER)

    def shared_expert(xb_bf):
        sh = F.linear(F.silu(F.linear(xb_bf, sh_gate)) * F.linear(xb_bf, sh_up), sh_down)
        return (sh * torch.sigmoid(F.linear(xb_bf, sh_gate2))).float()

    @torch.no_grad()
    def eval_split(x, h, tgt, chunk=256):
        ranks, soft = [], []
        for st in range(0, len(x), chunk):
            en = min(st + chunk, len(x))
            xb_f = x[st:en].to("cuda", torch.float32)
            hb_f = h[st:en].to("cuda", torch.float32)
            xb_bf = xb_f.to(torch.bfloat16)
            ffn = scale * sparse_raw(xb_f, xb_bf, Wr_cur, lora_u, lora_v)
            hidden = hb_f + shared_expert(xb_bf) + ffn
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


    if args.freeze_s:
        for pr in (s_gate, s_router, bias, scale):
            pr.requires_grad_(False)
    lr_router = args.lr if args.lr_router is None else args.lr_router
    lr_lora = args.lr if args.lr_lora is None else args.lr_lora
    def combine9(a, b):
        na, nb = len(x_va), len(x_v8)
        return {k: (a[k] * na + b[k] * nb) / (na + nb)
                for k in ("top1", "top10", "mean", "soft_mean")}

    groups = []
    for keys, prs, lr_g in [
        ("s_gate/s_router/bias", [s_gate, s_router, bias], args.lr),
        ("scale", [scale], args.lr_scale)]:
        ps = [p for p in prs if p.requires_grad]
        if ps:
            groups.append({"params": ps, "lr": lr_g})
    if args.train_router:
        groups.append({"params": [Wr_cur], "lr": lr_router})
    if lora_u is not None:
        groups.append({"params": [lora_u, lora_v], "lr": lr_lora})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    base_lrs = [g["lr"] for g in groups]
    inits = [(s_gate, s_gate.detach().clone(), args.lr),
             (s_router, s_router.detach().clone(), args.lr),
             (bias, bias.detach().clone(), args.lr),
             (scale, scale.detach().clone(), args.lr_scale)]
    use_ema = args.ema > 0
    ema_ps = [p.detach().clone() for p in (s_gate, s_router, bias, scale)] if use_ema else None

    def eval_with(ps, x, h, tgt):
        if ps is None:
            return eval_split(x, h, tgt)
        params = (s_gate, s_router, bias, scale)
        saved = [p.data.clone() for p in params]
        with torch.no_grad():
            for p, q in zip(params, ps):
                p.data.copy_(q)
        res = eval_split(x, h, tgt)
        with torch.no_grad():
            for p, q in zip(params, saved):
                p.data.copy_(q)
        return res

    before = {"val": eval_with(ema_ps, x_va, h_va, tgt_va),
              "train_sub": eval_with(ema_ps, x_te, h_te, tgt_te),
              "sample0": eval_with(ema_ps, x_s0, h_s0, tgt_s0)}
    if args.extra_val:
        before["val8"] = eval_with(ema_ps, x_v8, h_v8, tgt_v8)
        before["val9"] = combine9(before["val"], before["val8"])
    print(f"before: {before} t={time.time()-t0:.1f}s", flush=True)
    history = []
    best_soft = before["val9" if args.extra_val else "val"]["soft_mean"]
    def snap_state():
        d = {"s_gate": s_gate.detach().clone(), "s_router": s_router.detach().clone(),
             "bias": bias.detach().clone(), "scale": float(scale.item())}
        if args.train_router:
            d["router_weight"] = Wr_cur.detach().clone()
        if lora_u is not None:
            d["lora_u"] = lora_u.detach().clone()
            d["lora_v"] = lora_v.detach().clone()
        return d
    best_state = snap_state()
    torch.set_grad_enabled(True)
    for step in range(1, args.steps + 1):
        bi = torch.from_numpy(rng.integers(0, n_tr, size=args.batch)).to("cuda")
        xb_f = x_tr[bi].to("cuda", torch.float32)
        hb_f = h_tr[bi].to("cuda", torch.float32)
        t = tgt_tr[bi].to("cuda")
        xb_bf = xb_f.to(torch.bfloat16)
        with torch.no_grad():
            ux_bf = F.linear(xb_bf, U)
            up_x = ux_bf.float()
            shared = shared_expert(xb_bf)
        ffn = scale * sparse_raw(xb_f, xb_bf, Wr_cur, lora_u, lora_v, up_x_=up_x)
        hidden = hb_f + shared + ffn
        hb = hidden.to(torch.bfloat16)
        hf = hb.float()
        hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
        lg = F.linear(hn, lm_head).float()
        loss = F.cross_entropy(lg, t)
        if need_normal:
            with torch.no_grad():
                g_n = F.linear(xb_bf, G_n)
                act_n = F.silu(g_n) * ux_bf
                probs_n = torch.softmax(F.linear(xb_bf, Wr_n).float(), dim=-1)
                tw_n, ti_n = torch.topk(probs_n, 8, dim=-1)
                tw_n = tw_n / tw_n.sum(-1, keepdim=True)
                wn = torch.zeros(xb_f.shape[0], N_EXPERTS, dtype=act_n.dtype, device="cuda")
                wn.scatter_(1, ti_n, tw_n.to(act_n.dtype))
                normal_ffn = ((act_n.view(-1, N_EXPERTS, INTER) * wn[:, :, None]).reshape(-1, NK) @ D_n).float()
            if args.aux_mse > 0:
                if args.aux_mode == "cos":
                    rel = (1.0 - F.cosine_similarity(ffn, normal_ffn, dim=-1)).mean()
                else:
                    rel = ((ffn - normal_ffn).pow(2).sum(1) / normal_ffn.pow(2).sum(1).clamp_min(1e-8)).mean()
                loss = loss + args.aux_mse * rel
            if args.kd > 0:
                with torch.no_grad():
                    th = hb_f + shared + normal_ffn
                    thb = th.to(torch.bfloat16)
                    thf = thb.float()
                    thn = (thf * torch.rsqrt(thf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
                    teacher = F.linear(thn, lm_head).float()
                T = args.kd_temp
                kd_loss = F.kl_div(F.log_softmax(lg / T, dim=-1), F.softmax(teacher / T, dim=-1),
                                   reduction="batchmean") * (T * T)
                loss = (1.0 - args.kd) * loss + args.kd * kd_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_([p for p in [s_gate, s_router, bias, scale, Wr_cur, lora_u, lora_v]
                                            if p is not None], args.clip)
        opt.step()
        if (args.wd > 0 or args.wd_scale > 0) and not args.freeze_s:
            with torch.no_grad():
                for pr, p0, lrg in inits:
                    wd_eff = args.wd_scale if pr is scale else args.wd
                    if wd_eff > 0 and pr.requires_grad:
                        pr.data.add_(p0 - pr.data, alpha=lrg * wd_eff)
        if args.train_router and args.wd_router > 0:
            with torch.no_grad():
                Wr_cur.data.add_(Wr - Wr_cur.data, alpha=lr_router * args.wd_router)
        if lora_u is not None and args.wd_lora > 0:
            with torch.no_grad():
                for pr in (lora_u, lora_v):
                    pr.data.mul_(1.0 - lr_lora * args.wd_lora)
        if use_ema:
            with torch.no_grad():
                for e, p in zip(ema_ps, (s_gate, s_router, bias, scale)):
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
            extra = ""
            sel_soft = ev["soft_mean"]
            if args.extra_val:
                ev_v8 = eval_with(ema_ps, x_v8, h_v8, tgt_v8)
                row["val8"] = ev_v8
                ev_v9 = combine9(ev, ev_v8)
                row["val9"] = ev_v9
                sel_soft = ev_v9["soft_mean"]
                extra = (f" | val8 top1={ev_v8['top1']:.4f} soft={ev_v8['soft_mean']:.4f}"
                         f" | val9 top1={ev_v9['top1']:.4f} soft={ev_v9['soft_mean']:.4f}")
            history.append(row)
            print(f"step {step:3d} loss={loss.item():.4f} scale={scale.item():.3f} "
                  f"train top1={ev_tr['top1']:.4f} soft={ev_tr['soft_mean']:.4f} | "
                  f"val top1={ev['top1']:.4f} soft={ev['soft_mean']:.4f}{extra} "
                  f"t={time.time()-t0:.1f}s", flush=True)
            if sel_soft > best_soft:
                best_soft = sel_soft
                best_state = snap_state()
        del ffn, hidden, hb, hf, hn, lg, loss

    sg, sr, bb, bs = (best_state["s_gate"], best_state["s_router"],
                      best_state["bias"], best_state["scale"])
    s_gate.data.copy_(sg); s_router.data.copy_(sr); bias.data.copy_(bb); scale.data.fill_(bs)
    if args.train_router:
        Wr_cur.data.copy_(best_state["router_weight"])
    if lora_u is not None:
        lora_u.data.copy_(best_state["lora_u"])
        lora_v.data.copy_(best_state["lora_v"])
    torch.set_grad_enabled(False)
    res = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
           "init_scale": scale0, "before": before,
           "best_val": eval_split(x_va, h_va, tgt_va),
           "best_train_sub": eval_split(x_te, h_te, tgt_te),
           "best_sample0": eval_split(x_s0, h_s0, tgt_s0),
           "best_val8": eval_split(x_v8, h_v8, tgt_v8) if args.extra_val else None,
           "best_scale": bs, "history": history}
    if args.extra_val:
        res["best_val9"] = combine9(res["best_val"], res["best_val8"])
    print(f"best: val9={res.get('best_val9')} val={res['best_val']} "
          f"train_sub={res['best_train_sub']} sample0={res['best_sample0']} scale={bs:.3f}",
          flush=True)
    args.res_file.parent.mkdir(parents=True, exist_ok=True)
    args.res_file.write_text(json.dumps(res, indent=2))
    args.out_root.mkdir(parents=True, exist_ok=True)
    np.save(args.out_root / "s_gate.npy", sg.cpu().numpy())
    np.save(args.out_root / "s_router.npy", sr.cpu().numpy())
    np.save(args.out_root / "bias.npy", bb.cpu().numpy())
    np.save(args.out_root / "scale.npy", np.array([bs], dtype=np.float32))
    if args.train_router:
        np.save(args.out_root / "router_weight.npy", best_state["router_weight"].cpu().numpy())
    if lora_u is not None:
        np.save(args.out_root / "lora_u.npy", best_state["lora_u"].cpu().numpy())
        np.save(args.out_root / "lora_v.npy", best_state["lora_v"].cpu().numpy())


if __name__ == "__main__":
    main()
