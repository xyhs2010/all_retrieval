"""Full-model sparse-FFN finetune for layers [start_layer..39] (96GB GPU target)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
TOKENS = DATA / "text/tokens455.npy"
TOKENS738 = DATA / "text/tokens738.npy"
TOKENS5738 = DATA / "text/tokens5738.npy"
TOKENS_VAL8 = DATA / "text/tokens_val8.npy"
PREP = DATA / "fitlog/exam40"
Z_FILES = [
    (32, DATA / "fitlog/exam4/cache/z39_main.npy"),
    (199, DATA / "fitlog/exam4/cache/z39_extra167.npy"),
    (327, DATA / "fitlog/exam4/cache/z39_more128.npy"),
    (455, DATA / "fitlog/exam40/z_more128b.npy"),
]
Z_EXTRA283 = DATA / "fitlog/exam40/z_more283.npy"
if Z_EXTRA283.exists():
    Z_FILES.append((738, Z_EXTRA283))
Z_EXTRA5000 = DATA / "fitlog/exam40/z_more5000.npy"
if Z_EXTRA5000.exists():
    Z_FILES.append((5738, Z_EXTRA5000))
HIDDEN, INTER, NE, TOPK = 2048, 512, 256, 8
NK = NE * INTER
THR = 0.7
VAL_S = 7
T_FULL, N_POS = 4096, 4095


def z_sample(s, idx_np, seq_len, z_file=None):
    """Return normal final hidden rows idx_np (<seq_len) for sample s."""
    if z_file is not None:
        arr = np.load(z_file, mmap_mode="r")
        return torch.from_numpy(np.array(arr[s][idx_np], dtype=np.float32)).to(
            "cuda", torch.bfloat16)
    prev = 0
    for hi, path in Z_FILES:
        if s < hi:
            arr = np.load(path, mmap_mode="r")
            return torch.from_numpy(np.array(arr[s - prev][idx_np], dtype=np.float32)).to(
                "cuda", torch.bfloat16)
        prev = hi
    raise IndexError(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--nsamples", type=int, default=455)
    ap.add_argument("--tokens-file", type=Path, default=None)
    ap.add_argument("--z-file", type=Path, default=None)
    ap.add_argument("--val-file", type=Path, default=None)
    ap.add_argument("--weights-file", type=Path, default=None)
    ap.add_argument("--val-weights-file", type=Path, default=None)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-scale", type=float, default=3e-2)
    ap.add_argument("--lr-router", type=float, default=1e-5)
    ap.add_argument("--lr-lora", type=float, default=1e-3)
    ap.add_argument("--wd-router", type=float, default=0.0)
    ap.add_argument("--wd-lora", type=float, default=0.0)
    ap.add_argument("--wd-base", type=float, default=0.0)
    ap.add_argument("--save-every-eval", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--top-pct", type=float, default=0.03)
    ap.add_argument("--loss-tokens", type=int, default=1024)
    ap.add_argument("--loss-chunk", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--bf16-down", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--kd", type=float, default=0.5)
    ap.add_argument("--kd-temp", type=float, default=1.0)
    ap.add_argument("--hidden-mse", type=float, default=0.0)
    ap.add_argument("--hmse-min-ratio", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--lr-min-ratio", type=float, default=1.0)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--train-eval-n", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--h-in-main", type=Path, default=None)
    ap.add_argument("--h-in-val8", type=Path, default=None)
    ap.add_argument("--out-root", type=Path, default=DATA / "fitlog/exam40/run")
    ap.add_argument("--res-file", type=Path, default=ROOT / "exam/fitlog/results_exam40.json")
    ap.add_argument("--init-dir", type=Path, default=None)
    ap.add_argument("--select-top1", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    LTR = args.seq_len
    K = max(1, int(round(NK * args.top_pct)))
    R = args.lora_r

    if args.tokens_file is not None:
        tok_path = args.tokens_file
    else:
        tok_path = TOKENS5738 if args.nsamples > 738 else (TOKENS738 if args.nsamples > 455 else TOKENS)
    tokens_all = np.load(tok_path)[:args.nsamples]
    weights_all = np.load(args.weights_file, mmap_mode="r") if args.weights_file is not None else None
    tokens_val8 = np.load(TOKENS_VAL8)
    val_tokens = np.load(args.val_file) if args.val_file is not None else None
    val_weights = (np.load(args.val_weights_file, mmap_mode="r")
                   if args.val_weights_file is not None else None)
    train_samples = (list(range(args.nsamples)) if args.val_file is not None
                     else [s for s in range(args.nsamples) if s != VAL_S])

    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lm = model.model.language_model
    lm_head = model.lm_head.weight.detach().to("cuda", torch.bfloat16)
    from safetensors import safe_open
    idx_map = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    with safe_open(str(MODEL / idx_map["model.language_model.norm.weight"]),
                   framework="pt", device="cpu") as f:
        gamma = f.get_tensor("model.language_model.norm.weight").to("cuda", torch.float32) + 1.0

    layers_idx = list(range(args.start_layer, 40))
    infos = {}
    g_init = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    lora_v_tpl = torch.randn(R, HIDDEN, device="cuda", generator=g_init, dtype=torch.float32) * 0.01
    for l in layers_idx:
        layer = lm.layers[l]
        layer.to("cuda")
        mlp = layer.mlp
        gu = mlp.experts.gate_up_proj.detach()
        G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
        U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
        dw = mlp.experts.down_proj.detach()
        D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
        wr_orig = mlp.gate.weight.detach().float().clone()
        mlp.experts = None
        del gu, dw
        torch.cuda.empty_cache()
        pd = PREP / f"layer_{l:02d}"
        a0 = torch.from_numpy(np.load(pd / "a0.npy")).to("cuda", torch.float32)
        bias0 = torch.from_numpy(np.load(pd / "bias.npy")).to("cuda", torch.float32)
        scale0 = float(np.load(pd / "scale.npy")[0])
        P = {
            "sg": torch.nn.Parameter(torch.ones(NK, device="cuda", dtype=torch.float32)),
            "sr": torch.nn.Parameter(torch.full((NK,), 2.0, device="cuda", dtype=torch.float32)),
            "bias": torch.nn.Parameter(bias0.clone()),
            "scale": torch.nn.Parameter(torch.tensor(scale0, device="cuda", dtype=torch.float32)),
            "wr": torch.nn.Parameter(wr_orig.clone()),
            "lu": torch.nn.Parameter(torch.zeros(NK, R, device="cuda", dtype=torch.float32)),
            "lv": torch.nn.Parameter(lora_v_tpl.clone()),
        }
        if args.init_dir is not None:
            f = args.init_dir / f"layer_{l:02d}.pt"
            if f.exists():
                sd = torch.load(f, map_location="cuda")
                with torch.no_grad():
                    for k in ("sg", "sr", "bias", "scale", "wr", "lu", "lv"):
                        if k in sd:
                            P[k].data.copy_(sd[k])
        for k in ("sg", "sr", "bias", "scale", "wr", "lu", "lv"):
            P[k + "_ref"] = P[k].detach().clone()
        infos[l] = {"layer": layer, "G": G, "U": U, "D": D, "inv_a0": 1.0 / a0, "P": P}
        del a0, bias0, wr_orig
        print(f"loaded layer {l:02d} {time.time()-t0:.1f}s", flush=True)

    # masks/pe for train seq length LTR and full eval T_FULL
    def make_masks(L, dev="cuda"):
        dummy = torch.zeros(1, L, HIDDEN, dtype=torch.bfloat16, device=dev)
        full_pos = torch.arange(L, device=dev).view(1, 1, -1).expand(4, 1, -1)
        text_pos = full_pos[0]
        pe = tuple(t.to(dev) for t in lm.rotary_emb(dummy, full_pos[1:]))
        mk = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
              "cache": None, "position_ids": text_pos}
        m_full = create_causal_mask(**mk)
        m_lin = create_recurrent_attention_mask(**mk)
        if m_full is not None:
            m_full = m_full.to(dev)
        if m_lin is not None:
            m_lin = m_lin.to(dev)
        return pe, text_pos, m_full, m_lin

    tr_masks = make_masks(LTR)
    ev_masks = make_masks(T_FULL)
    lm.embed_tokens.to("cuda") if args.start_layer == 0 else None

    def sparse_chunk(xbc, info, Df, sg, sr, bias, scale, wr, lu, lv):
        G, U, inv_a0 = info["G"], info["U"], info["inv_a0"]
        xf = xbc.float()
        logits = F.linear(xbc, G).float()
        logits.mul_((sg * inv_a0).unsqueeze(0))
        r = xf @ wr.T
        logits.view(-1, NE, INTER).addcmul_(r.unsqueeze(2), sr.view(NE, INTER).unsqueeze(0))
        logits.add_(bias)
        logits.addmm_(xf @ lv.T, lu.T)
        vals, top = torch.topk(logits, K, dim=-1, sorted=False)
        w = torch.softmax(vals, dim=-1)
        up_x = F.linear(xbc, U)
        sel = w * up_x.gather(1, top).float()
        if Df.dtype == torch.bfloat16:
            coef = torch.zeros_like(logits, dtype=torch.bfloat16).scatter_(1, top, sel.to(torch.bfloat16))
            return (coef @ Df).float() * scale
        coef = torch.zeros_like(logits).scatter_(1, top, sel)
        return scale * (coef @ Df)

    def layer_fn(info, masks):
        pe_, pos_, mfull_, mlin_ = masks
        layer = info["layer"]

        def fn(h, sg, sr, bias, scale, wr, lu, lv):
            xin = layer.input_layernorm(h)
            if layer.block_type == "full_attention":
                a, _ = layer.self_attn(hidden_states=xin, position_embeddings=pe_,
                                       attention_mask=mfull_, cache=None, position_ids=pos_)
            else:
                a = layer.linear_attn(hidden_states=xin, cache=None, attention_mask=mlin_)
            hmid = h + a
            x2 = layer.post_attention_layernorm(hmid)
            x2d = x2.reshape(-1, HIDDEN)
            sh = (layer.mlp.shared_expert(x2d)
                  * torch.sigmoid(layer.mlp.shared_expert_gate(x2d)))
            chunks = []
            Df = info["D"] if args.bf16_down else info["D"].float()
            for st in range(0, x2d.shape[0], args.chunk):
                xbc = x2d[st:st + args.chunk]
                chunks.append(sparse_chunk(xbc, info, Df, sg, sr, bias, scale, wr, lu, lv))
            ffn = torch.cat(chunks, 0).to(torch.bfloat16)
            out = sh + ffn
            return hmid + out.reshape(h.shape)
        return fn

    def forward_hidden(h, masks, use_ckpt):
        for l in layers_idx:
            info = infos[l]
            p = info["P"]
            fn = layer_fn(info, masks)
            p_args = [p["sg"], p["sr"], p["bias"], p["scale"], p["wr"], p["lu"], p["lv"]]
            if use_ckpt:
                h = checkpoint(fn, h, *p_args, use_reentrant=True)
            else:
                h = fn(h, *p_args)
        return h

    h_in_main = np.load(args.h_in_main, mmap_mode="r") if args.h_in_main is not None else None
    h_in_val = np.load(args.h_in_val8, mmap_mode="r") if args.h_in_val8 is not None else None

    def get_h_in(s):
        if h_in_main is not None:
            arr = h_in_main[s] if s < len(h_in_main) else h_in_main[s]  # indexed by sample id
        else:
            tok = tokens_all[s]
            ids = torch.from_numpy(tok.astype(np.int64)).unsqueeze(0).to("cuda")
            return lm.embed_tokens(ids)
        return torch.from_numpy(np.array(arr)).to("cuda", torch.bfloat16).unsqueeze(0)

    def eval_tokens(tok_arr, idxs, masks, h_arr=None, w_arr=None):
        ranks, soft = [], []
        with torch.no_grad():
            for j in idxs:
                tok = tok_arr[j] if tok_arr is not None else None
                if h_arr is not None:
                    h = torch.from_numpy(np.array(h_arr[j])).to("cuda", torch.bfloat16).unsqueeze(0)
                else:
                    ids = torch.from_numpy(tok_arr[j].astype(np.int64)).unsqueeze(0).to("cuda")
                    h = lm.embed_tokens(ids)
                h = forward_hidden(h, masks, False).squeeze(0)[:N_POS]
                tgt = torch.from_numpy(tok_arr[j, 1:N_POS + 1].astype(np.int64)).cuda()
                wj = w_arr[j, 1:N_POS + 1] if w_arr is not None else None
                for st in range(0, N_POS, 512):
                    en = min(st + 512, N_POS)
                    hb = h[st:en].to(torch.bfloat16)
                    hf = hb.float()
                    hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
                    lg = F.linear(hn, lm_head).float()
                    t = tgt[st:en]
                    tl = lg.gather(1, t[:, None])
                    rk_c = (lg > tl).sum(1).cpu()
                    sf_c = (tl.squeeze(1) - torch.logsumexp(lg, -1)).cpu()
                    if wj is not None:
                        keep = torch.from_numpy(np.asarray(wj[st:en]) > 0)
                        rk_c = rk_c[keep]
                        sf_c = sf_c[keep]
                    ranks.append(rk_c)
                    soft.append(sf_c)
        rk = torch.cat(ranks).numpy()
        ss = torch.cat(soft).numpy()
        return {"top1": float((rk < 1).mean()), "top10": float((rk < 10).mean()),
                "mean": float(rk.mean()), "soft_mean": float(ss.mean())}

    def eval_all():
        if val_tokens is not None:
            e = eval_tokens(val_tokens, list(range(len(val_tokens))), ev_masks, None, val_weights)
            res = {"val": e, "val9": e}
            if args.train_eval_n > 0:
                res["train"] = eval_tokens(tokens_all, train_samples[:args.train_eval_n], ev_masks,
                                           None, weights_all)
            return res
        with torch.no_grad():
            s7 = eval_tokens(tokens_all, [VAL_S], ev_masks,
                             h_in_main if h_in_main is not None else None)
            v8 = eval_tokens(tokens_val8, list(range(len(tokens_val8))), ev_masks,
                             h_in_val if h_in_val is not None else None)
        na, nb = N_POS, len(tokens_val8) * N_POS
        val9 = {k: (s7[k] * na + v8[k] * nb) / (na + nb) for k in s7}
        res = {"val": s7, "val8": v8, "val9": val9}
        if args.train_eval_n > 0:
            tr_idx = [s for s in range(args.nsamples) if s != VAL_S][:args.train_eval_n]
            res["train"] = eval_tokens(tokens_all, tr_idx, ev_masks, h_in_main)
        return res

    all_params = []
    groups = {"base": [], "scale": [], "router": [], "lora": []}
    for l in layers_idx:
        p = infos[l]["P"]
        groups["base"] += [p["sg"], p["sr"], p["bias"]]
        groups["scale"] += [p["scale"]]
        groups["router"] += [p["wr"]]
        groups["lora"] += [p["lu"], p["lv"]]
    opt = torch.optim.AdamW([
        {"params": groups["base"], "lr": args.lr},
        {"params": groups["scale"], "lr": args.lr_scale},
        {"params": groups["router"], "lr": args.lr_router},
        {"params": groups["lora"], "lr": args.lr_lora},
    ], weight_decay=0.0)
    base_lrs = [pg["lr"] for pg in opt.param_groups]
    history = []
    perm_pool = []

    def save_state(state):
        args.out_root.mkdir(parents=True, exist_ok=True)
        for l in layers_idx:
            cap = {k: state[l][k].detach().cpu() for k in ("sg", "sr", "bias", "scale", "wr", "lu", "lv")}
            torch.save(cap, args.out_root / f"layer_{l:02d}.pt")

    def token_loss(hc, zc, tc, wc=None):
        hb = hc.to(torch.bfloat16)
        hf = hb.float()
        hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
        lg = F.linear(hn, lm_head).float()
        ce_vec = F.cross_entropy(lg, tc, reduction="none")
        if wc is not None:
            wsum = wc.sum().clamp_min(1e-8)
            ce = (ce_vec * wc).sum() / wsum
        else:
            ce = ce_vec.mean()
        if args.kd > 0:
            with torch.no_grad():
                ztn = (zc * torch.rsqrt(zc.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
                teacher = F.linear(ztn, lm_head).float()
            T = args.kd_temp
            kd_vec = F.kl_div(F.log_softmax(lg / T, dim=-1), F.softmax(teacher / T, dim=-1),
                              reduction="none").sum(-1) * (T * T)
            kd = (kd_vec * wc).sum() / wsum if wc is not None else kd_vec.mean()
            out = (1.0 - args.kd) * ce + args.kd * kd
            return out, ce.detach(), kd.detach()
        return ce, ce.detach(), ce.detach() * 0

    before = eval_all()
    best = before["val9"]["top1"] if args.select_top1 else before["val9"]["soft_mean"]
    best_state = {l: {k: v.detach().clone() for k, v in infos[l]["P"].items()
                      if isinstance(v, torch.nn.Parameter)} for l in layers_idx}
    print(f"before: {before} mem={torch.cuda.memory_allocated()/2**30:.1f}G "
          f"t={time.time()-t0:.1f}s", flush=True)
    torch.set_grad_enabled(True)
    for step in range(1, args.steps + 1):
        if args.shuffle:
            if not perm_pool:
                perm_pool = [int(x) for x in rng.permutation(train_samples)]
            s = perm_pool.pop(0)
        else:
            s = train_samples[int(rng.integers(0, len(train_samples)))]
        if args.start_layer == 0:
            ids = torch.from_numpy(tokens_all[s, :LTR].astype(np.int64)).unsqueeze(0).to("cuda")
            h = lm.embed_tokens(ids)
        else:
            arr = h_in_main[s][:LTR]
            h = torch.from_numpy(np.array(arr)).to("cuda", torch.bfloat16).unsqueeze(0)
        h = forward_hidden(h, tr_masks, True).squeeze(0)
        npos = LTR - 1
        if args.loss_tokens >= npos:
            sel = np.arange(npos)
        else:
            sel = np.sort(rng.choice(npos, size=args.loss_tokens, replace=False))
        sel_t = torch.from_numpy(sel).cuda()
        hs = h[sel_t]
        tgt = torch.from_numpy(tokens_all[s, sel + 1].astype(np.int64)).cuda()
        if weights_all is not None:
            wt_all = torch.from_numpy(
                np.asarray(weights_all[s, sel + 1], dtype=np.float32)).cuda()
        else:
            wt_all = torch.ones(len(sel), device="cuda", dtype=torch.float32)
        zt = z_sample(s, sel, LTR, args.z_file).float() if (args.kd > 0 or args.hidden_mse > 0) else None
        if args.loss_chunk > 0:
            loss = torch.zeros((), device="cuda")
            ce_val = kd_val = 0.0
            total = len(sel)
            wt_sum = wt_all.sum().clamp_min(1e-8)
            for cs in range(0, total, args.loss_chunk):
                en = min(cs + args.loss_chunk, total)
                wc = wt_all[cs:en]
                w = float(wc.sum().detach()) / float(wt_sum)
                if w == 0.0:
                    continue
                zc = zt[cs:en] if zt is not None else None
                if torch.is_grad_enabled():
                    out_c, ce_c, kd_c = checkpoint(token_loss, hs[cs:en], zc, tgt[cs:en], wc,
                                                   use_reentrant=True)
                else:
                    out_c, ce_c, kd_c = token_loss(hs[cs:en], zc, tgt[cs:en], wc)
                loss = loss + out_c * w
                ce_val += float(ce_c.detach()) * w
                kd_val += float(kd_c.detach()) * w
        else:
            loss, ce_loss, kd_loss = token_loss(hs, zt, tgt, wt_all)
            ce_val, kd_val = float(ce_loss), float(kd_loss)
        hmse_val = hmse_w = None
        if args.hidden_mse > 0:
            hsf = hs.float()
            hv = ((hsf - zt).pow(2).sum(-1) / zt.pow(2).sum(-1).clamp_min(1e-8))
            hmse = (hv * wt_all).sum() / wt_all.sum().clamp_min(1e-8)
            hmse_val = float(hmse.item())
            hmse_w = args.hidden_mse
            if args.hmse_min_ratio < 1.0:
                frac = 0.5 * (1 + np.cos(np.pi * step / args.steps))
                hmse_w *= args.hmse_min_ratio + (1.0 - args.hmse_min_ratio) * frac
            loss = loss + hmse_w * hmse
            hmse = None
        if zt is not None:
            del zt
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_([p for g in groups.values() for p in g], args.clip)
        opt.step()
        if args.lr_min_ratio < 1.0:
            frac = 0.5 * (1 + np.cos(np.pi * step / args.steps))
            fac = args.lr_min_ratio + (1 - args.lr_min_ratio) * frac
            for pg, b_lr in zip(opt.param_groups, base_lrs):
                pg["lr"] = b_lr * fac
        if args.wd_router > 0 or args.wd_lora > 0 or args.wd_base > 0:
            with torch.no_grad():
                for l in layers_idx:
                    p = infos[l]["P"]
                    if args.wd_router > 0:
                        p["wr"].data.add_(p["wr_ref"] - p["wr"].data, alpha=args.lr_router * args.wd_router)
                    if args.wd_lora > 0:
                        p["lu"].data.add_(p["lu_ref"] - p["lu"].data, alpha=args.lr_lora * args.wd_lora)
                        p["lv"].data.add_(p["lv_ref"] - p["lv"].data, alpha=args.lr_lora * args.wd_lora)
                    if args.wd_base > 0:
                        for k in ("sg", "sr", "bias"):
                            p[k].data.add_(p[k + "_ref"] - p[k].data, alpha=args.lr * args.wd_base)
                        p["scale"].data.add_(p["scale_ref"] - p["scale"].data,
                                             alpha=args.lr_scale * args.wd_base)
        if step % args.eval_every == 0 or step == 1 or step == args.steps:
            ev = eval_all()
            row = {"step": step, "loss": float(loss.item()), "ce": ce_val,
                   "kd": kd_val, "hmse": hmse_val, "hw": hmse_w,
                   "time": round(time.time() - t0, 1), **ev}
            history.append(row)
            print(f"step {step:4d} loss={loss.item():.4f} ce={ce_val:.4f} kd={kd_val:.4f} "
                  f"hmse={hmse_val} hw={hmse_w} train={ev.get('train')} val9={ev['val9']} "
                  f"t={time.time()-t0:.1f}s", flush=True)
            score = ev["val9"]["top1"] if args.select_top1 else ev["val9"]["soft_mean"]
            if score > best:
                best = score
                best_state = {l: {k: v.detach().clone() for k, v in infos[l]["P"].items()
                                  if isinstance(v, torch.nn.Parameter)} for l in layers_idx}
                if args.save_every_eval:
                    save_state(best_state)
        del h, hs, loss
    if best_state is not None:
        for l, sd in best_state.items():
            with torch.no_grad():
                for k, v in sd.items():
                    infos[l]["P"][k].data.copy_(v)
        save_state(best_state)
    res = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
           "before": before, "history": history,
           "best": eval_all()}
    print("saved", args.out_root, f"t={time.time()-t0:.1f}s", flush=True)
    args.res_file.parent.mkdir(parents=True, exist_ok=True)
    args.res_file.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
