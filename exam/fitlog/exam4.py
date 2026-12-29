"""exam4: replace layer39 + layer38 with sparse FFN and finetune jointly (small-scale, schemes A/B, KD)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
CACHE = DATA / "fitlog/exam4/cache"
H_MORE = CACHE / "h_in38_more128.npy"
Z_MORE = CACHE / "z39_more128.npy"
L38 = DATA / "fitlog/exam4/layer_38"
G39DIR = DATA / "fitlog/exam0_all"
EX2 = DATA / "fitlog/exam2/finetune"
OUT = DATA / "fitlog/exam4"
RES = ROOT / "exam/fitlog/results_exam4.json"
HIDDEN, INTER, NE, TOPK = 2048, 512, 256, 8
NK = NE * INTER
K = int(round(NK * 0.01))
T = 4096
N_POS = 4095
VAL_S = 7
CHUNK = 512


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps-a", type=int, default=200)
    ap.add_argument("--steps-b1", type=int, default=150)
    ap.add_argument("--steps-b2", type=int, default=150)
    ap.add_argument("--loss-tokens", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-scale", type=float, default=1e-2)
    ap.add_argument("--kd", type=float, default=0.5)
    ap.add_argument("--hidden-mse", type=float, default=0.0)
    ap.add_argument("--loss-chunk", type=int, default=512)
    ap.add_argument("--loss-ckpt", type=int, default=1)
    ap.add_argument("--lr39", type=float, default=None)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scheme", choices=["A", "B", "both"], default="both")
    ap.add_argument("--nsamples", type=int, default=32)
    ap.add_argument("--init38", type=Path, default=None)
    ap.add_argument("--init-state", type=Path, default=None)
    ap.add_argument("--select-top1", action="store_true")
    ap.add_argument("--train-router", action="store_true")
    ap.add_argument("--lora-r", type=int, default=0)
    ap.add_argument("--lr-router", type=float, default=None)
    ap.add_argument("--lr-lora", type=float, default=None)
    ap.add_argument("--wd-router", type=float, default=0.0)
    ap.add_argument("--wd-lora", type=float, default=0.0)
    ap.add_argument("--freeze-s", action="store_true")
    ap.add_argument("--out-root", type=Path, default=OUT)
    ap.add_argument("--res-file", type=Path, default=RES)
    ap.add_argument("--softmax-topk", action="store_true")
    ap.add_argument("--top-pct38", type=float, default=0.01)
    ap.add_argument("--top-pct39", type=float, default=0.01)
    ap.add_argument("--train-eval-n", type=int, default=2)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    K38 = max(1, int(round(NK * args.top_pct38)))
    K39 = max(1, int(round(NK * args.top_pct39)))

    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lm = model.model.language_model
    lm_head = model.lm_head.weight.detach().to("cuda")
    gamma = get_tensor(idx, "model.language_model.norm.weight").to("cuda", torch.float32) + 1.0
    l38 = lm.layers[38]
    l39 = lm.layers[39]
    l38.to("cuda")
    l39.to("cuda")
    dummy = torch.zeros(1, T, HIDDEN, dtype=torch.bfloat16, device="cuda")
    full_pos = torch.arange(T, device="cuda").view(1, 1, -1).expand(4, 1, -1)
    text_pos = full_pos[0]
    pe = tuple(t.to("cuda") for t in lm.rotary_emb(dummy, full_pos[1:]))
    mask_kwargs = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
                   "cache": None, "position_ids": text_pos}
    m_full = create_causal_mask(**mask_kwargs)
    m_lin = create_recurrent_attention_mask(**mask_kwargs)
    if m_full is not None:
        m_full = m_full.to("cuda")
    if m_lin is not None:
        m_lin = m_lin.to("cuda")
    LTR = args.seq_len
    full_pos_s = torch.arange(LTR, device="cuda").view(1, 1, -1).expand(4, 1, -1)
    pos_s = full_pos_s[0]
    pe_s = tuple(t.to("cuda") for t in lm.rotary_emb(dummy[:, :LTR], full_pos_s[1:]))
    mk_s = {"config": lm.config, "inputs_embeds": dummy[:, :LTR], "attention_mask": None,
            "cache": None, "position_ids": pos_s}
    m_full_s = create_causal_mask(**mk_s)
    m_lin_s = create_recurrent_attention_mask(**mk_s)
    if m_full_s is not None:
        m_full_s = m_full_s.to("cuda")
    if m_lin_s is not None:
        m_lin_s = m_lin_s.to("cuda")

    def layer_weights(layer):
        gu = layer.mlp.experts.gate_up_proj.detach()
        G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
        U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
        dw = layer.mlp.experts.down_proj.detach()
        Db = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
        Df = Db.float()
        Wr_bf = layer.mlp.gate.weight.detach().to(torch.bfloat16)
        Wr_f = Wr_bf.float()
        return G, U, Db, Df, Wr_bf, Wr_f

    G38, U38, Db38, Df38, Wr38_bf, Wr38 = layer_weights(l38)
    G39, U39, Db39, Df39, Wr39_bf, Wr39 = layer_weights(l39)
    g1_39 = torch.from_numpy(np.load(G39DIR / "gate1_proj.npy")).to("cuda", torch.float32)
    b39_init = torch.from_numpy(np.load(G39DIR / "bias.npy")).to("cuda", torch.float32)
    g1_38 = torch.from_numpy(np.load(L38 / "gate1_proj.npy")).to("cuda", torch.float32)
    b38_init = torch.from_numpy(np.load(L38 / "bias.npy")).to("cuda", torch.float32)
    sg39_init = torch.from_numpy(np.load(EX2 / "s_gate.npy")).to("cuda", torch.float32)
    sr39_init = torch.from_numpy(np.load(EX2 / "s_router.npy")).to("cuda", torch.float32)
    b39_ex2 = torch.from_numpy(np.load(EX2 / "bias.npy")).to("cuda", torch.float32)
    sc39_init = float(np.load(EX2 / "scale.npy")[0])
    print(f"weights loaded {time.time()-t0:.1f}s", flush=True)

    def shared38_from_x(x2d):
        return (l38.mlp.shared_expert(x2d)
                * torch.sigmoid(l38.mlp.shared_expert_gate(x2d)))

    # precompute per-sample layer38 hmid/x/shared (bf16 CPU tensors) and load z teacher
    h_in_main = np.load(CACHE / "h_in38_main.npy", mmap_mode="r")
    h_in_extra = np.load(CACHE / "h_in38_extra167.npy", mmap_mode="r") if args.nsamples > 32 else None
    h_in_val = np.load(CACHE / "h_in38_val8.npy", mmap_mode="r")
    h_in_more = np.load(H_MORE, mmap_mode="r") if args.nsamples > 199 else None
    z_main = np.load(CACHE / "z39_main.npy", mmap_mode="r")
    z_extra = np.load(CACHE / "z39_extra167.npy", mmap_mode="r") if args.nsamples > 32 else None
    z_more = np.load(Z_MORE, mmap_mode="r") if args.nsamples > 199 else None
    if args.nsamples <= 32:
        tok_main = np.load(DATA / "text/tokens.npy")[:args.nsamples]
    elif args.nsamples <= 199:
        tok_main = np.load(DATA / "text/tokens199.npy")[:args.nsamples]
    else:
        tok_main = np.concatenate([np.load(DATA / "text/tokens199.npy"),
                                   np.load(DATA / "text/tokens_more128.npy")[:args.nsamples - 199]])
    tok_val = np.load(DATA / "text/tokens_val8.npy")

    def prep_one(h_np):
        with torch.no_grad():
            h = torch.from_numpy(h_np).to("cuda", torch.bfloat16).unsqueeze(0)
            xin = l38.input_layernorm(h)
            a = l38.linear_attn(hidden_states=xin, cache=None, attention_mask=m_lin)
            hmid = h + a
            x2 = l38.post_attention_layernorm(hmid)
            x2d = x2.reshape(-1, HIDDEN)
            sh = shared38_from_x(x2d)
        return hmid.squeeze(0).cpu(), x2d.cpu(), sh.cpu()

    hmid_m, x_m, sh_m = [], [], []
    for s in range(args.nsamples):
        if s < 32:
            hnp = np.array(h_in_main[s])
        elif s < 199:
            hnp = np.array(h_in_extra[s - 32])
        else:
            hnp = np.array(h_in_more[s - 199])
        hm, xx, ss_ = prep_one(hnp)
        hmid_m.append(hm); x_m.append(xx); sh_m.append(ss_)
    hmid_v, x_v, sh_v = [], [], []
    for s in range(len(h_in_val)):
        hm, xx, ss_ = prep_one(np.array(h_in_val[s]))
        hmid_v.append(hm); x_v.append(xx); sh_v.append(ss_)
    print(f"precomputed layer38 hmid/x/shared {time.time()-t0:.1f}s", flush=True)

    def sparse_ffn(x2d, gate1, U, Df, Wr, sg, sr, bias, scale, lora_u=None, lora_v=None,
                   topk_k=None):
        n = x2d.shape[0]
        out = torch.empty(n, HIDDEN, device=x2d.device, dtype=torch.float32)
        SR = sr.view(NE, INTER)
        for st in range(0, n, CHUNK):
            en = min(st + CHUNK, n)
            xb_bf = x2d[st:en]
            xb = xb_bf.float()
            gx = xb @ gate1.T
            r = xb @ Wr.T
            logits = sg.unsqueeze(0) * gx + (r.unsqueeze(2) * SR.unsqueeze(0)).reshape(-1, NK) + bias
            if lora_u is not None:
                logits = logits + (xb @ lora_v.T) @ lora_u.T
            kk = K if topk_k is None else topk_k
            vals, top = torch.topk(logits, kk, dim=-1, sorted=False)
            if args.softmax_topk:
                w = torch.softmax(vals, dim=-1)
            else:
                w = torch.exp(vals)
            up_x = F.linear(xb_bf, U).float()
            coef = torch.zeros_like(logits).scatter(1, top, w * up_x.gather(1, top))
            out[st:en] = scale * (coef @ Df)
        return out

    # fit layer38 initial scale from diff on training samples (or load pretrained params)
    if args.init38 is not None:
        sg38_0 = torch.from_numpy(np.load(args.init38 / "s_gate.npy")).to("cuda", torch.float32)
        sr38_0 = torch.from_numpy(np.load(args.init38 / "s_router.npy")).to("cuda", torch.float32)
        b38_init = torch.from_numpy(np.load(args.init38 / "bias.npy")).to("cuda", torch.float32)
        sc38_init = float(np.load(args.init38 / "scale.npy")[0])
        print(f"loaded init38 from {args.init38}, scale={sc38_init:.4f} {time.time()-t0:.1f}s",
              flush=True)
    else:
        sg38_0 = torch.ones(NK, device="cuda", dtype=torch.float32)
        sr38_0 = torch.full((NK,), 2.0, device="cuda", dtype=torch.float32)
        num = torch.zeros((), device="cuda", dtype=torch.float64)
        den = torch.zeros((), device="cuda", dtype=torch.float64)
        with torch.no_grad():
            scale_samples = [s for s in range(min(32, args.nsamples)) if s != VAL_S]
            for s in scale_samples:
                x2d = x_m[s].to("cuda")
                n = x2d.shape[0]
                for st in range(0, n, CHUNK):
                    en = min(st + CHUNK, n)
                    xb_bf = x2d[st:en]
                    xb = xb_bf.float()
                    gx = F.linear(xb_bf, G38)
                    ux = F.linear(xb_bf, U38)
                    act = F.silu(gx) * ux
                    probs = torch.softmax(F.linear(xb_bf, Wr38_bf).float(), dim=-1)
                    tw, ti = torch.topk(probs, TOPK, dim=-1)
                    tw = tw / tw.sum(-1, keepdim=True)
                    wn = torch.zeros(xb.shape[0], NE, dtype=act.dtype, device="cuda")
                    wn.scatter_(1, ti, tw.to(act.dtype))
                    normal = ((act.view(-1, NE, INTER) * wn[:, :, None]).reshape(-1, NK) @ Db38).float()
                    raw = sparse_ffn(xb_bf, g1_38, U38, Df38, Wr38, sg38_0, sr38_0, b38_init,
                                     torch.ones((), device="cuda"), topk_k=K38)
                    num += (normal.double() * raw.double()).sum()
                    den += raw.double().pow(2).sum()
        sc38_init = float(num / den)
        print(f"layer38 initial scale={sc38_init:.4f} {time.time()-t0:.1f}s", flush=True)
    del G38, G39, Db38, Db39, Wr38_bf, Wr39_bf
    torch.cuda.empty_cache()

    def eval_specs(specs, sg38, sr38, b38, sc38, sg39, sr39, b39, sc39,
                   wr38=None, wr39=None, lora38=None, lora39=None):
        wr38_eff = Wr38 if wr38 is None else wr38
        wr39_eff = Wr39 if wr39 is None else wr39
        lu38, lv38 = (None, None) if lora38 is None else lora38
        lu39, lv39 = (None, None) if lora39 is None else lora39
        ranks, soft = [], []
        with torch.no_grad():
            for hm, xx, sh, tok in specs:
                xs_k = xx.to("cuda")
                hms_k = hm.to("cuda")
                shs_k = sh.to("cuda")
                f38 = sparse_ffn(xs_k, g1_38, U38, Df38, wr38_eff,
                                 sg38, sr38, b38, sc38, lu38, lv38, topk_k=K38).to(torch.bfloat16)
                h38 = hms_k + shs_k + f38
                xin = l39.input_layernorm(h38.unsqueeze(0))
                a, _ = l39.self_attn(hidden_states=xin, position_embeddings=pe,
                                     attention_mask=m_full, cache=None, position_ids=text_pos)
                hmid = h38.unsqueeze(0) + a
                x2 = l39.post_attention_layernorm(hmid)
                x2d = x2.reshape(-1, HIDDEN)
                sh39 = (l39.mlp.shared_expert(x2d)
                        * torch.sigmoid(l39.mlp.shared_expert_gate(x2d)))
                f39 = sparse_ffn(x2d, g1_39, U39, Df39, wr39_eff,
                                 sg39, sr39, b39, sc39, lu39, lv39, topk_k=K39).to(torch.bfloat16)
                h39 = (hmid.squeeze(0) + sh39 + f39)[:N_POS]
                tgt = torch.from_numpy(tok[1:N_POS + 1].astype(np.int64)).cuda()
                for st in range(0, N_POS, 512):
                    en = min(st + 512, N_POS)
                    hb = h39[st:en].to(torch.bfloat16)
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

    def val_specs():
        specs = [(hmid_m[7], x_m[7], sh_m[7], tok_main[7])]
        specs += [(hmid_v[s], x_v[s], sh_v[s], tok_val[s]) for s in range(len(tok_val))]
        return specs

    def train_specs():
        idxs = [i for i in range(min(4, args.nsamples)) if i != VAL_S][:args.train_eval_n]
        return [(hmid_m[i], x_m[i], sh_m[i], tok_main[i]) for i in idxs]

    def eval_val9(sg38, sr38, b38, sc38, sg39, sr39, b39, sc39,
                  wr38=None, wr39=None, lora38=None, lora39=None):
        return eval_specs(val_specs(), sg38, sr38, b38, sc38, sg39, sr39, b39, sc39,
                          wr38, wr39, lora38, lora39)

    def eval_train(sg38, sr38, b38, sc38, sg39, sr39, b39, sc39,
                   wr38=None, wr39=None, lora38=None, lora39=None):
        return eval_specs(train_specs(), sg38, sr38, b38, sc38, sg39, sr39, b39, sc39,
                          wr38, wr39, lora38, lora39)

    # precompute teacher hidden CPU tensor for main samples
    if args.nsamples > 199:
        z_cpu = torch.from_numpy(np.concatenate(
            [np.array(z_main), np.array(z_extra), np.array(z_more)]))
    elif args.nsamples > 32:
        z_cpu = torch.from_numpy(np.concatenate([np.array(z_main), np.array(z_extra)]))
    else:
        z_cpu = torch.from_numpy(np.array(z_main))

    def make_state():
        st = {
            "sg38": torch.nn.Parameter(sg38_0.clone()),
            "sr38": torch.nn.Parameter(sr38_0.clone()),
            "b38": torch.nn.Parameter(b38_init.clone()),
            "sc38": torch.nn.Parameter(torch.tensor(sc38_init, device="cuda", dtype=torch.float32)),
            "sg39": torch.nn.Parameter(sg39_init.clone()),
            "sr39": torch.nn.Parameter(sr39_init.clone()),
            "b39": torch.nn.Parameter(b39_ex2.clone()),
            "sc39": torch.nn.Parameter(torch.tensor(sc39_init, device="cuda", dtype=torch.float32)),
        }
        if args.train_router:
            st["wr38"] = torch.nn.Parameter(Wr38.clone())
            st["wr39"] = torch.nn.Parameter(Wr39.clone())
        if args.lora_r > 0:
            g = torch.Generator(device="cuda").manual_seed(args.seed + 1)
            v_init = torch.randn(args.lora_r, HIDDEN, device="cuda", generator=g,
                                 dtype=torch.float32) * 0.01
            st["u38"] = torch.nn.Parameter(torch.zeros(NK, args.lora_r, device="cuda", dtype=torch.float32))
            st["v38"] = torch.nn.Parameter(v_init.clone())
            st["u39"] = torch.nn.Parameter(torch.zeros(NK, args.lora_r, device="cuda", dtype=torch.float32))
            st["v39"] = torch.nn.Parameter(v_init.clone())
        if args.init_state is not None:
            with torch.no_grad():
                for k in st:
                    f = args.init_state / f"{k}.npy"
                    if not f.exists():
                        continue
                    v = np.load(f)
                    if v.ndim == 0:
                        st[k].data.fill_(float(v))
                    else:
                        st[k].data.copy_(torch.from_numpy(v).to("cuda"))
        return st

    def eval_state(st, train=False):
        l38l = (st["u38"], st["v38"]) if "u38" in st else None
        l39l = (st["u39"], st["v39"]) if "u39" in st else None
        fn = eval_train if train else eval_val9
        return fn(st["sg38"], st["sr38"], st["b38"], st["sc38"],
                  st["sg39"], st["sr39"], st["b39"], st["sc39"],
                  wr38=st.get("wr38"), wr39=st.get("wr39"),
                  lora38=l38l, lora39=l39l)

    def ffn_call(x2d, g1, U, Df, Wr, sg, sr, b, sc, lora_u=None, lora_v=None, topk_k=None):
        if lora_u is None:
            fn = lambda xx, a, bb, cc, dd, ww: sparse_ffn(
                xx, g1, U, Df, ww, a, bb, cc, dd, topk_k=topk_k)
            return checkpoint(fn, x2d, sg, sr, b, sc, Wr, use_reentrant=True)
        fn = lambda xx, a, bb, cc, dd, ww, uu, vv: sparse_ffn(
            xx, g1, U, Df, ww, a, bb, cc, dd, uu, vv, topk_k=topk_k)
        return checkpoint(fn, x2d, sg, sr, b, sc, Wr, lora_u, lora_v, use_reentrant=True)

    def layer39_call(h38, sg, sr, b, sc, mask, pe_, pos, Wr=None, lora_u=None, lora_v=None,
                     topk_k=None):
        Wr_use = Wr39 if Wr is None else Wr
        if lora_u is None:
            def fn(h, a, bb, cc, dd, ww):
                xin = l39.input_layernorm(h.unsqueeze(0))
                attn, _ = l39.self_attn(hidden_states=xin, position_embeddings=pe_,
                                        attention_mask=mask, cache=None, position_ids=pos)
                hmid = h.unsqueeze(0) + attn
                x2 = l39.post_attention_layernorm(hmid)
                x2d = x2.reshape(-1, HIDDEN)
                sh = l39.mlp.shared_expert(x2d) * torch.sigmoid(l39.mlp.shared_expert_gate(x2d))
                f39 = sparse_ffn(x2d, g1_39, U39, Df39, ww, a, bb, cc, dd,
                                 topk_k=topk_k).to(torch.bfloat16)
                return (hmid.squeeze(0) + sh + f39)
            return checkpoint(fn, h38, sg, sr, b, sc, Wr_use, use_reentrant=True)
        def fn(h, a, bb, cc, dd, ww, uu, vv):
            xin = l39.input_layernorm(h.unsqueeze(0))
            attn, _ = l39.self_attn(hidden_states=xin, position_embeddings=pe_,
                                    attention_mask=mask, cache=None, position_ids=pos)
            hmid = h.unsqueeze(0) + attn
            x2 = l39.post_attention_layernorm(hmid)
            x2d = x2.reshape(-1, HIDDEN)
            sh = l39.mlp.shared_expert(x2d) * torch.sigmoid(l39.mlp.shared_expert_gate(x2d))
            f39 = sparse_ffn(x2d, g1_39, U39, Df39, ww, a, bb, cc, dd, uu, vv,
                             topk_k=topk_k).to(torch.bfloat16)
            return (hmid.squeeze(0) + sh + f39)
        return checkpoint(fn, h38, sg, sr, b, sc, Wr_use, lora_u, lora_v, use_reentrant=True)

    init_st = make_state()
    best_val = eval_state(init_st)
    train_before = eval_state(init_st, train=True) if args.train_eval_n > 0 else None
    print(f"before val9={best_val} train={train_before} t={time.time()-t0:.1f}s", flush=True)

    results = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
               "init_scale38": sc38_init, "before": best_val, "train_before": train_before, "schemes": {}}

    def train_scheme(name, steps1, steps2, freeze39_first):
        st = make_state()
        if freeze39_first:
            for k in ("sg39", "sr39", "b39", "sc39"):
                st[k].requires_grad_(False)
        if args.freeze_s:
            for k in ("sg38", "sr38", "b38", "sc38", "sg39", "sr39", "b39", "sc39"):
                st[k].requires_grad_(False)
        lr_router = args.lr if args.lr_router is None else args.lr_router
        lr_lora = args.lr if args.lr_lora is None else args.lr_lora

        def make_opt():
            groups = []
            lr39 = args.lr if args.lr39 is None else args.lr39
            for keys, lr_g in [(("sg38", "sr38", "b38"), args.lr),
                               (("sg39", "sr39", "b39"), lr39),
                               (("sc38", "sc39"), args.lr_scale),
                               (("wr38", "wr39"), lr_router),
                               (("u38", "v38", "u39", "v39"), lr_lora)]:
                ps = [st[k] for k in keys if k in st and st[k].requires_grad]
                if ps:
                    groups.append({"params": ps, "lr": lr_g})
            return torch.optim.AdamW(groups, weight_decay=0.0)
        opt = make_opt()
        hist = []
        best = eval_state(st)
        best_train = eval_state(st, train=True) if args.train_eval_n > 0 else None
        best_state = {k: v.detach().clone() for k, v in st.items()}
        best_phase = ("init", best)
        train_samples = [s for s in range(args.nsamples) if s != VAL_S]

        def run_phase(nsteps, tag):
            nonlocal best, best_state, best_phase
            npos_tr = LTR - 1
            for step in range(1, nsteps + 1):
                s = train_samples[int(rng.integers(0, len(train_samples)))]
                if args.loss_tokens >= npos_tr:
                    sel_np = np.arange(npos_tr)
                else:
                    sel_np = np.sort(rng.choice(npos_tr, size=args.loss_tokens, replace=False))
                sel = torch.from_numpy(sel_np).cuda()
                x_s = x_m[s][:LTR].to("cuda")
                hm_s = hmid_m[s][:LTR].to("cuda")
                sh_s = sh_m[s][:LTR].to("cuda")
                wr38_use = st["wr38"] if "wr38" in st else Wr38
                wr39_use = st["wr39"] if "wr39" in st else Wr39
                l38_u = st["u38"] if "u38" in st else None
                l38_v = st["v38"] if "v38" in st else None
                l39_u = st["u39"] if "u39" in st else None
                l39_v = st["v39"] if "v39" in st else None
                f38 = ffn_call(x_s, g1_38, U38, Df38, wr38_use,
                               st["sg38"], st["sr38"], st["b38"], st["sc38"],
                               l38_u, l38_v, topk_k=K38).to(torch.bfloat16)
                h38 = hm_s + sh_s + f38
                h39 = layer39_call(h38, st["sg39"], st["sr39"], st["b39"], st["sc39"],
                                   m_full_s, pe_s, pos_s, wr39_use, l39_u, l39_v, topk_k=K39)
                z_s = z_cpu[s][:npos_tr].to("cuda", torch.bfloat16)
                tgt_all = torch.from_numpy(tok_main[s, 1:LTR].astype(np.int64)).cuda()

                def loss_fn(hc, zc, tc):
                    hb = hc.to(torch.bfloat16)
                    hf = hb.float()
                    hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
                    lg = F.linear(hn, lm_head).float()
                    out = F.cross_entropy(lg, tc)
                    if args.kd > 0:
                        with torch.no_grad():
                            zt = zc.to(torch.float32)
                            ztn = (zt * torch.rsqrt(zt.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
                            teacher = F.linear(ztn, lm_head).float()
                        kd_loss = F.kl_div(F.log_softmax(lg, dim=-1), F.softmax(teacher, dim=-1),
                                           reduction="batchmean")
                        out = (1.0 - args.kd) * out + args.kd * kd_loss
                    return out

                losses = []
                for cs in range(0, len(sel_np), args.loss_chunk):
                    ce_idx = sel[cs:cs + args.loss_chunk]
                    hc = h39[ce_idx]
                    zc = z_s[ce_idx]
                    tc = tgt_all[ce_idx]
                    if args.loss_ckpt:
                        lc = checkpoint(loss_fn, hc, zc, tc, use_reentrant=True)
                    else:
                        lc = loss_fn(hc, zc, tc)
                    losses.append(lc)
                loss = torch.stack(losses).mean()
                if args.hidden_mse > 0:
                    with torch.no_grad():
                        zf = z_cpu[s][:npos_tr].to("cuda", torch.float32).to(torch.bfloat16).float()
                    hf_full = h39[:npos_tr].float()
                    hmse = ((hf_full - zf).pow(2).sum(-1) / zf.pow(2).sum(-1).clamp_min(1e-8)).mean()
                    loss = loss + args.hidden_mse * hmse
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if args.wd_router > 0 and "wr38" in st:
                    with torch.no_grad():
                        for k, ref in (("wr38", Wr38), ("wr39", Wr39)):
                            st[k].data.add_(ref - st[k].data, alpha=lr_router * args.wd_router)
                if args.wd_lora > 0 and "u38" in st:
                    with torch.no_grad():
                        for k in ("u38", "v38", "u39", "v39"):
                            st[k].data.mul_(1.0 - lr_lora * args.wd_lora)
                loss_val = float(loss.item())
                del f38, h38, h39, losses, loss
                if step % args.eval_every == 0 or step == nsteps:
                    ev = eval_state(st)
                    ev_tr = eval_state(st, train=True) if args.train_eval_n > 0 else None
                    hist.append({"phase": tag, "step": step, "loss": loss_val,
                                 "val9": ev, "train": ev_tr, "time": round(time.time() - t0, 1)})
                    print(f"[{name}/{tag}] step {step}/{nsteps} loss={loss_val:.4f} "
                          f"train={ev_tr} val9={ev} t={time.time()-t0:.1f}s", flush=True)
                    better = ((ev["top1"], ev["soft_mean"]) > (best["top1"], best["soft_mean"])
                              if args.select_top1 else ev["soft_mean"] > best["soft_mean"])
                    if better:
                        best = ev
                        best_state = {k: v.detach().clone() for k, v in st.items()}
                        best_phase = (tag, ev)

        run_phase(steps1, "phase1")
        if steps2 > 0:
            if freeze39_first:
                for k in ("sg39", "sr39", "b39", "sc39"):
                    st[k].requires_grad_(True)
                opt = make_opt()
            run_phase(steps2, "phase2")
        od = args.out_root / name
        od.mkdir(parents=True, exist_ok=True)
        for k, v in best_state.items():
            np.save(od / f"{k}.npy", v.cpu().numpy())
        return {"best": best, "best_phase": best_phase, "history": hist}

    if args.scheme in ("A", "both"):
        results["schemes"]["A"] = train_scheme("schemeA", args.steps_a, 0, False)
    if args.scheme in ("B", "both"):
        results["schemes"]["B"] = train_scheme("schemeB", args.steps_b1, args.steps_b2, True)
    args.res_file.parent.mkdir(parents=True, exist_ok=True)
    args.res_file.write_text(json.dumps(results, indent=2))
    print("saved", args.res_file, flush=True)


if __name__ == "__main__":
    main()
