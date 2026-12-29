"""Prepare per-layer analytic gate init (a0/bias) and softmax-topk scale init."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
TOKENS = DATA / "text/tokens455.npy"
OUT = DATA / "fitlog/exam40"
HIDDEN, INTER, NE, TOPK = 2048, 512, 256, 8
NK = NE * INTER
T, VAL_S, THR = 4096, 7, 0.7
CHUNK = 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nsamples", type=int, default=16)
    ap.add_argument("--layers", type=int, nargs="*", default=None)
    ap.add_argument("--top-pct", type=float, default=0.03)
    ap.add_argument("--tokens", type=Path, default=TOKENS)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    torch.set_grad_enabled(False)
    lm = model.model.language_model
    tokens = np.load(args.tokens)
    sample_ids = [s for s in range(args.nsamples) if s != VAL_S]
    ids_all = [torch.from_numpy(tokens[s].astype(np.int64)).unsqueeze(0).to("cuda") for s in sample_ids]
    ns = len(sample_ids)
    dummy = torch.zeros(1, T, HIDDEN, dtype=torch.bfloat16, device="cuda")
    full_pos = torch.arange(T, device="cuda").view(1, 1, -1).expand(4, 1, -1)
    text_pos = full_pos[0]
    pe = tuple(t.to("cuda") for t in lm.rotary_emb(dummy, full_pos[1:]))
    mk = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
          "cache": None, "position_ids": text_pos}
    m_full = create_causal_mask(**mk)
    m_lin = create_recurrent_attention_mask(**mk)
    if m_full is not None:
        m_full = m_full.to("cuda")
    if m_lin is not None:
        m_lin = m_lin.to("cuda")
    lm.embed_tokens.to("cuda")
    hidden = [lm.embed_tokens(x) for x in ids_all]
    targets = set(args.layers) if args.layers is not None else set(range(40))
    K = max(1, int(round(NK * args.top_pct)))

    for l in range(40):
        layer = lm.layers[l]
        layer.to("cuda")
        mask = m_full if layer.block_type == "full_attention" else m_lin
        do = l in targets
        if do:
            cap = {}
            def hook(mod, inp, out):
                cap["x"] = out.detach().squeeze(0)
            h = layer.post_attention_layernorm.register_forward_hook(hook)
            xs = []
        for s in range(ns):
            hidden[s] = layer(hidden[s], position_embeddings=pe, attention_mask=mask,
                              position_ids=text_pos, cache=None, use_cache=False)
            if do:
                xs.append(cap["x"])
        if do:
            h.remove()
            tl = time.time()
            mlp = layer.mlp
            gu = mlp.experts.gate_up_proj.detach()
            Gf = gu[:, :INTER].reshape(NK, HIDDEN).float().contiguous()
            U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
            dw = mlp.experts.down_proj.detach()
            Dbf = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
            Df = Dbf.float()
            Wr = mlp.gate.weight.detach()
            # pass 1: a0 stats
            s1 = torch.zeros(NK, device="cuda", dtype=torch.float64)
            s2 = torch.zeros(NK, device="cuda", dtype=torch.float64)
            cnt = torch.zeros(NK, device="cuda", dtype=torch.int64)
            for xs_ in xs:
                for st in range(0, T, CHUNK):
                    xb = xs_[st:st + CHUNK].float()
                    a = xb @ Gf.T
                    m = a > THR
                    am = torch.where(m, a, torch.zeros_like(a))
                    s1 += am.double().sum(0)
                    s2 += (am * am).double().sum(0)
                    cnt += m.sum(0)
            a0 = torch.where(cnt > 0, s2 / s1.clamp_min(1e-9),
                             torch.full_like(s1, THR)).float()
            inv_a0 = 1.0 / a0
            bias = torch.log(a0) - 1.0
            # pass 2: scale init for softmax-topk
            num = torch.zeros((), device="cuda", dtype=torch.float64)
            den = torch.zeros((), device="cuda", dtype=torch.float64)
            for xs_ in xs:
                for st in range(0, T, CHUNK):
                    xb = xs_[st:st + CHUNK]
                    xf = xb.float()
                    a = xf @ Gf.T
                    ux = F.linear(xb, U)
                    r_bf = torch.softmax(F.linear(xb, Wr).float(), dim=-1)
                    tw, ti = torch.topk(r_bf, TOPK, dim=-1)
                    tw = tw / tw.sum(-1, keepdim=True)
                    wn = torch.zeros(xb.shape[0], NE, dtype=torch.bfloat16, device="cuda")
                    wn.scatter_(1, ti, tw.to(torch.bfloat16))
                    act = F.silu(a.to(torch.bfloat16)) * ux
                    normal = ((act.view(-1, NE, INTER) * wn[:, :, None]).reshape(-1, NK) @ Dbf).float()
                    r = F.linear(xb, Wr).float()
                    r_b = r.repeat_interleave(INTER, dim=1)
                    logits = a * inv_a0.unsqueeze(0) + 2.0 * r_b + bias.unsqueeze(0)
                    vals, top = torch.topk(logits, K, dim=-1, sorted=False)
                    w = torch.softmax(vals, dim=-1)
                    up_x = ux.float()
                    coef = torch.zeros_like(logits).scatter(1, top, w * up_x.gather(1, top))
                    raw = coef @ Df
                    num += (normal.double() * raw.double()).sum()
                    den += raw.double().pow(2).sum()
            scale = float(num / den)
            od = OUT / f"layer_{l:02d}"
            od.mkdir(parents=True, exist_ok=True)
            np.save(od / "a0.npy", a0.cpu().numpy())
            np.save(od / "bias.npy", bias.cpu().numpy())
            np.save(od / "scale.npy", np.array([scale], dtype=np.float32))
            (od / "meta.json").write_text(json.dumps(
                {"layer": l, "top_pct": args.top_pct, "nsamples": ns, "scale": scale}, indent=2))
            print(f"layer {l:02d} prep done scale={scale:.4f} t={time.time()-tl:.1f}s "
                  f"total={time.time()-t0:.1f}s", flush=True)
            del xs, cap, Gf, U, Dbf, Df, Wr, s1, s2, cnt, a0, inv_a0, bias, num, den
        layer.to("cpu")
        del layer
        torch.cuda.empty_cache()
        if l % 5 == 0:
            print(f"layer {l:02d} forward total={time.time()-t0:.1f}s", flush=True)
    print(f"ALL DONE {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
