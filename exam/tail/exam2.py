"""tail exam2: during inference add 0.3*randn to expert gate pre-activations where gate<0.5,
evaluate on wikitext/lambada/piqa. Layer-by-layer CPU offload for 24GB GPUs."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration

ROOT = Path("/root/all_retrieval")
sys.path.insert(0, str(ROOT / "exam/fitlog"))
from eval_benchmark import (MODEL, HIDDEN, NE, TOPK, load_tokenizer,
                            build_wikitext, build_lambada, build_piqa)


def make_batches(data, B):
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    batches = []
    for st in range(0, len(order), B):
        idx = order[st:st + B]
        L = max(len(data[i][0]) for i in idx)
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        lab = torch.full((len(idx), L), -100, dtype=torch.long)
        for j, i in enumerate(idx):
            s, t = data[i]
            ids[j, :len(s)] = torch.tensor(s)
            lab[j, :len(t)] = torch.tensor(t)
        batches.append({"ids": ids, "lab": lab, "idx": idx})
    return batches


def moe_flat(mlp, xf, noise, thr, cond, gen):
    N = xf.shape[0]
    sx = mlp.shared_expert
    sh = F.linear(F.silu(F.linear(xf, sx.gate_proj.weight)) * F.linear(xf, sx.up_proj.weight),
                  sx.down_proj.weight)
    sh = sh * torch.sigmoid(mlp.shared_expert_gate(xf))
    _, rw, se = mlp.gate(xf)
    gu = mlp.experts.gate_up_proj
    dp = mlp.experts.down_proj
    out = torch.zeros_like(xf)
    flat = se.reshape(-1)
    counts = torch.bincount(flat, minlength=NE)
    tok_all = torch.arange(N, device=xf.device).unsqueeze(1).expand(N, TOPK).reshape(-1)
    pos_all = torch.arange(TOPK, device=xf.device).unsqueeze(0).expand(N, TOPK).reshape(-1)
    order = torch.argsort(flat)
    tok_sorted = tok_all[order]; pos_sorted = pos_all[order]
    starts = torch.cumsum(counts, 0) - counts
    for e in range(NE):
        c = int(counts[e])
        if c == 0:
            continue
        s = int(starts[e])
        tok = tok_sorted[s:s + c]; pos = pos_sorted[s:s + c]
        xs = xf[tok]
        gate, up = F.linear(xs, gu[e]).chunk(2, dim=-1)
        if noise > 0:
            g = gate.float()
            eps = torch.randn(g.shape, device=g.device, dtype=torch.float32, generator=gen)
            m = g < thr if cond == "lt" else g > thr
            g = torch.where(m, g + noise * eps, g)
            hid = (F.silu(g) * up.float()).to(up.dtype)
        else:
            hid = F.silu(gate) * up
        y = F.linear(hid, dp[e]) * rw[tok, pos, None]
        out.index_add_(0, tok, y.to(out.dtype))
    return out + sh


def run_eval(args):
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = load_tokenizer()
    t0 = time.time()
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    lm = model.model.language_model
    lm_head = model.lm_head.weight.detach()
    gamma = lm.norm.weight.detach().float() + 1.0
    lm.embed_tokens.to("cuda")
    print(f"loaded t={time.time()-t0:.1f}s", flush=True)

    limit = args.limit or None
    tasks = {}
    for t in args.tasks.split(","):
        tasks[t] = {}
        if t == "wikitext":
            data = build_wikitext(tok, limit); B = args.batch_wt
        elif t == "lambada":
            data = build_lambada(tok, limit); B = args.batch
        elif t == "piqa":
            data, gold = build_piqa(tok, limit); B = args.batch
            tasks[t]["gold"] = gold
        batches = make_batches(data, B)
        with torch.no_grad():
            for b in batches:
                b["h0"] = lm.embed_tokens(b["ids"].to("cuda")).to(torch.bfloat16).cpu()
        tasks[t].update({"batches": batches})
        print(f"prepared {t}: {len(data)} examples {len(batches)} batches", flush=True)
    lm.embed_tokens.to("cpu")
    gamma_c = gamma.cuda()
    torch.cuda.empty_cache()

    pe_cache = {}
    def get_pe(L):
        if L not in pe_cache:
            dummy = torch.zeros(1, L, HIDDEN, dtype=torch.bfloat16, device="cuda")
            full_pos = torch.arange(L, device="cuda").view(1, 1, -1).expand(4, 1, -1)
            pe = tuple(x.to("cuda") for x in lm.rotary_emb(dummy, full_pos[1:]))
            pe_cache[L] = (pe, torch.arange(L, device="cuda").view(1, L))
        return pe_cache[L]

    CH = args.mlp_chunk
    results = {}
    for spec in args.modes.split(","):
        if spec == "base":
            noise, seed = 0.0, 0
        else:
            seed = int(spec)
            noise = args.noise
        gen = torch.Generator(device="cuda").manual_seed(seed)
        for tname, tinfo in tasks.items():
            for b in tinfo["batches"]:
                b["h"] = b["h0"].clone()
        t1 = time.time()
        for l in range(40):
            layer = lm.layers[l]; layer.to("cuda")
            for tname, tinfo in tasks.items():
                batches = tinfo["batches"]
                T = sum(b["h"].shape[0] * b["h"].shape[1] for b in batches)
                hmid_buf = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device="cuda")
                x2_buf = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device="cuda")
                off = 0; spans = []
                with torch.no_grad():
                    for b in batches:
                        h = b["h"].to("cuda")
                        B, L, _ = h.shape
                        pe, pos = get_pe(L)
                        pos = pos.expand(B, -1)
                        xin = layer.input_layernorm(h)
                        if layer.block_type == "full_attention":
                            a, _ = layer.self_attn(hidden_states=xin, position_embeddings=pe,
                                                   attention_mask=None, cache=None, position_ids=pos)
                        else:
                            a = layer.linear_attn(hidden_states=xin, cache=None, attention_mask=None)
                        hmid = h + a
                        x2 = layer.post_attention_layernorm(hmid)
                        n = B * L
                        hmid_buf[off:off + n].copy_(hmid.reshape(n, HIDDEN))
                        x2_buf[off:off + n].copy_(x2.reshape(n, HIDDEN))
                        spans.append((off, n, B, L)); off += n
                    for st in range(0, T, CH):
                        en = min(st + CH, T)
                        y = moe_flat(layer.mlp, x2_buf[st:en], noise, args.thr, args.cond, gen)
                        hmid_buf[st:en].add_(y.to(hmid_buf.dtype))
                    for b, (o, n, B, L) in zip(batches, spans):
                        b["h"] = hmid_buf[o:o + n].view(B, L, HIDDEN).to(torch.bfloat16).cpu()
                    del hmid_buf, x2_buf
            layer.to("cpu"); del layer
            torch.cuda.empty_cache()
        print(f"[{spec}] forward done t={time.time()-t1:.1f}s", flush=True)

        lm_head = lm_head.to("cuda")
        res = {}
        with torch.no_grad():
            for tname, tinfo in tasks.items():
                rows = []
                for b in tinfo["batches"]:
                    h = b["h"].to("cuda")
                    lab = b["lab"]
                    sel = lab != -100
                    hs = h[sel]
                    tg = lab[sel].to("cuda")
                    hf = hs.float()
                    hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma_c).to(torch.bfloat16)
                    lps = []; ams = []
                    for st in range(0, hn.shape[0], 512):
                        lg = F.linear(hn[st:st + 512], lm_head).float()
                        lsm = F.log_softmax(lg, -1)
                        t = tg[st:st + 512]
                        lps.append(lsm.gather(1, t[:, None]).squeeze(1))
                        ams.append(lg.argmax(-1) == t)
                    lp = torch.cat(lps); am = torch.cat(ams)
                    o = 0
                    for j, c in enumerate(sel.sum(1).tolist()):
                        rows.append((b["idx"][j], (lp[o:o + c].cpu(), am[o:o + c].cpu()))); o += c
                rows.sort(key=lambda x: x[0])
                rows = [r for _, r in rows]
                if tname == "wikitext":
                    lps = torch.cat([r[0] for r in rows])
                    ce = float(-lps.mean())
                    res[tname] = {"ce": ce, "ppl": float(np.exp(ce)), "n_tok": int(lps.numel())}
                elif tname == "lambada":
                    res[tname] = {
                        "word_tok_acc": float(np.mean([r[1].float().mean().item() for r in rows])),
                        "last_tok_acc": float(np.mean([r[1][-1].item() for r in rows])),
                        "nll": float(-torch.cat([r[0] for r in rows]).mean().item()),
                        "n": len(rows)}
                elif tname == "piqa":
                    scores = [float(r[0].sum()) for r in rows]
                    gold = tinfo["gold"]
                    res[tname] = {"acc": float(np.mean([(scores[2 * i + 1] > scores[2 * i]) == bool(gold[i])
                                                        for i in range(len(gold))])), "n": len(gold)}
                print(f"[{spec}] === {tname}: {res[tname]} ===", flush=True)
        results[spec] = res
        lm_head = lm_head.cpu()
        torch.cuda.empty_cache()

    out = {"noise": args.noise, "thr": args.thr, "cond": args.cond, "limit": args.limit, "results": results}
    print(json.dumps(out, indent=2), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", type=float, default=0.3)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--cond", choices=["lt", "gt"], default="lt")
    ap.add_argument("--modes", type=str, default="base,0")
    ap.add_argument("--tasks", default="wikitext,lambada,piqa")
    ap.add_argument("--batch-wt", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--mlp-chunk", type=int, default=65536)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "exam/tail/results_exam2.json"))
    run_eval(ap.parse_args())
