"""Evaluate original Qwen3.5 MoE teacher with per-expert top-pct gate neurons kept.
Layer-by-layer CPU offload for 24GB GPUs."""
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration
import sys
sys.path.insert(0, str(Path(__file__).parent))
from eval_benchmark import MODEL, HIDDEN, NE, TOPK, INTER, load_tokenizer, build_wikitext, build_lambada, build_piqa

ROOT = Path("/root/all_retrieval")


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


def sparse_moe_flat(mlp, xf, k_n, act_fn):
    N, H = xf.shape
    sx = mlp.shared_expert
    sh = F.linear(act_fn(F.linear(xf, sx.gate_proj.weight)) * F.linear(xf, sx.up_proj.weight), sx.down_proj.weight)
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
        hid = act_fn(gate) * up
        if k_n < INTER:
            thr = gate.topk(k_n, dim=-1).values[:, -1:]
            hid.masked_fill_(gate < thr, 0)
        y = F.linear(hid, dp[e]) * rw[tok, pos, None]
        out.index_add_(0, tok, y.to(out.dtype))
    return out + sh


def eval_all(ap_args):
    torch.set_grad_enabled(False)
    t0 = time.time()
    tok = load_tokenizer()
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    lm = model.model.language_model
    lm_head = model.lm_head.weight.detach()
    gamma = lm.norm.weight.detach().float() + 1.0
    embed = lm.embed_tokens
    embed.to("cuda")
    K_N = max(1, int(round(INTER * ap_args.neuron_top_pct)))
    if ap_args.act == "relu":
        act_fn = F.relu
    elif ap_args.act == "relu_silu":
        act_fn = lambda x: F.relu(F.silu(x))
    else:
        act_fn = F.silu
    print(f"loaded t={time.time()-t0:.1f}s K_N={K_N}/{INTER} act={ap_args.act}", flush=True)

    tasks = {}
    limit = ap_args.limit or None
    for t in ap_args.tasks.split(","):
        tasks[t] = {}
        if t == "wikitext":
            data = build_wikitext(tok, limit); B = ap_args.batch_wt
        elif t == "lambada":
            data = build_lambada(tok, limit); B = ap_args.batch
        elif t == "piqa":
            data, gold = build_piqa(tok, limit); B = ap_args.batch
            tasks[t] = {"gold": gold}
        batches = make_batches(data, B)
        for b in batches:
            b["h"] = embed(b["ids"].to("cuda")).to(torch.bfloat16).cpu()
        tasks[t].update({"batches": batches, "data": data})
        print(f"prepared {t}: {len(data)} examples {len(batches)} batches", flush=True)
    embed.to("cpu"); del embed
    torch.cuda.empty_cache()

    pe_cache = {}
    def get_pe(L):
        if L not in pe_cache:
            dummy = torch.zeros(1, L, HIDDEN, dtype=torch.bfloat16, device="cuda")
            full_pos = torch.arange(L, device="cuda").view(1, 1, -1).expand(4, 1, -1)
            pe = tuple(x.to("cuda") for x in lm.rotary_emb(dummy, full_pos[1:]))
            pe_cache[L] = (pe, torch.arange(L, device="cuda").view(1, L))
        return pe_cache[L]

    CH = ap_args.mlp_chunk
    for l in range(40):
        layer = lm.layers[l]; layer.to("cuda")
        for tname, tinfo in tasks.items():
            batches = tinfo["batches"]
            T = sum(b["h"].shape[0] * b["h"].shape[1] for b in batches)
            hmid_buf = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device="cuda")
            x2_buf = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device="cuda")
            off = 0; spans = []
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
                y = sparse_moe_flat(layer.mlp, x2_buf[st:en], K_N, act_fn)
                hmid_buf[st:en].add_(y.to(hmid_buf.dtype))
            for b, (o, n, B, L) in zip(batches, spans):
                b["h"] = hmid_buf[o:o + n].view(B, L, HIDDEN).to(torch.bfloat16).cpu()
            del hmid_buf, x2_buf
        layer.to("cpu"); del layer
        torch.cuda.empty_cache()
        print(f"layer {l:02d} done t={time.time()-t0:.1f}s", flush=True)

    lm_head = lm_head.to("cuda")
    out = {"neuron_top_pct": ap_args.neuron_top_pct, "k_n": K_N, "act": ap_args.act, "limit": ap_args.limit}
    for tname, tinfo in tasks.items():
        res = []
        for b in tinfo["batches"]:
            b_res = []
            h = b["h"].to("cuda")
            lab = b["lab"]
            sel = lab != -100
            hs = h[sel]
            tg = lab[sel].to("cuda")
            hf = hs.float()
            hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma.to("cuda")).to(torch.bfloat16)
            lps = []; ams = []
            for st in range(0, hn.shape[0], 512):
                lg = F.linear(hn[st:st + 512], lm_head).float()
                lsm = F.log_softmax(lg, -1)
                t = tg[st:st + 512]
                lps.append(lsm.gather(1, t[:, None]).squeeze(1))
                ams.append(lg.argmax(-1) == t)
            lp = torch.cat(lps); am = torch.cat(ams)
            cnt = sel.sum(1).tolist()
            o = 0
            for j, c in enumerate(cnt):
                b_res.append((lp[o:o + c].cpu(), am[o:o + c].cpu())); o += c
            for idx0, r in zip(b["idx"], b_res):
                res.append((idx0, r))
        res.sort(key=lambda x: x[0])
        res = [r for _, r in res]
        if tname == "wikitext":
            lps = torch.cat([r[0] for r in res])
            ce = float(-lps.mean())
            out[tname] = {"ce": ce, "ppl": float(np.exp(ce)), "n_tok": int(lps.numel())}
        elif tname == "lambada":
            wacc = np.mean([r[1].float().mean().item() for r in res])
            lacc = np.mean([r[1][-1].item() for r in res])
            nll = -torch.cat([r[0] for r in res]).mean().item()
            out[tname] = {"word_tok_acc": float(wacc), "last_tok_acc": float(lacc), "nll": float(nll), "n": len(res)}
        elif tname == "piqa":
            scores = [float(r[0].sum()) for r in res]
            gold = tinfo["gold"]
            acc = float(np.mean([(scores[2 * i + 1] > scores[2 * i]) == bool(gold[i]) for i in range(len(gold))]))
            out[tname] = {"acc": acc, "n": len(gold)}
        print(f"=== {tname}: {out[tname]} ===", flush=True)
    tag = f"{ap_args.act}" if ap_args.neuron_top_pct >= 1 else f"top{ap_args.neuron_top_pct}"
    outp = ap_args.out or (ROOT / "exam/fitlog" / f"results_neuron_{tag}.json")
    outp.write_text(json.dumps(out, indent=2))
    print("saved", outp, json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neuron-top-pct", type=float, default=0.2)
    ap.add_argument("--tasks", default="wikitext,lambada,piqa")
    ap.add_argument("--batch-wt", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--mlp-chunk", type=int, default=65536)
    ap.add_argument("--act", default="silu", choices=["silu", "relu", "relu_silu"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    eval_all(args)


if __name__ == "__main__":
    main()
