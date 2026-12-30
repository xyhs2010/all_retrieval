"""Benchmark teacher (normal MoE) and sparse-FFN student on WikiText-103 / LAMBADA / PIQA."""
import argparse, json, time
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, torch, torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5MoeForConditionalGeneration

ROOT = Path("/root/all_retrieval"); DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"; BENCH = DATA / "bench"; PREP = DATA / "fitlog/exam40"
HIDDEN, INTER, NE, TOPK, NK, THR, CHUNK = 2048, 512, 256, 8, 256 * 512, 0.7, 512


def load_tokenizer():
    return AutoTokenizer.from_pretrained(str(MODEL))


def make_masks(lm, L, dev="cuda"):
    dummy = torch.zeros(1, L, HIDDEN, dtype=torch.bfloat16, device=dev)
    full_pos = torch.arange(L, device=dev).view(1, 1, -1).expand(4, 1, -1)
    pe = tuple(t.to(dev) for t in lm.rotary_emb(dummy, full_pos[1:]))
    return pe, torch.arange(L, device=dev).view(1, L)


def load_teacher():
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval(); lm = model.model.language_model
    lm.embed_tokens.to("cuda"); lm.norm.to("cuda"); lm.rotary_emb.to("cuda")
    for layer in lm.layers:
        layer.to("cuda")
    lm_head = model.lm_head.weight.detach().to("cuda", torch.bfloat16)
    gamma = lm.norm.weight.detach().float() + 1.0
    masks = {}
    def fwd(h):
        L = h.shape[1]
        if L not in masks: masks[L] = make_masks(lm, L)
        pe, pos = masks[L]
        pos = pos.expand(h.shape[0], -1)
        for layer in lm.layers:
            h = layer(h, position_embeddings=pe, attention_mask=None,
                      position_ids=pos, cache=None, use_cache=False)
        return h
    return lm.embed_tokens, fwd, lm_head, gamma


def load_student(init_dir, top_pct, chunk=512):
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval(); lm = model.model.language_model
    lm.embed_tokens.to("cuda"); lm.norm.to("cuda"); lm.rotary_emb.to("cuda")
    lm_head = model.lm_head.weight.detach().to("cuda", torch.bfloat16)
    gamma = lm.norm.weight.detach().float() + 1.0
    K = max(1, int(round(NK * top_pct)))
    infos = []
    for l in range(40):
        layer = lm.layers[l]; layer.to("cuda")
        mlp = layer.mlp
        gu = mlp.experts.gate_up_proj.detach()
        G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
        U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
        D = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
        mlp.experts = None; del gu
        pd = PREP / f"layer_{l:02d}"
        a0 = torch.from_numpy(np.load(pd / "a0.npy")).to("cuda", torch.float32)
        sd = torch.load(init_dir / f"layer_{l:02d}.pt", map_location="cuda")
        P = {k: sd[k].to("cuda").float() for k in ("sg", "sr", "bias", "scale", "wr", "lu", "lv")}
        infos.append({"layer": layer, "G": G, "U": U, "D": D, "inv_a0": 1.0 / a0, "P": P})
        torch.cuda.empty_cache()
    def sparse_chunk(xbc, info):
        P = info["P"]; G, U, Df = info["G"], info["U"], info["D"]
        xf = xbc.float()
        logits = F.linear(xbc, G).float()
        logits.mul_((P["sg"] * info["inv_a0"]).unsqueeze(0))
        r = xf @ P["wr"].T
        logits.view(-1, NE, INTER).addcmul_(r.unsqueeze(2), P["sr"].view(NE, INTER).unsqueeze(0))
        logits.add_(P["bias"]); logits.addmm_(xf @ P["lv"].T, P["lu"].T)
        vals, top = torch.topk(logits, K, dim=-1, sorted=False)
        w = torch.softmax(vals, dim=-1)
        up_x = F.linear(xbc, U)
        sel = (w * up_x.gather(1, top).float()).to(torch.bfloat16)
        coef = torch.zeros_like(logits, dtype=torch.bfloat16).scatter_(1, top, sel)
        return (coef @ Df).float() * P["scale"]
    masks = {}
    def fwd(h):
        L = h.shape[1]
        if L not in masks: masks[L] = make_masks(lm, L)
        pe, pos = masks[L]
        pos = pos.expand(h.shape[0], -1)
        for info in infos:
            layer = info["layer"]; P = info["P"]
            xin = layer.input_layernorm(h)
            if layer.block_type == "full_attention":
                a, _ = layer.self_attn(hidden_states=xin, position_embeddings=pe,
                                       attention_mask=None, cache=None, position_ids=pos)
            else:
                a = layer.linear_attn(hidden_states=xin, cache=None, attention_mask=None)
            hmid = h + a
            x2 = layer.post_attention_layernorm(hmid).reshape(-1, HIDDEN)
            sh = layer.mlp.shared_expert(x2) * torch.sigmoid(layer.mlp.shared_expert_gate(x2))
            ch = [sparse_chunk(x2[st:st + chunk], info) for st in range(0, x2.shape[0], chunk)]
            ffn = torch.cat(ch, 0).to(torch.bfloat16)
            h = hmid + (sh + ffn).reshape(h.shape)
        return h
    return lm.embed_tokens, fwd, lm_head, gamma


def pad_batch(seqs, labels):
    """Right-pad ids/labels (padding never affects earlier causal positions)."""
    L = max(len(s) for s in seqs)
    B = len(seqs)
    ids = torch.zeros(B, L, dtype=torch.long, device="cuda")
    lab = torch.full((B, L), -100, dtype=torch.long, device="cuda")
    for i, (s, t) in enumerate(zip(seqs, labels)):
        ids[i, :len(s)] = torch.tensor(s, device="cuda")
        lab[i, :len(t)] = torch.tensor(t, device="cuda")
    return ids, lab


@torch.no_grad()
def score_batch(embed, fwd, lm_head, gamma, ids, labels):
    h = fwd(embed(ids))
    sel = labels != -100
    hs = h[sel].to(torch.bfloat16); tg = labels[sel]
    hf = hs.float()
    hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
    lp_list = []; am_list = []
    for st in range(0, hn.shape[0], 512):
        lg = F.linear(hn[st:st + 512], lm_head).float()
        lsm = F.log_softmax(lg, -1)
        t = tg[st:st + 512]
        lp_list.append(lsm.gather(1, t[:, None]).squeeze(1))
        am_list.append(lg.argmax(-1) == t)
    lp = torch.cat(lp_list); am = torch.cat(am_list)
    cnt = sel.sum(1).tolist()
    out = []; o = 0
    for c in cnt:
        out.append((lp[o:o + c].cpu(), am[o:o + c].cpu())); o += c
    return out


def run_task(name, data, embed, fwd, lm_head, gamma, batch):
    """data: list of (ids, labels) examples."""
    t0 = time.time(); res = []
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    for st in range(0, len(order), batch):
        idx = order[st:st + batch]
        ids, lab = pad_batch([data[i][0] for i in idx], [data[i][1] for i in idx])
        out = score_batch(embed, fwd, lm_head, gamma, ids, lab)
        res += [(idx[j], out[j]) for j in range(len(idx))]
        if (st // batch) % 20 == 0:
            print(f"{name}: {st + len(idx)}/{len(data)} t={time.time()-t0:.1f}s", flush=True)
    res.sort(key=lambda x: x[0])
    return res, time.time() - t0


def build_wikitext(tok, limit=None):
    text = "".join(pq.read_table(BENCH / "wikitext103_test.parquet").column("text").to_pylist())
    ids = tok(text, add_special_tokens=False)["input_ids"]
    W = 2048
    data = []
    for st in range(0, len(ids) - W + 1, W):
        w = ids[st:st + W]
        data.append((w[:-1], w[1:]))
    return data[:limit] if limit else data


def build_lambada(tok, limit=None):
    data = []
    for line in open(BENCH / "lambada_test.jsonl"):
        text = json.loads(line)["text"].rstrip()
        k = text.rfind(" ")
        full_ids = tok(text, add_special_tokens=False)["input_ids"]
        ti = tok(" " + text[k + 1:], add_special_tokens=False)["input_ids"]
        if full_ids[-len(ti):] != ti:
            continue
        pred_from = len(full_ids) - len(ti) - 1
        lab = [-100] * pred_from + ti
        data.append((full_ids, lab))
    return data[:limit] if limit else data


def build_piqa(tok, limit=None):
    data = []; gold = []
    items = [json.loads(l) for l in open(BENCH / "piqa_valid.jsonl")]
    labels = [int(x) for x in open(BENCH / "piqa_valid_labels.lst").read().split()]
    items = items[:limit]
    for it, lb in zip(items, labels):
        gold.append(lb)
        for s in (it["sol1"], it["sol2"]):
            q = f"Question: {it['goal']}\nAnswer:"
            q_ids = tok(q, add_special_tokens=False)["input_ids"]
            full_ids = tok(q + " " + s, add_special_tokens=False)["input_ids"]
            n = len(q_ids)
            if full_ids[:n] != q_ids:  # boundary mismatch: tokenize separately
                s_ids = tok(" " + s, add_special_tokens=False)["input_ids"]
                full_ids = q_ids + s_ids; n = len(q_ids)
            lab = [-100] * (n - 1) + full_ids[n:]
            data.append((full_ids, lab))
    return data, gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", action="store_true")
    ap.add_argument("--init-dir", type=Path, default=DATA / "fitlog/exam40/run_v32")
    ap.add_argument("--top-pct", type=float, default=0.03)
    ap.add_argument("--tasks", default="wikitext,lambada,piqa")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = load_tokenizer()
    t0 = time.time()
    embed, fwd, lm_head, gamma = load_teacher() if args.teacher else load_student(args.init_dir, args.top_pct)
    print(f"loaded teacher={args.teacher} t={time.time()-t0:.1f}s mem={torch.cuda.memory_allocated()/2**30:.1f}G", flush=True)
    tasks = args.tasks.split(",")
    limit = args.limit or None
    out = {"teacher": args.teacher, "top_pct": args.top_pct, "init_dir": None if args.teacher else str(args.init_dir)}
    for task in tasks:
        if task == "wikitext":
            data = build_wikitext(tok, limit)
            res, dt = run_task(task, data, embed, fwd, lm_head, gamma, batch=1)
            lps = torch.cat([r[1][0] for r in res])
            ce = float(-lps.mean())
            out["wikitext"] = {"ce": ce, "ppl": float(np.exp(ce)), "n_tok": int(lps.numel()), "time": round(dt, 1)}
        elif task == "lambada":
            data = build_lambada(tok, limit)
            res, dt = run_task(task, data, embed, fwd, lm_head, gamma, batch=args.batch)
            tok_acc = np.mean([r[1][1].float().mean().item() for r in res])
            last_acc = np.mean([r[1][1][-1].item() for r in res])
            nll = -torch.cat([r[1][0] for r in res]).mean().item()
            out["lambada"] = {"word_tok_acc": float(tok_acc), "last_tok_acc": float(last_acc),
                              "nll": float(nll), "n": len(res), "time": round(dt, 1)}
        elif task == "piqa":
            data, gold = build_piqa(tok, limit)
            res, dt = run_task(task, data, embed, fwd, lm_head, gamma, batch=args.batch)
            scores = [float(r[1][0].sum()) for r in res]
            acc = float(np.mean([(scores[2 * i + 1] > scores[2 * i]) == bool(gold[i]) for i in range(len(gold))]))
            out["piqa"] = {"acc": acc, "n": len(gold), "time": round(dt, 1)}
        print(f"=== {task}: {out.get(task)} ===", flush=True)
    tag = "teacher" if args.teacher else args.init_dir.name + f"_p{args.top_pct}"
    outp = args.out or ROOT / "exam/fitlog" / f"results_bench_{tag}.json"
    outp.write_text(json.dumps(out, indent=2))
    print("saved", outp, json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
