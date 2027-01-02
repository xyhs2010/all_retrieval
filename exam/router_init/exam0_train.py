"""router_init exam0 training: start from normal, learn neuron-level linear score with CE.

score_i = r_e(i) + sg_i*(g_i.x) + b_i + (W1 W2 x)_i     r = wr.x  (linear in x)
S = topK(score); out = sum_{i in S} p_e/sum_top8(p) * silu(g_i.x)*(u_i.x) * d_i + shared
Init sg=b=W1=0, wr=router -> K=4096 forward equals normal exactly.
Gradient to the score: forward hard top-K; backward straight-through
sigmoid((s-tau)/T) over the top-2K candidates (tau = mid of K-th/K+1-th score).
--mode router : train wr only (expert-level control)
--mode neuron : train wr + sg, b, W1, W2
Dev: LAMBADA validation (cimec) + PIQA train subsets; plus clean val_small CE.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
sys.path.insert(0, str(ROOT / "exam/fitlog"))
import eval_benchmark as eb  # noqa: E402

DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
CLEAN = DATA / "clean_pilot"
HIDDEN, NE, INTER = 2048, 256, 512
NK = NE * INTER
QA_TRAIN = range(440, 1101)      # qa_choice_en span in tokens_train (excluded)
QA_VALSMALL = range(5, 10)

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["router", "neuron"], default="neuron")
ap.add_argument("--K", type=int, default=4096)
ap.add_argument("--T", type=float, default=1.0)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--lr-router", type=float, default=1e-5)
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--lr-min-ratio", type=float, default=0.1)
ap.add_argument("--seq-len", type=int, default=4096)
ap.add_argument("--chunk", type=int, default=512)
ap.add_argument("--eval-every", type=int, default=100)
ap.add_argument("--dev-n", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tokens-file", type=Path, default=CLEAN / "tokens_train.npy")
ap.add_argument("--weights-file", type=Path, default=CLEAN / "weights_train.npy")
ap.add_argument("--init-dir", type=Path, default=None)
ap.add_argument("--hs-n", type=int, default=2000)
ap.add_argument("--test-only", action="store_true", help="eval LAMBADA test + PIQA valid, save per-item")
ap.add_argument("--train-spans", default="", help="e.g. 0:440,1101:1878 (default: all but QA)")
ap.add_argument("--out-dir", type=Path, default=DATA / "router_init/exam0_run")
ap.add_argument("--res-file", type=Path, default=ROOT / "exam/router_init/results_exam0_train.json")
args = ap.parse_args()
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)
t0 = time.time()

model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
    str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
del model.model.visual
model.config._experts_implementation = "eager"
model.config.text_config._experts_implementation = "eager"
model.eval()
for p_ in model.parameters():
    p_.requires_grad_(False)
lm = model.model.language_model
lm.to("cuda")
lm_head = model.lm_head.weight.to("cuda")
gamma = lm.norm.weight.float() + 1.0
K, K2 = args.K, 2 * args.K

params = []
for l, layer in enumerate(lm.layers):
    mlp = layer.mlp
    P = {"wr": torch.nn.Parameter(mlp.gate.weight.detach().float().clone())}
    if args.mode == "neuron":
        P["sg"] = torch.nn.Parameter(torch.zeros(NK, device="cuda"))
        P["b"] = torch.nn.Parameter(torch.zeros(NK, device="cuda"))
        P["W1"] = torch.nn.Parameter(torch.zeros(NK, args.rank, device="cuda"))
        P["W2"] = torch.nn.Parameter(torch.randn(args.rank, HIDDEN, device="cuda") * 0.01)
    mlp.P = P
    params.append(P)


def sparse_ffn(mlp, x):
    P = mlp.P
    gu = mlp.experts.gate_up_proj.view(NE * 2 * INTER, HIDDEN)
    D = mlp.experts.down_proj.permute(0, 2, 1).reshape(NK, HIDDEN)
    xf = x.float()
    rl = xf @ P["wr"].T
    p = torch.softmax(rl, -1)
    wexp = p / torch.topk(p, 8, -1).values.sum(-1, keepdim=True)
    train = torch.is_grad_enabled()
    outs = []
    for st in range(0, x.shape[0], args.chunk):
        xc, n = x[st:st + args.chunk], min(args.chunk, x.shape[0] - st)
        gub = F.linear(xc, gu).float().view(n, NE, 2 * INTER)
        g = gub[..., :INTER].reshape(n, NK)
        a = (F.silu(gub[..., :INTER]) * gub[..., INTER:]).reshape(n, NK)
        score = rl[st:st + n].repeat_interleave(INTER, dim=1)
        if "sg" in P:
            score = (score + P["sg"] * g + P["b"]
                     + (xf[st:st + n] @ P["W2"].T) @ P["W1"].T)
        if train:
            sv, ci = torch.topk(score, K2, dim=-1, sorted=True)
            tau = 0.5 * (sv[:, K - 1:K] + sv[:, K:K + 1]).detach()
            soft = torch.sigmoid((sv - tau) / args.T)
            hard = torch.zeros_like(soft)
            hard[:, :K] = 1.0
            m = hard + soft - soft.detach()
        else:
            ci = torch.topk(score, K, dim=-1, sorted=False).indices
            m = 1.0
        w = wexp[st:st + n].repeat_interleave(INTER, dim=1).gather(1, ci)
        c = (w * a.gather(1, ci) * m).to(torch.bfloat16)
        coef = torch.zeros(n, NK, device=x.device, dtype=torch.bfloat16).scatter(1, ci, c)
        outs.append(coef @ D)
    return torch.cat(outs, 0)


def make_fwd(mlp):
    def fwd(hidden_states):
        b, t, h = hidden_states.shape
        x = hidden_states.reshape(-1, h)
        sh = mlp.shared_expert(x) * torch.sigmoid(mlp.shared_expert_gate(x))
        return (sh + sparse_ffn(mlp, x)).reshape(b, t, h)
    return fwd


for layer in lm.layers:
    layer.mlp.forward = make_fwd(layer.mlp)

# ---- train forward (single sequence, causal masks, per-layer checkpoint) ----
L = args.seq_len
dummy = torch.zeros(1, L, HIDDEN, dtype=torch.bfloat16, device="cuda")
fp = torch.arange(L, device="cuda").view(1, 1, -1).expand(4, 1, -1)
tr_pos = fp[0]
tr_pe = tuple(t.to("cuda") for t in lm.rotary_emb(dummy, fp[1:]))
mk = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
      "cache": None, "position_ids": tr_pos}
m_full, m_lin = create_causal_mask(**mk), create_recurrent_attention_mask(**mk)


def train_hidden(ids):
    h = lm.embed_tokens(ids)
    for layer in lm.layers:
        mask = m_full if layer.block_type == "full_attention" else m_lin
        h = checkpoint(lambda h_, layer=layer, mask=mask: layer(
            h_, position_embeddings=tr_pe, attention_mask=mask, position_ids=tr_pos,
            cache=None, use_cache=False), h, use_reentrant=False)
    return h[0]


def norm_logits(h):
    hf = h.float()
    hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
    return F.linear(hn, lm_head).float()


def ce_chunk(h, t, m):
    return (F.cross_entropy(norm_logits(h), t, reduction="none") * m).sum()


# ---- eval forward (batched, same as eval_benchmark teacher fwd) ----
masks = {}


def eval_fwd(h):
    Lh = h.shape[1]
    if Lh not in masks:
        masks[Lh] = eb.make_masks(lm, Lh)
    pe, pos = masks[Lh]
    pos = pos.expand(h.shape[0], -1)
    for layer in lm.layers:
        h = layer(h, position_embeddings=pe, attention_mask=None, position_ids=pos,
                  cache=None, use_cache=False)
    return h


tok = eb.load_tokenizer()


def build_lambada_dev(n):
    data = []
    for text in pq.read_table(DATA / "bench/lambada_dev.parquet").column("text").to_pylist():
        text = text.strip()
        k = text.rfind(" ")
        full = tok(text, add_special_tokens=False)["input_ids"]
        ti = tok(" " + text[k + 1:], add_special_tokens=False)["input_ids"]
        if full[-len(ti):] != ti:
            continue
        data.append((full, [-100] * (len(full) - len(ti) - 1) + ti))
        if len(data) == n:
            break
    return data


def build_piqa_dev(n):
    data, gold = [], []
    for it in pq.read_table(DATA / "bench/piqa_train.parquet").to_pylist()[:n]:
        gold.append(int(it["label"]))
        q = f"Question: {it['goal']}\nAnswer:"
        q_ids = tok(q, add_special_tokens=False)["input_ids"]
        for s in (it["sol1"], it["sol2"]):
            full = tok(q + " " + s, add_special_tokens=False)["input_ids"]
            if full[:len(q_ids)] != q_ids:
                full = q_ids + tok(" " + s, add_special_tokens=False)["input_ids"]
            data.append((full, [-100] * (len(q_ids) - 1) + full[len(q_ids):]))
    return data, gold


lam_dev = build_lambada_dev(args.dev_n)
piqa_dev, piqa_gold = build_piqa_dev(args.dev_n)
tokens = np.load(args.tokens_file, mmap_mode="r")
wts = np.load(args.weights_file, mmap_mode="r")
train_ids = ([s for sp in args.train_spans.split(",") for s in range(*map(int, sp.split(":")))]
             if args.train_spans else [s for s in range(tokens.shape[0])
                                      if args.tokens_file != CLEAN / "tokens_train.npy" or s not in QA_TRAIN])
vs_tok = np.load(CLEAN / "tokens_val_small.npy")
vs_w = np.load(CLEAN / "weights_val_small.npy")
vs_ids = [s for s in range(vs_tok.shape[0]) if s not in QA_VALSMALL]


@torch.no_grad()
def evaluate():
    res, _ = eb.run_task("lambada_dev", lam_dev, lm.embed_tokens, eval_fwd, lm_head, gamma, 8)
    out = {"lambada_acc": float(np.mean([r[1][1][-1].item() for r in res])),
           "lambada_nll": float(-torch.cat([r[1][0] for r in res]).mean())}
    res, _ = eb.run_task("piqa_dev", piqa_dev, lm.embed_tokens, eval_fwd, lm_head, gamma, 8)
    sc = [float(r[1][0].sum()) for r in res]
    out["piqa_acc"] = float(np.mean([(sc[2 * i + 1] > sc[2 * i]) == bool(piqa_gold[i])
                                     for i in range(len(piqa_gold))]))
    ce = cnt = 0.0
    for s in vs_ids:
        ids = torch.from_numpy(vs_tok[s:s + 1].astype(np.int64)).cuda()
        h = eval_fwd(lm.embed_tokens(ids))[0][:-1]
        t = ids[0, 1:]
        m = torch.from_numpy(vs_w[s, 1:].astype(np.float32)).cuda() > 0
        for st in range(0, t.shape[0], 512):
            ce += float((F.cross_entropy(norm_logits(h[st:st + 512]), t[st:st + 512],
                                         reduction="none") * m[st:st + 512]).sum())
            cnt += float(m[st:st + 512].sum())
    out["val_ce"] = ce / cnt
    out["dev_score"] = 0.5 * (out["lambada_acc"] + out["piqa_acc"])
    return out


def save(tag):
    d = args.out_dir / tag
    d.mkdir(parents=True, exist_ok=True)
    for l, P in enumerate(params):
        torch.save({k: v.detach().cpu() for k, v in P.items()}, d / f"layer_{l:02d}.pt")


if args.init_dir is not None:
    with torch.no_grad():
        for l, P in enumerate(params):
            sd = torch.load(args.init_dir / f"layer_{l:02d}.pt")
            for k, v in P.items():
                v.copy_(sd[k].to(v.device))
def mc_tasks():
    B = DATA / "bench"
    hs = pq.read_table(B / "hellaswag_val.parquet").to_pylist()[:args.hs_n]
    t = {"hellaswag": [(f"{x['activity_label']}: {x['ctx']}", list(x["endings"]), int(x["label"]))
                       for x in hs]}
    for name, f in (("arc_e", "arc_easy_test.parquet"), ("arc_c", "arc_challenge_test.parquet")):
        t[name] = [(f"Question: {x['question']}\nAnswer:", list(x["choices"]["text"]),
                    list(x["choices"]["label"]).index(x["answerKey"]))
                   for x in pq.read_table(B / f).to_pylist() if x["answerKey"] in x["choices"]["label"]]
    return t


if args.test_only:
    with torch.no_grad():
        res, _ = eb.run_task("lambada", eb.build_lambada(tok), lm.embed_tokens, eval_fwd, lm_head, gamma, 8)
        lam = [int(r[1][1][-1].item()) for r in res]
        lam_nll = float(-torch.cat([r[1][0] for r in res]).mean())
        data, gold = eb.build_piqa(tok)
        res, _ = eb.run_task("piqa", data, lm.embed_tokens, eval_fwd, lm_head, gamma, 8)
        sc = [float(r[1][0].sum()) for r in res]
        pq_ok = [int((sc[2 * i + 1] > sc[2 * i]) == bool(gold[i])) for i in range(len(gold))]
        out = {"init_dir": str(args.init_dir), "lambada_acc": float(np.mean(lam)), "lambada_nll": lam_nll,
               "piqa_acc": float(np.mean(pq_ok)), "lambada_items": lam, "piqa_items": pq_ok}
        for name, items in mc_tasks().items():
            data, idx = [], []
            for qi, (ctx, chs, _) in enumerate(items):
                c_ids = tok(ctx, add_special_tokens=False)["input_ids"]
                for ch in chs:
                    a_ids = tok(" " + ch, add_special_tokens=False)["input_ids"]
                    data.append((c_ids + a_ids, [-100] * (len(c_ids) - 1) + a_ids))
                    idx.append((qi, len(ch)))
            res, _ = eb.run_task(name, data, lm.embed_tokens, eval_fwd, lm_head, gamma, 8)
            sc = {}
            for (qi, nch), r in zip(idx, res):
                lp = float(r[1][0].sum())
                sc.setdefault(qi, []).append((lp, lp / max(1, nch)))
            ok = [int(np.argmax([x[0] for x in sc[q]]) == items[q][2]) for q in range(len(items))]
            okn = [int(np.argmax([x[1] for x in sc[q]]) == items[q][2]) for q in range(len(items))]
            out[f"{name}_acc"], out[f"{name}_acc_norm"] = float(np.mean(ok)), float(np.mean(okn))
            out[f"{name}_items"], out[f"{name}_norm_items"] = ok, okn
            print(name, out[f"{name}_acc"], out[f"{name}_acc_norm"], flush=True)
    args.res_file.write_text(json.dumps(out))
    print("TEST", json.dumps({k: v for k, v in out.items() if not k.endswith("items")}), flush=True)
    sys.exit(0)

groups = [{"params": [P["wr"] for P in params], "lr": args.lr_router}]
if args.mode == "neuron":
    groups.append({"params": [P[k] for P in params for k in ("sg", "b", "W1", "W2")],
                   "lr": args.lr})
opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.95))
base_lrs = [g["lr"] for g in groups]

history = []
ev = evaluate()
history.append({"step": 0, **ev})
print(f"step 0 {json.dumps(ev)} t={time.time()-t0:.1f}s mem={torch.cuda.max_memory_allocated()/2**30:.1f}G",
      flush=True)
best = ev["dev_score"]
perm = []
for step in range(1, args.steps + 1):
    if not perm:
        perm = list(rng.permutation(train_ids))
    s = int(perm.pop())
    ids = torch.from_numpy(tokens[s:s + 1, :L].astype(np.int64)).cuda()
    tgt = ids[0, 1:]
    msk = torch.from_numpy(wts[s, 1:L].astype(np.float32)).cuda().gt(0).float()
    h = train_hidden(ids)[:-1]
    loss = torch.zeros((), device="cuda")
    for st in range(0, h.shape[0], 512):
        loss = loss + checkpoint(ce_chunk, h[st:st + 512], tgt[st:st + 512], msk[st:st + 512],
                                 use_reentrant=False)
    loss = loss / msk.sum().clamp_min(1.0)
    fac = (step / args.warmup if step <= args.warmup else
           args.lr_min_ratio + (1 - args.lr_min_ratio) * 0.5
           * (1 + np.cos(np.pi * (step - args.warmup) / max(1, args.steps - args.warmup))))
    for g_, b_ in zip(opt.param_groups, base_lrs):
        g_["lr"] = b_ * fac
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = float(torch.nn.utils.clip_grad_norm_([p_ for g_ in groups for p_ in g_["params"]], 1.0))
    opt.step()
    if step % 10 == 0:
        print(f"step {step} loss={loss.item():.4f} gn={gn:.3e} t={time.time()-t0:.1f}s", flush=True)
    if step % args.eval_every == 0 or step == args.steps:
        ev = evaluate()
        history.append({"step": step, "loss": float(loss.item()), **ev})
        print(f"eval {step} {json.dumps(ev)} t={time.time()-t0:.1f}s", flush=True)
        save(f"step{step}")
        if ev["dev_score"] > best:
            best = ev["dev_score"]
            save("best")
    args.res_file.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                         "history": history}, indent=2))
print("ALL DONE", flush=True)
