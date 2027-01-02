"""router_init exam0: neuron-level top-K with router-broadcast score, exact values.

score_i = r_e(i) + lam * (g_i.x / a0_i + bias_i)      (linear in x)
S = topK(score)
weight  B: p_e / sum_top8(p)                         (independent of S)
        M: B, but 0 for experts outside router top-8
        P: p_e (softmax over all 256, no renormalization)
lam = "o": oracle score |w_i*a_i|*||d_i|| (upper bound, not linear); K=131072: dense
        C: 512 * softmax_{j in S}(score_j)           (neuron-level MoE routing)
out = sum_{i in S} weight_i * silu(g_i.x) * (u_i.x) * d_i + shared_expert(x)
C with lam=0, K=4096 equals the normal model.

Configs "W:K:lam,...". Reports KL/CE vs teacher on clean val_small, optional benchmarks.
"""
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
import eval_benchmark as eb  # noqa: E402

DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
PREP = DATA / "fitlog/exam40"
HIDDEN, NE, INTER = 2048, 256, 512
NK = NE * INTER

ap = argparse.ArgumentParser()
ap.add_argument("--configs", default="C:4096:0")
ap.add_argument("--tokens", type=Path, default=DATA / "clean_pilot/tokens_val_small.npy")
ap.add_argument("--weights", type=Path, default=DATA / "clean_pilot/weights_val_small.npy")
ap.add_argument("--n", type=int, default=25)
ap.add_argument("--no-val", action="store_true")
ap.add_argument("--bench", default="", help="e.g. lambada,piqa")
ap.add_argument("--chunk", type=int, default=512)
ap.add_argument("--out", type=Path, default=ROOT / "exam/router_init/results_exam0.json")
args = ap.parse_args()
torch.set_grad_enabled(False)
t0 = time.time()

model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
    str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
del model.model.visual
model.config._experts_implementation = "eager"
model.config.text_config._experts_implementation = "eager"
model.eval()
lm = model.model.language_model
lm.to("cuda")
lm_head = model.lm_head.weight.to("cuda")
gamma = lm.norm.weight.float() + 1.0
prep = {l: (1.0 / torch.from_numpy(np.load(PREP / f"layer_{l:02d}/a0.npy")).cuda().float(),
            torch.from_numpy(np.load(PREP / f"layer_{l:02d}/bias.npy")).cuda().float())
        for l in range(40)}
MODE = {"w": None, "K": 0, "lam": 0.0}


def sparse_ffn(mlp, l, x):
    wmode, K, lam = MODE["w"], MODE["K"], MODE["lam"]
    gu = mlp.experts.gate_up_proj.view(NE * 2 * INTER, HIDDEN)
    D = mlp.experts.down_proj.permute(0, 2, 1).reshape(NK, HIDDEN)
    inv_a0, bias = prep[l]
    dn = D.float().norm(dim=1) if lam == "o" else None
    rl = F.linear(x, mlp.gate.weight).float()
    p = torch.softmax(rl, -1)
    tv = torch.topk(p, 8, -1).values
    top8 = tv.sum(-1, keepdim=True)
    if wmode == "M":  # B but zero weight outside router top-8 experts
        p = p * (p >= tv[:, -1:])
    outs = []
    for st in range(0, x.shape[0], args.chunk):
        xc = x[st:st + args.chunk]
        n = xc.shape[0]
        gub = F.linear(xc, gu).float().view(n, NE, 2 * INTER)
        g = gub[..., :INTER].reshape(n, NK)
        a = (F.silu(gub[..., :INTER]) * gub[..., INTER:]).reshape(n, NK)
        if wmode in ("B", "M", "P"):
            wf = (p[st:st + n] if wmode == "P" else p[st:st + n] / top8[st:st + n])
            wf = wf.repeat_interleave(INTER, dim=1)
        if lam == "o":  # oracle: importance under the chosen weights
            score = (wf * a).abs() * dn
        else:
            score = rl[st:st + n].repeat_interleave(INTER, dim=1)
            if lam:
                score = score + lam * (g * inv_a0 + bias)
        top = (torch.topk(score, K, dim=-1, sorted=False).indices if K < NK
               else torch.arange(NK, device=x.device).expand(n, NK))
        if wmode in ("B", "M", "P"):
            w = wf.gather(1, top)
        else:
            w = INTER * torch.softmax(score.gather(1, top), -1)
        coef = torch.zeros(n, NK, device=x.device, dtype=torch.bfloat16)
        coef.scatter_(1, top, (w * a.gather(1, top)).to(torch.bfloat16))
        outs.append(coef @ D)
    return torch.cat(outs, 0)


def make_fwd(mlp, l, orig):
    def fwd(hidden_states):
        if MODE["w"] is None:
            return orig(hidden_states)
        b, t, h = hidden_states.shape
        x = hidden_states.reshape(-1, h)
        sh = mlp.shared_expert(x) * torch.sigmoid(mlp.shared_expert_gate(x))
        return (sh + sparse_ffn(mlp, l, x)).reshape(b, t, h)
    return fwd


for l, layer in enumerate(lm.layers):
    layer.mlp.forward = make_fwd(layer.mlp, l, layer.mlp.forward)
masks = {}


def fwd(h):  # pre-norm final hidden, same as eval_benchmark teacher fwd
    L = h.shape[1]
    if L not in masks:
        masks[L] = eb.make_masks(lm, L)
    pe, pos = masks[L]
    pos = pos.expand(h.shape[0], -1)
    for layer in lm.layers:
        h = layer(h, position_embeddings=pe, attention_mask=None, position_ids=pos,
                  cache=None, use_cache=False)
    return h


def logp(h):
    hf = h.float()
    hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
    return F.log_softmax(F.linear(hn, lm_head).float(), -1)


tokens = np.load(args.tokens)[:args.n]
wts = np.load(args.weights)[:args.n]
T = tokens.shape[1]
teacher_h = []
if not args.no_val:
    for s in range(args.n):
        teacher_h.append(fwd(lm.embed_tokens(torch.from_numpy(tokens[s:s + 1].astype(np.int64)).cuda()))[0])


def val_metrics():
    tot = np.zeros(4)
    for s in range(args.n):
        h = fwd(lm.embed_tokens(torch.from_numpy(tokens[s:s + 1].astype(np.int64)).cuda()))[0]
        tgt = torch.from_numpy(tokens[s, 1:].astype(np.int64)).cuda()
        m = torch.from_numpy(wts[s, 1:].astype(np.float32)).cuda() > 0
        for st in range(0, T - 1, 512):
            en = min(st + 512, T - 1)
            lt, ls, mm = logp(teacher_h[s][st:en]), logp(h[st:en]), m[st:en]
            tot += [float(((lt.exp() * (lt - ls)).sum(-1) * mm).sum()),
                    float((-ls.gather(1, tgt[st:en, None])[:, 0] * mm).sum()),
                    float(((ls.argmax(-1) == lt.argmax(-1)) & mm).sum()), float(mm.sum())]
    return {"kl": tot[0] / tot[3], "ce": tot[1] / tot[3], "agree": tot[2] / tot[3]}


def bench_metrics(tasks, tok):
    out = {}
    for task in tasks:
        if task == "lambada":
            res, dt = eb.run_task(task, eb.build_lambada(tok), lm.embed_tokens, fwd, lm_head, gamma, 8)
            out[task] = {"last_tok_acc": float(np.mean([r[1][1][-1].item() for r in res])),
                         "word_acc": float(np.mean([r[1][1].all().item() for r in res])),
                         "nll": float(-torch.cat([r[1][0] for r in res]).mean())}
        elif task == "piqa":
            data, gold = eb.build_piqa(tok)
            res, dt = eb.run_task(task, data, lm.embed_tokens, fwd, lm_head, gamma, 8)
            sc = [float(r[1][0].sum()) for r in res]
            out[task] = {"acc": float(np.mean([(sc[2 * i + 1] > sc[2 * i]) == bool(gold[i])
                                               for i in range(len(gold))]))}
        print(f"  {task}: {out[task]}", flush=True)
    return out


tok = eb.load_tokenizer() if args.bench else None
results = json.loads(args.out.read_text()) if args.out.exists() else {}
for cfg in args.configs.split(","):
    w, K, lam = cfg.split(":")
    MODE.update(w=None if w == "teacher" else w, K=int(K), lam=lam if lam == "o" else float(lam))
    r = results.get(cfg, {"pct": int(K) / NK})
    if not args.no_val:
        r.update(val_metrics())
    if args.bench:
        r.update(bench_metrics(args.bench.split(","), tok))
    results[cfg] = r
    print(f"{cfg:14s} {json.dumps(r)} t={time.time()-t0:.1f}s", flush=True)
    args.out.write_text(json.dumps(results, indent=2))
print("ALL DONE", flush=True)
