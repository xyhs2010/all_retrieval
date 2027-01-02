"""Diagnostic: neuron selection rules with exact values, end-to-end vs teacher.

Every FFN keeps exact values c_i = w_e(i) * silu(g_i.x) * (u_i.x) (w_e = teacher top-8
renormalized router weight, 0 outside top-8 for oracle) and only changes which K
neurons are kept:
  router : top-(K/512) experts by router logit (linear), renormalized
  oracle : top-K neurons by |c_i|*||d_i|| (upper bound, not linear)
  linear : top-K by prep score g.x/a0 + 2*router_e.x + bias (linear), values use
           p_e/sum(top8 p) for every expert
Reports KL(teacher||student), CE, top1 agreement on clean val_small.
"""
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
PREP = DATA / "fitlog/exam40"
HIDDEN, NE, INTER = 2048, 256, 512
NK = NE * INTER

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=Path, default=DATA / "clean_pilot/tokens_val_small.npy")
ap.add_argument("--weights", type=Path, default=DATA / "clean_pilot/weights_val_small.npy")
ap.add_argument("--n", type=int, default=25)
ap.add_argument("--seq-len", type=int, default=4096)
ap.add_argument("--ks", default="4096,2048,1024,512")
ap.add_argument("--methods", default="router,oracle,linear")
ap.add_argument("--chunk", type=int, default=512)
ap.add_argument("--out", type=Path, default=ROOT / "exam/fitlog/results_diag_select.json")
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
prep = {l: (torch.from_numpy(np.load(PREP / f"layer_{l:02d}/a0.npy")).cuda().float(),
            torch.from_numpy(np.load(PREP / f"layer_{l:02d}/bias.npy")).cuda().float())
        for l in range(40)}

MODE = {"method": None, "K": 0}


def sparse_ffn(mlp, l, x):
    """x: (N, H) bf16 -> FFN output (N, H) bf16 under MODE."""
    method, K = MODE["method"], MODE["K"]
    gu = mlp.experts.gate_up_proj.view(NE * 2 * INTER, HIDDEN)
    D = mlp.experts.down_proj.permute(0, 2, 1).reshape(NK, HIDDEN)
    dn = D.float().norm(dim=1) if method == "oracle" else None
    inv_a0, bias = 1.0 / prep[l][0], prep[l][1]
    rl = F.linear(x, mlp.gate.weight).float()
    p = torch.softmax(rl, -1)
    tv, ti = torch.topk(p, 8, -1)
    outs = []
    for st in range(0, x.shape[0], args.chunk):
        xc = x[st:st + args.chunk]
        n = xc.shape[0]
        gub = F.linear(xc, gu).float().view(n, NE, 2 * INTER)
        g, u = gub[..., :INTER], gub[..., INTER:]
        a = F.silu(g) * u                                   # (n, NE, INTER)
        if method == "router":
            ke = K // INTER
            w = torch.zeros(n, NE, device=x.device)
            w.scatter_(1, ti[st:st + n, :ke],
                       tv[st:st + n, :ke] / tv[st:st + n, :ke].sum(-1, keepdim=True))
            coef = (a * w.unsqueeze(-1)).view(n, NK)
        else:
            if method == "oracle":
                w = torch.zeros(n, NE, device=x.device)
                w.scatter_(1, ti[st:st + n], tv[st:st + n] / tv[st:st + n].sum(-1, keepdim=True))
                c = (a * w.unsqueeze(-1)).view(n, NK)
                score = c.abs() * dn
            else:  # linear
                w = p[st:st + n] / tv[st:st + n].sum(-1, keepdim=True)
                c = (a * w.unsqueeze(-1)).view(n, NK)
                score = (g.reshape(n, NK) * inv_a0 + bias
                         + 2.0 * rl[st:st + n].repeat_interleave(INTER, dim=1))
            top = torch.topk(score, K, dim=-1, sorted=False).indices
            coef = torch.zeros_like(c).scatter_(1, top, c.gather(1, top))
        outs.append((coef.to(torch.bfloat16) @ D))
    return torch.cat(outs, 0)


def make_fwd(mlp, l, orig):
    def fwd(hidden_states):
        if MODE["method"] is None:
            return orig(hidden_states)
        b, t, h = hidden_states.shape
        x = hidden_states.reshape(-1, h)
        sh = mlp.shared_expert(x) * torch.sigmoid(mlp.shared_expert_gate(x))
        return (sh + sparse_ffn(mlp, l, x)).reshape(b, t, h)
    return fwd


for l, layer in enumerate(lm.layers):
    layer.mlp.forward = make_fwd(layer.mlp, l, layer.mlp.forward)

T = args.seq_len
dummy = torch.zeros(1, T, HIDDEN, dtype=torch.bfloat16, device="cuda")
fp = torch.arange(T, device="cuda").view(1, 1, -1).expand(4, 1, -1)
pos = fp[0]
pe = tuple(t.to("cuda") for t in lm.rotary_emb(dummy, fp[1:]))
mk = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
      "cache": None, "position_ids": pos}
m_full, m_lin = create_causal_mask(**mk), create_recurrent_attention_mask(**mk)


def final_hidden(ids):
    h = lm.embed_tokens(ids)
    for layer in lm.layers:
        mask = m_full if layer.block_type == "full_attention" else m_lin
        h = layer(h, position_embeddings=pe, attention_mask=mask, position_ids=pos,
                  cache=None, use_cache=False)
    return lm.norm(h)[0]


tokens = np.load(args.tokens)[:args.n, :T]
wts = np.load(args.weights)[:args.n, :T]
teacher_h = []
for s in range(args.n):
    teacher_h.append(final_hidden(torch.from_numpy(tokens[s:s + 1].astype(np.int64)).cuda()))
print(f"teacher done t={time.time()-t0:.1f}s mem={torch.cuda.max_memory_allocated()/2**30:.1f}G",
      flush=True)


def score(student_h, s):
    tgt = torch.from_numpy(tokens[s, 1:].astype(np.int64)).cuda()
    w = torch.from_numpy(wts[s, 1:].astype(np.float32)).cuda() > 0
    kl = ce = agree = 0.0
    for st in range(0, T - 1, 512):
        en = min(st + 512, T - 1)
        lt = F.log_softmax(F.linear(teacher_h[s][st:en], lm_head).float(), -1)
        ls = F.log_softmax(F.linear(student_h[st:en], lm_head).float(), -1)
        m = w[st:en]
        kl += float(((lt.exp() * (lt - ls)).sum(-1) * m).sum())
        ce += float((-ls.gather(1, tgt[st:en, None])[:, 0] * m).sum())
        agree += float(((ls.argmax(-1) == lt.argmax(-1)) & m).sum())
    return kl, ce, agree, float(w.sum())


results = {}
configs = [("teacher", 0)] + [(m, int(k)) for k in args.ks.split(",") for m in args.methods.split(",")]
for method, K in configs:
    MODE["method"], MODE["K"] = (None, 0) if method == "teacher" else (method, K)
    tot = np.zeros(4)
    for s in range(args.n):
        ids = torch.from_numpy(tokens[s:s + 1].astype(np.int64)).cuda()
        h = teacher_h[s] if method == "teacher" else final_hidden(ids)
        tot += np.array(score(h, s))
    r = {"kl": tot[0] / tot[3], "ce": tot[1] / tot[3], "agree": tot[2] / tot[3],
         "K": K, "pct": K / NK}
    results[f"{method}_{K}"] = r
    print(f"{method:7s} K={K:5d} ({100*K/NK:.2f}%) kl={r['kl']:.4f} ce={r['ce']:.4f} "
          f"agree={r['agree']:.4f} t={time.time()-t0:.1f}s", flush=True)
    args.out.write_text(json.dumps(results, indent=2))
print("ALL DONE", flush=True)
