"""router_init exam1: reduce K (active neurons) w/o losing vs normal. Fork of exam0_train.py.

exam1 additions: --K-eval (eval several K), --K-sched cubic (K 4096 -> --K over first 60%),
--init-lam (sg=lam/a0, b=lam*bias from exam40 prep), --mode expert (select K//512 whole
experts, weight p_e/sum_topk p; router-only training), --oracle (eval: top-8-only |w*a|*||d||),
--eval-only (dev eval at --K-eval, then exit).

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
ap.add_argument("--mode", choices=["router", "neuron", "expert", "act"], default="neuron")
ap.add_argument("--K", type=int, default=4096)
ap.add_argument("--K-eval", default="", help="comma list; default = --K")
ap.add_argument("--K-sched", choices=["const", "cubic"], default="const")
ap.add_argument("--init-lam", type=float, default=0.0)
ap.add_argument("--init-dnorm", action="store_true", help="b += lam*log||d_i||")
ap.add_argument("--oracle", action="store_true")
ap.add_argument("--mask8", action="store_true", help="zero weight outside router top-8 (M)")
ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--act-grid", default="", help="eval-only: 'beta:keep,...' Swish-beta act + keep top frac by |f(gate)|")
ap.add_argument("--beta-max", type=float, default=100.0, help="act mode: Swish-beta anneal 1 -> beta-max (inf = ReLU at end)")
ap.add_argument("--anneal", type=int, default=300, help="act mode: steps for beta / L1 ramp")
ap.add_argument("--l1", type=float, default=0.0, help="act mode: final L1 weight on |f(z-theta)| of selected")
ap.add_argument("--lora-ffn", type=int, default=0, help="act mode: rank of flattened LoRA on gate/up/down (mergeable)")
ap.add_argument("--lora-exp", type=int, default=0, help="act mode: per-expert LoRA rank on gate/up/down (mergeable)")
ap.add_argument("--comp", type=int, default=0, help="act mode: dense compensator width: out += C2 silu(C1 x)")
ap.add_argument("--kd", type=float, default=0.0, help="weight of KL(normal || student) added to CE (online normal teacher)")
ap.add_argument("--lr-lora", type=float, default=3e-4)
ap.add_argument("--keep-train", type=float, default=1.0, help="act mode: train with truncation to top frac by |f|")
ap.add_argument("--keep-by", choices=["absf", "z", "absa", "absc", "union"], default="absf",
                help="truncation rank: |f(z)|, signed z (linear), |f*u|, |w f u|*||d|| (oracle-M), "
                     "union = candidates from 3 linear MIPS routes (z, u, -u) reranked by |w f u|*||d||")
ap.add_argument("--keep-mode", choices=["topk", "thresh"], default="topk", help="per-token top-K or per-chunk threshold (CATS-like)")
ap.add_argument("--cand-mult", type=float, default=2.0, help="union: total candidates = cand_mult * kept")
ap.add_argument("--keep-eval", default="1,0.32,0.16")
ap.add_argument("--keep-sel", default="0.16", help="act mode: keep level used for best ckpt")
ap.add_argument("--act-stats", action="store_true", help="eval: per-layer share of |contrib| from gate z<0")
ap.add_argument("--rank-w", type=float, default=0.0, help="aux BCE to oracle-M top-K, all neurons")
ap.add_argument("--rank-steps", type=int, default=50)
ap.add_argument("--recon-w", type=float, default=0.0, help="aux per-layer relMSE to normal (top-8) FFN out")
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
ap.add_argument("--out-dir", type=Path, default=DATA / "router_init/exam1_run")
ap.add_argument("--res-file", type=Path, default=ROOT / "exam/router_init/results_exam1_train.json")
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
K_CUR = [args.K]
RANK = []  # per-step aux rank losses (filled in sparse_ffn when RANK_ON)
RANK_ON = [False]
FWD = [False]  # True only in the first forward (not checkpoint recompute) -> keep aux terms
DN = {}
ACT = {"beta": 1.0, "keep": 1.0}
STATS = {}  # layer -> [neg_mass, tot_mass]
LAYER_OF = {}
L1_W = [0.0]
TEACHER = [False]  # forward as exact normal (original router, top-8, SiLU, no adapters)
ACTIVE = []  # eval: fraction of selected with z - theta > 0


def act_fn(z):  # Swish-beta: beta=1 SiLU, beta=inf ReLU
    b = ACT["beta"]
    return F.silu(z) if b == 1.0 else F.relu(z) if b == float("inf") else z * torch.sigmoid(b * z)
K_EVAL = sorted({args.K, *(int(k) for k in args.K_eval.split(",") if k)}, reverse=True)
PREP = DATA / "fitlog/exam40"

params = []
for l, layer in enumerate(lm.layers):
    mlp = layer.mlp
    P = {"wr": torch.nn.Parameter(mlp.gate.weight.detach().float().clone())}
    if args.mode == "neuron":
        inv_a0 = 1.0 / torch.from_numpy(np.load(PREP / f"layer_{l:02d}/a0.npy")).float().cuda()
        bias = torch.from_numpy(np.load(PREP / f"layer_{l:02d}/bias.npy")).float().cuda()
        P["sg"] = torch.nn.Parameter(args.init_lam * inv_a0)
        if args.init_dnorm:
            dn = mlp.experts.down_proj.float().norm(dim=1).reshape(NK)  # (E, H, I) -> per neuron
            bias = bias + torch.where(dn > 0, dn.log(), torch.full_like(dn, -1e4))  # dead rows: never select
        P["b"] = torch.nn.Parameter(args.init_lam * bias)
        P["W1"] = torch.nn.Parameter(torch.zeros(NK, args.rank, device="cuda"))
        P["W2"] = torch.nn.Parameter(torch.randn(args.rank, HIDDEN, device="cuda") * 0.01)
    if args.mode == "act":
        P["th"] = torch.nn.Parameter(torch.zeros(NK, device="cuda"))
        P["sc"] = torch.nn.Parameter(torch.ones(NK, device="cuda"))
        if args.lora_ffn:
            r_ = args.lora_ffn
            for k in ("G", "U"):  # dz = Ga (Gb x): Ga zero-init
                P[k + "a"] = torch.nn.Parameter(torch.zeros(NK, r_, device="cuda"))
                P[k + "b"] = torch.nn.Parameter(torch.randn(r_, HIDDEN, device="cuda") * 0.01)
            P["Da"] = torch.nn.Parameter(torch.randn(NK, r_, device="cuda") * 0.01)  # dout = (coef Da) Db
            P["Db"] = torch.nn.Parameter(torch.zeros(r_, HIDDEN, device="cuda"))
        if args.comp:
            P["C1"] = torch.nn.Parameter(torch.randn(HIDDEN, args.comp, device="cuda") / HIDDEN ** 0.5)
            P["C2"] = torch.nn.Parameter(torch.zeros(args.comp, HIDDEN, device="cuda"))
        if args.lora_exp:
            r_ = args.lora_exp
            for k in ("g", "u"):  # per expert: dz_e = (x A_e) B_e, A: (H, E*r), B: (E, r, I) zero-init
                P[k + "A"] = torch.nn.Parameter(torch.randn(HIDDEN, NE * r_, device="cuda") * 0.01)
                P[k + "B"] = torch.nn.Parameter(torch.zeros(NE, r_, INTER, device="cuda"))
            P["dA"] = torch.nn.Parameter(torch.randn(NE, INTER, r_, device="cuda") * 0.01)  # dout = sum_e (coef_e dA_e) dB_e
            P["dB"] = torch.nn.Parameter(torch.zeros(NE, r_, HIDDEN, device="cuda"))
    mlp.P = P
    LAYER_OF[id(P)] = l
    params.append(P)


def normal_ffn(mlp, x):
    gu = mlp.experts.gate_up_proj.view(NE * 2 * INTER, HIDDEN)
    D = mlp.experts.down_proj.permute(0, 2, 1).reshape(NK, HIDDEN)
    p = torch.softmax(F.linear(x, mlp.gate.weight).float(), -1)
    tv = torch.topk(p, 8, -1).values
    w8 = (p * (p >= tv[:, -1:]) / tv.sum(-1, keepdim=True)).repeat_interleave(INTER, dim=1)
    outs = []
    for st in range(0, x.shape[0], args.chunk):
        xc, n = x[st:st + args.chunk], min(args.chunk, x.shape[0] - st)
        gub = F.linear(xc, gu).float().view(n, NE, 2 * INTER)
        a = (F.silu(gub[..., :INTER]) * gub[..., INTER:]).reshape(n, NK)
        outs.append((w8[st:st + n] * a).to(torch.bfloat16) @ D)
    return torch.cat(outs, 0)


def sparse_ffn(mlp, x):
    if TEACHER[0]:
        return normal_ffn(mlp, x)
    P = mlp.P
    gu = mlp.experts.gate_up_proj.view(NE * 2 * INTER, HIDDEN)
    D = mlp.experts.down_proj.permute(0, 2, 1).reshape(NK, HIDDEN)
    xf = x.float()
    rl = xf @ P["wr"].T
    p = torch.softmax(rl, -1)
    K = K_CUR[0]
    K2 = 2 * K
    tv = torch.topk(p, K // INTER if args.mode == "expert" else 8, -1).values
    wexp = p / tv.sum(-1, keepdim=True)
    train = torch.is_grad_enabled()
    oracle = args.oracle and not train
    if args.mask8 and not oracle:
        wexp = wexp * (p >= tv[:, -1:]).detach()
    if oracle:  # M weights (0 outside router top-8), score = |w*a|*||d||
        wexp = wexp * (p >= tv[:, -1:])
        dn = D.float().norm(dim=1)
    outs = []
    for st in range(0, x.shape[0], args.chunk):
        xc, n = x[st:st + args.chunk], min(args.chunk, x.shape[0] - st)
        gub = F.linear(xc, gu).float().view(n, NE, 2 * INTER)
        g = gub[..., :INTER].reshape(n, NK)
        zg = gub[..., :INTER].reshape(n, NK)
        up = gub[..., INTER:].reshape(n, NK)
        if "Ga" in P:
            xcf = xc.float()
            zg = zg + (xcf @ P["Gb"].T) @ P["Ga"].T
            up = up + (xcf @ P["Ub"].T) @ P["Ua"].T
        if "gA" in P:
            xcf = xc.float()
            r_ = args.lora_exp
            zg = zg + torch.einsum("ner,eri->nei", (xcf @ P["gA"]).view(n, NE, r_), P["gB"]).reshape(n, NK)
            up = up + torch.einsum("ner,eri->nei", (xcf @ P["uA"]).view(n, NE, r_), P["uB"]).reshape(n, NK)
        if "th" in P:
            zg = zg - P["th"]
        fg = act_fn(zg)
        a = fg * up
        if "sc" in P:
            a = a * P["sc"]
        score = rl[st:st + n].repeat_interleave(INTER, dim=1)
        if oracle:
            score = (wexp[st:st + n].repeat_interleave(INTER, dim=1) * a).abs() * dn
        elif "sg" in P:
            score = (score + P["sg"] * g + P["b"]
                     + (xf[st:st + n] @ P["W2"].T) @ P["W1"].T)
        if train:
            sv, ci = torch.topk(score, K2, dim=-1, sorted=True)
            tau = 0.5 * (sv[:, K - 1:K] + sv[:, K:K + 1]).detach()
            soft = torch.sigmoid((sv - tau) / args.T)
            hard = torch.zeros_like(soft)
            hard[:, :K] = 1.0
            m = hard + soft - soft.detach()
            if RANK_ON[0]:
                r_ = args.rank_w * rank_loss(P, rl, wexp, tv, g, a, xf, st, n, K, D)
                if FWD[0]:
                    RANK.append(r_)
        else:
            ci = torch.topk(score, K, dim=-1, sorted=False).indices
            m = 1.0
        w = wexp[st:st + n].repeat_interleave(INTER, dim=1).gather(1, ci)
        c = w * a.gather(1, ci) * m
        if "th" in P and train and args.l1 > 0:
            r_ = L1_W[0] * fg.gather(1, ci).abs().mean()
            if FWD[0]:
                RANK.append(r_)
        if "th" in P and not train and ACT["keep"] == 1.0:
            ACTIVE.append(float((zg.gather(1, ci) > 0).float().mean()))
        if ACT["keep"] < 1.0:  # CATS-style: keep top frac of selected by |f(gate)|
            kk, kb = max(1, int(ACT["keep"] * K)), args.keep_by
            zs = zg.gather(1, ci)
            if kb in ("absc", "union") and id(P) not in DN:
                DN[id(P)] = D.float().norm(dim=1)
            if kb == "absf":
                fgs = fg.gather(1, ci).abs()
            elif kb == "z":
                fgs = zs
            elif kb == "absa":
                fgs = a.gather(1, ci).abs()
            else:
                fgs = c.detach().abs() * DN[id(P)][ci]
            if kb == "union":  # candidates: top-m by z, by u.x, by -u.x (three MIPS), rerank by |c|*||d||
                us, m_ = up.gather(1, ci), max(1, int(kk * args.cand_mult / 3))
                cand = torch.zeros_like(zs, dtype=torch.bool)
                for v in (zs, us, -us):
                    cand.scatter_(1, torch.topk(v, m_, dim=-1).indices, True)
                fgs = torch.where(cand, fgs, torch.full_like(fgs, -1.0))
            if args.keep_mode == "thresh":  # one threshold per chunk (token-adaptive counts)
                fl = fgs.detach().flatten()
                thr = torch.kthvalue(fl, fl.numel() - kk * fgs.shape[0] + 1).values
            else:
                thr = torch.topk(fgs, kk, dim=-1).values[:, -1:]
            c = c * (fgs >= thr)
        if args.act_stats and not train:
            with torch.no_grad():
                if id(P) not in DN:
                    DN[id(P)] = D.float().norm(dim=1)
                cm = c.abs() * DN[id(P)][ci]
                st_ = STATS.setdefault(LAYER_OF[id(P)], [0.0, 0.0])
                st_[0] += float((cm * (g.gather(1, ci) < 0)).sum())
                st_[1] += float(cm.sum())
        c = c.to(torch.bfloat16)
        coef = torch.zeros(n, NK, device=x.device, dtype=torch.bfloat16).scatter(1, ci, c)
        o = coef @ D
        if "Da" in P:
            o = o + ((coef.float() @ P["Da"]) @ P["Db"]).to(o.dtype)
        if "dA" in P:
            t_ = torch.einsum("nei,eir->ner", coef.float().view(n, NE, INTER), P["dA"])
            o = o + torch.einsum("ner,erh->nh", t_, P["dB"]).to(o.dtype)
        if train and args.recon_w > 0:
            with torch.no_grad():
                w8 = (wexp[st:st + n] * (p[st:st + n] >= tv[st:st + n, -1:])).repeat_interleave(INTER, dim=1)
                tgt = ((w8 * a).to(torch.bfloat16) @ D).float()
            r_ = args.recon_w * ((o.float() - tgt).pow(2).sum(-1) / tgt.pow(2).sum(-1).clamp_min(1e-6)).mean()
            if FWD[0]:
                RANK.append(r_)
        outs.append(o)
    return torch.cat(outs, 0)


def rank_loss(P, rl, wexp, tv, g, a, xf, st, n, K, D):
    """BCE of (score - K-th score) vs oracle-M top-K labels over all NK neurons (inputs detached)."""
    with torch.no_grad():
        if id(P) not in DN:
            DN[id(P)] = D.float().norm(dim=1)
        wm = (wexp * (torch.softmax(rl, -1) >= tv[:, -1:]))[st:st + n].repeat_interleave(INTER, dim=1)
        imp = (wm * a).abs() * DN[id(P)]
        y = torch.zeros_like(imp).scatter_(1, torch.topk(imp, K, dim=-1).indices, 1.0)
    rl_d = xf[st:st + n].detach() @ P["wr"].T
    s = (rl_d.repeat_interleave(INTER, dim=1) + P["sg"] * g.detach() + P["b"]
         + (xf[st:st + n].detach() @ P["W2"].T) @ P["W1"].T)
    tau = torch.topk(s.detach(), K, dim=-1).values[:, -1:]
    pw = torch.tensor((NK - K) / K, device=s.device)
    return F.binary_cross_entropy_with_logits(s - tau, y, pos_weight=pw)


def make_fwd(mlp):
    def fwd(hidden_states):
        b, t, h = hidden_states.shape
        x = hidden_states.reshape(-1, h)
        sh = mlp.shared_expert(x) * torch.sigmoid(mlp.shared_expert_gate(x))
        if "C1" in mlp.P and not TEACHER[0]:
            sh = sh + (F.silu(x.float() @ mlp.P["C1"]) @ mlp.P["C2"]).to(sh.dtype)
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


def ce_chunk(h, t, m, ht=None):
    lg = norm_logits(h)
    loss = (F.cross_entropy(lg, t, reduction="none") * m).sum()
    if ht is not None:
        with torch.no_grad():
            lt = F.log_softmax(norm_logits(ht), -1)
        kl = F.kl_div(F.log_softmax(lg, -1), lt, log_target=True, reduction="none").sum(-1)
        loss = loss + args.kd * (kl * m).sum()
    return loss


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


def evaluate():
    if args.mode == "act":
        res = {}
        for kp in args.keep_eval.split(","):
            ACT["keep"] = float(kp)
            ACTIVE.clear()
            res[f"keep{kp}"] = evaluate_one()
            if ACTIVE:
                res[f"keep{kp}"]["active"] = float(np.mean(ACTIVE))
            print(f"  keep={kp} beta={ACT['beta']:.3g} {json.dumps(res[f'keep{kp}'])} t={time.time()-t0:.1f}s", flush=True)
        ACT["keep"] = 1.0
        return res
    cur, res = K_CUR[0], {}
    for k in K_EVAL:
        K_CUR[0] = k
        res[k] = evaluate_one()
        print(f"  K={k} {json.dumps(res[k])} t={time.time()-t0:.1f}s", flush=True)
    K_CUR[0] = cur
    return res


@torch.no_grad()
def evaluate_one():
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


if args.eval_only:
    out = {"args": {k: str(v) for k, v in vars(args).items()}}
    for cfg in (args.act_grid.split(",") if args.act_grid else ["1:1"]):
        ACT["beta"], ACT["keep"] = (float(v) for v in cfg.split(":"))
        print(f"== act {cfg}", flush=True)
        out[cfg] = evaluate()
        if STATS:
            out[cfg + "_neg_share"] = {l: v[0] / max(v[1], 1e-9) for l, v in sorted(STATS.items())}
            print("neg_share", json.dumps({l: round(v, 3) for l, v in out[cfg + "_neg_share"].items()}), flush=True)
            STATS.clear()
        args.res_file.write_text(json.dumps(out, indent=2))
    print("ALL DONE", flush=True)
    sys.exit(0)

if args.test_only:
    if args.mode == "act":
        ACT["keep"] = float(args.keep_sel)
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

assert not args.oracle, "--oracle is eval-only"
groups = [{"params": [P["wr"] for P in params], "lr": args.lr_router}]
if args.mode == "act":
    groups.append({"params": [P[k] for P in params for k in ("th", "sc")], "lr": args.lr})
    if args.comp:
        groups.append({"params": [P[k] for P in params for k in ("C1", "C2")], "lr": args.lr_lora})
    if args.lora_exp:
        groups.append({"params": [P[k] for P in params for k in ("gA", "gB", "uA", "uB", "dA", "dB")],
                       "lr": args.lr_lora})
    if args.lora_ffn:
        groups.append({"params": [P[k] for P in params for k in ("Ga", "Gb", "Ua", "Ub", "Da", "Db")],
                       "lr": args.lr_lora})
if args.mode == "neuron":
    groups.append({"params": [P[k] for P in params for k in ("sg", "b", "W1", "W2")],
                   "lr": args.lr})
opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.95))
base_lrs = [g["lr"] for g in groups]

history = []
ev = evaluate()
history.append({"step": 0, "K": ev})
print(f"step 0 t={time.time()-t0:.1f}s mem={torch.cuda.max_memory_allocated()/2**30:.1f}G", flush=True)
SEL = f"keep{args.keep_sel}" if args.mode == "act" else args.K
best = ev[SEL]["dev_score"]
K_end = int(0.6 * args.steps)
perm = []
for step in range(1, args.steps + 1):
    if not perm:
        perm = list(rng.permutation(train_ids))
    s = int(perm.pop())
    if args.mode == "act":
        ACT["keep"] = args.keep_train
        fr = min(1.0, step / args.anneal)
        bm = args.beta_max if args.beta_max != float("inf") else 1000.0
        ACT["beta"] = float("inf") if (fr == 1.0 and args.beta_max == float("inf")) else bm ** (fr * fr)  # slow early
        L1_W[0] = args.l1 * fr
    if args.K_sched == "cubic":
        K_CUR[0] = int(args.K + (4096 - args.K) * (1 - min(1.0, step / K_end)) ** 3)
    ids = torch.from_numpy(tokens[s:s + 1, :L].astype(np.int64)).cuda()
    tgt = ids[0, 1:]
    msk = torch.from_numpy(wts[s, 1:L].astype(np.float32)).cuda().gt(0).float()
    RANK.clear()
    RANK_ON[0] = args.rank_w > 0 and step <= args.rank_steps
    FWD[0] = True
    h = train_hidden(ids)[:-1]
    FWD[0] = False
    ht = None
    if args.kd > 0:
        TEACHER[0] = True
        with torch.no_grad():
            ht = train_hidden(ids)[:-1]
        TEACHER[0] = False
    loss = torch.zeros((), device="cuda")
    for st in range(0, h.shape[0], 512):
        loss = loss + checkpoint(ce_chunk, h[st:st + 512], tgt[st:st + 512], msk[st:st + 512],
                                 None if ht is None else ht[st:st + 512], use_reentrant=False)
    loss = loss / msk.sum().clamp_min(1.0)
    ce_val = float(loss)
    if RANK:  # each aux term is pre-weighted; average over (layer, chunk)
        aux = torch.stack(RANK)
        if step <= 2 or not torch.isfinite(aux).all():
            print(f"aux n={len(RANK)} nonfinite={int((~torch.isfinite(aux)).sum())} "
                  f"first_bad={int((~torch.isfinite(aux)).nonzero()[0]) if not torch.isfinite(aux).all() else -1} "
                  f"ce={ce_val:.4f}", flush=True)
        loss = loss + aux.sum() / (len(lm.layers) * -(-L // args.chunk))
        if step % 10 == 0:
            print(f"  ce={ce_val:.4f} aux={float(loss) - ce_val:.4f}", flush=True)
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
        print(f"step {step} K={K_CUR[0]} beta={ACT['beta']:.3g} loss={loss.item():.4f} gn={gn:.3e} t={time.time()-t0:.1f}s",
              flush=True)
    if step % args.eval_every == 0 or step == args.steps:
        ev = evaluate()
        history.append({"step": step, "loss": float(loss.item()), "K": ev})
        print(f"eval {step} done t={time.time()-t0:.1f}s", flush=True)
        save(f"step{step}")
        if ev[SEL]["dev_score"] > best:
            best = ev[SEL]["dev_score"]
            save("best")
    args.res_file.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                         "history": history}, indent=2))
print("ALL DONE", flush=True)
