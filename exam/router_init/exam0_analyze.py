"""How far does a trained exam0 checkpoint move the neuron selection away from normal?

Per layer on a few clean val samples (teacher-forced by the trained model itself):
  out8      : fraction of selected neurons outside the ORIGINAL router top-8 experts
  nexp      : mean number of distinct experts touched by the selected set
  overlap   : |S_trained ∩ S_normal| / K   (S_normal = original top-8 experts, K=4096)
  dp        : mean |p_trained - p_orig| summed over experts (router weight drift)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
HIDDEN, NE, INTER = 2048, 256, 512
NK = NE * INTER

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=Path, required=True)
ap.add_argument("--K", type=int, default=4096)
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--out", type=Path, default=None)
args = ap.parse_args()
torch.set_grad_enabled(False)

model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
    str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
del model.model.visual
model.eval()
lm = model.model.language_model
lm.to("cuda")
stats = {l: np.zeros(5) for l in range(40)}


def make_fwd(mlp, l, P):
    w0 = mlp.gate.weight.float()

    def fwd(hs):
        b, t, h = hs.shape
        x = hs.reshape(-1, h)
        xf = x.float()
        gu = mlp.experts.gate_up_proj.view(NE * 2 * INTER, HIDDEN)
        D = mlp.experts.down_proj.permute(0, 2, 1).reshape(NK, HIDDEN)
        rl = xf @ P["wr"].T
        p = torch.softmax(rl, -1)
        p0 = torch.softmax(xf @ w0.T, -1)
        e0 = torch.topk(p0, 8, -1).indices
        in8 = torch.zeros(x.shape[0], NE, device=x.device, dtype=torch.bool).scatter_(1, e0, True)
        wexp = p / torch.topk(p, 8, -1).values.sum(-1, keepdim=True)
        outs = []
        for st in range(0, x.shape[0], 512):
            xc, n = x[st:st + 512], min(512, x.shape[0] - st)
            gub = F.linear(xc, gu).float().view(n, NE, 2 * INTER)
            g = gub[..., :INTER].reshape(n, NK)
            a = (F.silu(gub[..., :INTER]) * gub[..., INTER:]).reshape(n, NK)
            score = rl[st:st + n].repeat_interleave(INTER, dim=1)
            if "sg" in P:
                score = score + P["sg"] * g + P["b"] + (xf[st:st + n] @ P["W2"].T) @ P["W1"].T
            ci = torch.topk(score, args.K, dim=-1, sorted=False).indices
            e = ci // INTER
            ine = in8[st:st + n].gather(1, e)
            touched = torch.zeros(n, NE, device=x.device).scatter_(1, e, 1.0).sum(-1)
            stats[l] += [float((~ine).float().mean(-1).sum()), float(touched.sum()),
                         float(ine.float().mean(-1).sum()),
                         float((p[st:st + n] - p0[st:st + n]).abs().sum(-1).sum()), n]
            w = wexp[st:st + n].repeat_interleave(INTER, dim=1).gather(1, ci)
            coef = torch.zeros(n, NK, device=x.device, dtype=torch.bfloat16).scatter(
                1, ci, (w * a.gather(1, ci)).to(torch.bfloat16))
            outs.append(coef @ D)
        sh = mlp.shared_expert(x) * torch.sigmoid(mlp.shared_expert_gate(x))
        return (sh + torch.cat(outs, 0)).reshape(b, t, h)
    return fwd


for l, layer in enumerate(lm.layers):
    P = {k: v.cuda().float() for k, v in torch.load(args.ckpt / f"layer_{l:02d}.pt").items()}
    layer.mlp.forward = make_fwd(layer.mlp, l, P)

import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "exam/fitlog"))
import eval_benchmark as eb  # noqa: E402

tok = np.load(DATA / "clean_pilot/tokens_val_small.npy")
picks = [0, 10, 15, 20][:args.n]  # books, wiki_en, wiki_zh, wikitext (skip qa)
pe, pos = eb.make_masks(lm, tok.shape[1])
for s in picks:
    h = lm.embed_tokens(torch.from_numpy(tok[s:s + 1].astype(np.int64)).cuda())
    for layer in lm.layers:
        h = layer(h, position_embeddings=pe, attention_mask=None, position_ids=pos,
                  cache=None, use_cache=False)
res = {}
for l, v in stats.items():
    n = v[4]
    res[l] = {"out8": v[0] / n, "nexp": v[1] / n, "overlap": v[2] / n, "dp": v[3] / n}
    print(f"layer {l:02d} out8={res[l]['out8']:.4f} nexp={res[l]['nexp']:.2f} "
          f"dp={res[l]['dp']:.4f}", flush=True)
m = {k: float(np.mean([r[k] for r in res.values()])) for k in ("out8", "nexp", "dp")}
print("MEAN", json.dumps(m), flush=True)
out = args.out or ROOT / f"exam/router_init/analyze_{args.ckpt.parent.name}_{args.ckpt.name}.json"
out.write_text(json.dumps({"mean": m, "layers": res}, indent=2))
