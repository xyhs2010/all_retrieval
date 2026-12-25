"""Evaluate trained exam0 ffn_sm replacing layer39 routed FFN on sample0."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration

ROOT = Path("/root/all_retrieval")
sys.path.insert(0, str(ROOT / "exam/ivf_inference"))
import run as R

HIDDEN, INTER, TOPK, NK = 2048, 512, 8, 256 * 512
N_TOK = 1023
CACHE = ROOT / "exam/tune/cache_sample0_1024.npz"
W = ROOT / "data/softmax/exam0"


def summarize(r, soft):
    return {"mean": float(r.mean()), "median": float(np.median(r)),
            "top1": float((r < 1).mean()), "top10": float((r < 10).mean()),
            "top128": float((r < 128).mean()), "soft_mean": float(soft.mean())}


def eval_hidden(h, tokens, lm, lm_head):
    with torch.inference_mode():
        hn = lm.norm(h.to("cuda").to(torch.bfloat16))
        ranks = np.empty(N_TOK, dtype=np.int32)
        soft = np.empty(N_TOK, dtype=np.float32)
        for st in range(0, N_TOK, 128):
            en = min(st + 128, N_TOK)
            logits = lm_head(hn[st:en]).float()
            tgt = torch.from_numpy(tokens[st + 1:en + 1]).to("cuda").long()
            tl = logits.gather(1, tgt[:, None])
            ranks[st:en] = (logits > tl).sum(1).cpu().numpy()
            soft[st:en] = (tl.squeeze(1) - torch.logsumexp(logits, dim=-1)).cpu().numpy()
    return summarize(ranks, soft)


def main():
    d = np.load(CACHE)
    tokens = d["tokens"]
    h = torch.from_numpy(d["h"][:N_TOK]).to("cuda", torch.bfloat16)
    x = torch.from_numpy(d["x"][:N_TOK]).to("cuda", torch.bfloat16)
    z = torch.from_numpy(d["z"][:N_TOK]).to("cuda", torch.bfloat16)

    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(R.MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    torch.inference_mode().__enter__()
    lm = model.model.language_model
    lm_head = model.lm_head
    lm.norm.to("cuda")
    lm_head.to("cuda")
    layer = lm.layers[-1]
    layer.to("cuda")
    mlp = layer.mlp
    gu = mlp.experts.gate_up_proj.detach()
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    D = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    x = x.to("cuda")

    with torch.inference_mode():
        up_x = F.linear(x, U).float()
        shared = torch.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
        gate1 = torch.from_numpy(np.load(W / "gate1_proj.npy")).to("cuda")
        meta = json.loads((W / "meta.json").read_text())
        scale, scale1 = meta["scale"], meta["scale1"]
        w = torch.softmax(F.linear(x.float(), gate1) * scale, dim=-1)
        ffn_sm = scale1 * ((w * up_x) @ D.float())
        del gate1, w
        torch.cuda.empty_cache()

    results = {}
    variants = {
        "normal_z": z,
        "shared_only": h + shared,
        "ffn_sm": h + shared + ffn_sm.to(torch.bfloat16),
    }
    for name, hidden in variants.items():
        results[name] = eval_hidden(hidden, tokens, lm, lm_head)
        m = results[name]
        print(f"{name:12s}: top1={m['top1']:.4f} top10={m['top10']:.4f} "
              f"mean={m['mean']:8.1f} soft={m['soft_mean']:.4f}", flush=True)
    out = ROOT / "exam/softmax/results/exam0_eval.json"
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
