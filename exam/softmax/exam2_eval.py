"""Evaluate exam2 ffn_sm_sparse / +diff downstream logits (layer39, sample0)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration

ROOT = Path("/root/all_retrieval")
sys.path.insert(0, str(ROOT / "exam/ivf_inference"))
sys.path.insert(0, str(ROOT / "exam/softmax"))
from exam0_eval import eval_hidden, HIDDEN, INTER, NK, N_TOK, CACHE
import run as R

W0 = ROOT / "data/softmax/exam0"
W2 = ROOT / "data/softmax/exam2"
SPARSE_K = int(round(NK * 0.01))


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
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    D = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()

    with torch.inference_mode():
        up_x = F.linear(x, U).float()
        shared = torch.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
        gate1 = torch.from_numpy(np.load(W0 / "gate1_proj.npy")).to("cuda")
        meta = json.loads((W0 / "meta.json").read_text())
        scale, scale1 = meta["scale"], meta["scale1"]
        logits = F.linear(x.float(), gate1)
        w = torch.softmax(logits * scale, dim=-1)
        dense = scale1 * ((w * up_x) @ D.float())
        vals, idx = torch.topk(logits, SPARSE_K, dim=-1)
        ws = torch.softmax(vals * scale, dim=-1)
        coef = torch.zeros_like(logits)
        coef.scatter_(1, idx, ws * scale1 * up_x.gather(1, idx))
        sparse = coef @ D.float()
        W = torch.from_numpy(np.load(W2 / "diff_W.npy").astype(np.float32)).to("cuda")
        b = torch.from_numpy(np.load(W2 / "diff_b.npy")).to("cuda")
        diff_hat = x.float() @ W + b
        del gate1, logits, w, coef
        torch.cuda.empty_cache()

    variants = {
        "normal_z": z,
        "shared_only": h + shared,
        "dense": h + shared + dense.to(torch.bfloat16),
        "sparse": h + shared + sparse.to(torch.bfloat16),
        "combine": h + shared + (sparse + diff_hat).to(torch.bfloat16),
    }
    results = {}
    for name, hidden in variants.items():
        m = eval_hidden(hidden, tokens, lm, lm_head)
        results[name] = m
        print(f"{name:12s}: top1={m['top1']:.4f} top10={m['top10']:.4f} "
              f"mean={m['mean']:8.1f} soft={m['soft_mean']:.4f}", flush=True)
    out = ROOT / "exam/softmax/results/exam2_eval.json"
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
