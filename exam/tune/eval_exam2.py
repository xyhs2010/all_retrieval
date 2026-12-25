"""Evaluate exam2 replacement ffn_sparse + fitted diff on sample0 (last layer)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
sys.path.insert(0, str(ROOT / "exam/ivf_inference"))
import run as R

HIDDEN, INTER, TOPK, NK = 2048, 512, 8, 256 * 512
N_TOK = 1023
SPARSE_K = int(round(NK * 0.01))
KS = (1, 10, 128, 1000)
CACHE = ROOT / "exam/tune/cache_sample0_1024.npz"
WEIGHTS = ROOT / "data/tune/exam1/weights"
MODEL = Path("/root/autodl-tmp/data/model/Qwen3.5-35B-A3B")


def summarize(r, soft):
    out = {"mean": float(r.mean()), "median": float(np.median(r)),
           "top1": float((r < 1).mean()), "soft_mean": float(soft.mean())}
    for k in KS:
        out[f"top{k}"] = float((r < k).mean())
    return out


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
    return summarize(ranks, soft), ranks


def main():
    d = np.load(CACHE)
    tokens = d["tokens"]
    h = torch.from_numpy(d["h"][:N_TOK]).to(torch.bfloat16)
    x = torch.from_numpy(d["x"][:N_TOK]).to(torch.bfloat16)
    z = torch.from_numpy(d["z"][:N_TOK]).to(torch.bfloat16)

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
    h, x, z = h.to("cuda"), x.to("cuda"), z.to("cuda")
    mlp = layer.mlp
    gu = mlp.experts.gate_up_proj.detach()
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    dw = mlp.experts.down_proj.detach()
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    n = N_TOK
    gate_x = F.linear(x, G)
    up_x = F.linear(x, U)
    act = F.silu(gate_x) * up_x
    probs = torch.softmax(F.linear(x, mlp.gate.weight).float(), dim=-1)
    tw, ti = torch.topk(probs, TOPK, dim=-1)
    tw = tw / tw.sum(-1, keepdim=True)
    w_norm = torch.zeros(n, 256, dtype=act.dtype, device="cuda")
    w_norm.scatter_(1, ti, tw.to(act.dtype))
    normal_routed = (act.view(n, 256, INTER) * w_norm[:, :, None]).reshape(n, NK) @ D

    p2 = probs.pow(2)
    p2 = p2 / p2.sum(-1, keepdim=True)
    imp = gate_x.view(n, 256, INTER).float() * p2[:, :, None]
    sel = torch.topk(imp.reshape(n, NK), SPARSE_K, dim=-1, largest=True, sorted=False).indices
    w_sparse = torch.zeros(n, NK, dtype=act.dtype, device="cuda")
    w_sparse.scatter_(1, sel, p2.gather(1, sel // INTER).to(act.dtype))
    sparse_routed = (act * w_sparse) @ D

    shared = torch.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    print("normal z vs rebuilt max diff:",
          float((z.float() - (h.float() + shared.float() + normal_routed.float())).abs().max()), flush=True)

    results = {}
    variants = {
        "normal_z": z,
        "shared_only": h + shared,
        "sparse_only": h + shared + sparse_routed,
    }
    for tag in ("all", "A", "B"):
        W = np.load(WEIGHTS / f"layer_39_{tag}_W.npy").astype(np.float32)
        b = np.load(WEIGHTS / f"layer_39_{tag}_b.npy").astype(np.float32)
        W = torch.from_numpy(W).to("cuda")
        b = torch.from_numpy(b).to("cuda")
        diff_hat = x.float() @ W + b
        variants[f"sparse+diff_{tag}"] = h + shared + sparse_routed + diff_hat.to(torch.bfloat16)

    for name, hidden in variants.items():
        summ, ranks = eval_hidden(hidden, tokens, lm, lm_head)
        results[name] = summ
        print(f"{name:18s}: top1={summ['top1']:.4f} mean={summ['mean']:8.1f} "
              f"med={summ['median']:.0f} top128={summ['top128']:.4f} "
              f"soft={summ['soft_mean']:.4f}", flush=True)
    out = ROOT / "exam/tune/results/exam2_layer39.json"
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
