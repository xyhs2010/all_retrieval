"""Quick timing/result probe for tune exam0: replace last layer FFN, full-vocab gt rank."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration

ROOT = Path("/root/all_retrieval")
sys.path.insert(0, str(ROOT / "exam/ivf_inference"))
sys.path.insert(0, str(ROOT / "exam/lm_linear"))
import run as R
import build
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

N_TOK = 1023
NK = 256 * 512
VOCAB = 248320
KS = (1, 10, 128, 1000)


def gt_ranks(hidden, tokens, lm, lm_head):
    with torch.inference_mode():
        hn = lm.norm(hidden.to("cuda:0"))
        ranks = np.empty(N_TOK, dtype=np.int32)
        for st in range(0, N_TOK, 128):
            en = min(st + 128, N_TOK)
            logits = lm_head(hn[st:en]).float()
            tgt = torch.from_numpy(tokens[st + 1:en + 1]).to("cuda:0").long()
            tl = logits.gather(1, tgt[:, None])
            ranks[st:en] = (logits > tl).sum(1).cpu().numpy()
    return ranks


def summarize(r):
    out = {"mean": float(r.mean()), "median": float(np.median(r)),
           "p90": float(np.percentile(r, 90)), "p99": float(np.percentile(r, 99))}
    for k in KS:
        out[f"top{k}"] = float((r < k).mean())
    return out


def main():
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(R.MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    torch.inference_mode().__enter__()
    cache = ROOT / "exam/tune/cache_sample0_1024.npz"
    t0 = time.time()
    if cache.exists():
        d = np.load(cache)
        tokens = d["tokens"]
        z = torch.from_numpy(d["z"]).to(torch.bfloat16)
        h = torch.from_numpy(d["h"]).to(torch.bfloat16)
        x = torch.from_numpy(d["x"]).to(torch.bfloat16)
        lm = model.model.language_model
        lm_head = model.lm_head
        layers = lm.layers
        lm.norm.to("cuda:0")
        lm_head.to("cuda:0")
        print(f"loaded cache in {time.time() - t0:.1f}s", flush=True)
    else:
        lm, lm_head, layers, z, h, x, tokens = build.forward_capture(model)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, tokens=tokens, z=z.float().numpy(), h=h.float().numpy(), x=x.float().numpy())
        print(f"normal prefill/capture: {time.time() - t0:.1f}s", flush=True)

    n = N_TOK
    z = z[:n].to("cuda:0")
    h = h[:n].to("cuda:0")
    x = x[:n].to("cuda:0")
    tokens = tokens[:n + 1]
    t0 = time.time()
    ranks = {"normal": gt_ranks(z, tokens, lm, lm_head)}
    t_rank = time.time() - t0
    print(f"rank one branch: {t_rank:.2f}s", flush=True)

    layer = layers[-1]
    t0 = time.time()
    layer.to("cuda:0")
    torch.cuda.synchronize()
    mlp = layer.mlp
    shared = torch.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
    ranks["shared"] = gt_ranks(h + shared, tokens, lm, lm_head)
    print(f"shared: {time.time() - t0:.2f}s", flush=True)

    t0 = time.time()
    gu = mlp.experts.gate_up_proj.detach()
    gate = gu[:, :R.INTER].reshape(NK, R.HIDDEN)
    up = gu[:, R.INTER:].reshape(NK, R.HIDDEN)
    down = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, R.HIDDEN).contiguous()
    probs = torch.softmax(F.linear(x, mlp.gate.weight), dtype=torch.float, dim=-1)
    print(f"weight prep+router: {time.time() - t0:.2f}s", flush=True)

    t0 = time.time()
    torch.cuda.synchronize(); t0 = time.time()
    a = F.linear(x, gate); torch.cuda.synchronize()
    t_gate = time.time() - t0
    t0 = time.time()
    b = F.linear(x, up); torch.cuda.synchronize()
    t_up = time.time() - t0
    t0 = time.time()
    base = F.silu(a) * b; torch.cuda.synchronize()
    del a, b
    t_act = time.time() - t0
    print(f"gate/up/act: {t_gate:.2f}/{t_up:.2f}/{t_act:.2f}s", flush=True)

    for name, p in (("dense_softmax", probs), ("dense_square", probs.pow(2).div(probs.pow(2).sum(-1, keepdim=True)))):
        t0 = time.time()
        t0 = time.time()
        zz = base.view(n, 256, 512) * p.to(base.dtype)[:, :, None]
        out = zz.reshape(n, NK) @ down
        torch.cuda.synchronize()
        t_dense = time.time() - t0
        t1 = time.time()
        ranks[name] = gt_ranks(h + out, tokens, lm, lm_head)
        print(f"{name}: dense_ffn={t_dense:.2f}s rank={time.time() - t1:.2f}s", flush=True)
        del zz, out

    res = {k: summarize(v) for k, v in ranks.items()}
    print(json.dumps(res, indent=2), flush=True)
    out_path = ROOT / "exam/tune/results"
    out_path.mkdir(parents=True, exist_ok=True)
    np.savez(out_path / "k1_ranks.npz", **ranks)
    (out_path / "k1_metrics.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
