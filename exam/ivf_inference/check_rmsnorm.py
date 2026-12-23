"""Compare vocabulary logit rankings with and without the final RMSNorm (normal model, sample0)."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

sys.path.insert(0, str(Path(__file__).parent))
import run as R

SEQ_LEN = 1024
CHUNK = 128
SAMPLE = 0


def main():
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(R.MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    lm = model.model.language_model
    lm_head = model.lm_head
    layers = lm.layers
    R.to_gpu(lm, lm_head, layers)

    tokens = np.load(R.TOKENS)[SAMPLE, :SEQ_LEN]
    ids = torch.from_numpy(tokens).long().unsqueeze(0)
    with torch.inference_mode():
        hidden = lm.embed_tokens(ids.to("cuda:0"))
        T = hidden.shape[1]
        full_pos = torch.arange(T, device="cuda:0").view(1, 1, -1).expand(4, 1, -1)
        text_pos = full_pos[0]
        pe_gpu = lm.rotary_emb(hidden, full_pos[1:])
        mask_kwargs = {
            "config": lm.config, "inputs_embeds": hidden, "attention_mask": None,
            "cache": None, "position_ids": text_pos,
        }
        masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        masks = {k: (None if v is None else v.to("cpu")) for k, v in masks.items()}
        pe_cache, pos_cache = {}, {}
        for l, layer in enumerate(layers):
            dev = "cuda:0" if l < R.N_GPU_LAYERS else "cpu"
            if dev not in pe_cache:
                pe_cache[dev] = tuple(t.to(dev) for t in pe_gpu)
                pos_cache[dev] = text_pos.to(dev)
            hidden = layer(
                hidden.to(dev), position_embeddings=pe_cache[dev],
                attention_mask=masks[layer.block_type],
                position_ids=pos_cache[dev], cache=None, use_cache=False,
            )
        hidden = hidden[0].to("cuda:0")
        print("hidden rms", hidden.float().pow(2).mean(-1).sqrt().mean().item(), flush=True)
        print("gamma mean/min/max",
              (1 + lm.norm.weight).float().mean().item(),
              (1 + lm.norm.weight).float().min().item(),
              (1 + lm.norm.weight).float().max().item(), flush=True)

        n = T - 1
        ks = (1, 5, 10, 50, 100, 1000)
        gamma = (1.0 + lm.norm.weight).float()
        top_hits = {k: 0 for k in ks}
        top_hits_g = {k: 0 for k in ks}
        argmax_match = 0
        argmax_match_g = 0
        cos_sum = 0.0
        cos_sum_g = 0.0
        pearson_rows = []
        for st in range(0, n, CHUNK):
            en = min(st + CHUNK, n)
            h = hidden[st:en]
            logits_no = lm_head(h).float()
            logits_yes = lm_head(lm.norm(h)).float()
            logits_g = lm_head((h.float() * gamma).to(h.dtype)).float()
            argmax_match += (logits_no.argmax(-1) == logits_yes.argmax(-1)).sum().item()
            argmax_match_g += (logits_g.argmax(-1) == logits_yes.argmax(-1)).sum().item()
            for k in ks:
                b = logits_yes.topk(k, dim=-1).indices
                for name, lg, hits_d in (("no", logits_no, top_hits), ("g", logits_g, top_hits_g)):
                    a = lg.topk(k, dim=-1).indices
                    hits = (a[:, :, None] == b[:, None, :]).any(-1).sum(-1)
                    hits_d[k] += hits.sum().item()
            x = logits_no - logits_no.mean(-1, keepdim=True)
            y = logits_yes - logits_yes.mean(-1, keepdim=True)
            cos_sum += F.cosine_similarity(x, y, dim=-1).sum().item()
            xg = logits_g - logits_g.mean(-1, keepdim=True)
            cos_sum_g += F.cosine_similarity(xg, y, dim=-1).sum().item()
            for i in [0, en - st - 1]:
                pass
        print(f"positions={n} argmax_match={argmax_match / n:.4f}", flush=True)
        for k in ks:
            print(f"top{k}_overlap={top_hits[k] / (n * k):.4f}", flush=True)
        print(f"pearson_centered={cos_sum / n:.6f}", flush=True)
        print(f"gamma_only argmax_match={argmax_match_g / n:.4f} pearson_centered={cos_sum_g / n:.6f}", flush=True)
        for k in ks:
            print(f"gamma_only top{k}_overlap={top_hits_g[k] / (n * k):.4f}", flush=True)

        # Spearman on 32 evenly spaced positions
        pos = np.linspace(0, n - 1, 32).astype(int)
        sp = []
        for p in pos:
            a = lm_head(hidden[p:p + 1]).float()[0]
            b = lm_head(lm.norm(hidden[p:p + 1])).float()[0]
            ra = torch.argsort(torch.argsort(a))
            rb = torch.argsort(torch.argsort(b))
            ra = ra.float() - ra.float().mean()
            rb = rb.float() - rb.float().mean()
            sp.append((ra * rb).sum().item() / (ra.norm() * rb.norm()).item())
        print(f"spearman_32_positions_mean={np.mean(sp):.4f} min={np.min(sp):.4f} max={np.max(sp):.4f}", flush=True)


if __name__ == "__main__":
    main()
