"""Check whether normal-inference top-N logits contain the ground-truth next token."""
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

sys.path.insert(0, str(Path(__file__).parent.parent / "ivf_inference"))
import run as R

SEQ_LEN = 1024
CHUNK = 128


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

    tokens = np.load(R.TOKENS)[0, :SEQ_LEN]
    ids = torch.from_numpy(tokens).long().unsqueeze(0)
    with torch.inference_mode():
        hidden = lm.embed_tokens(ids.to("cuda:0"))
        T = hidden.shape[1]
        full_pos = torch.arange(T, device="cuda:0").view(1, 1, -1).expand(4, 1, -1)
        text_pos = full_pos[0]
        pe_gpu = lm.rotary_emb(hidden, full_pos[1:])
        mask_kwargs = {"config": lm.config, "inputs_embeds": hidden, "attention_mask": None,
                       "cache": None, "position_ids": text_pos}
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
            hidden = layer(hidden.to(dev), position_embeddings=pe_cache[dev],
                           attention_mask=masks[layer.block_type],
                           position_ids=pos_cache[dev], cache=None, use_cache=False)
        hidden = lm.norm(hidden[0].to("cuda:0"))
        n = T - 1
        ranks = np.empty(n, dtype=np.int64)
        for st in range(0, n, CHUNK):
            en = min(st + CHUNK, n)
            logits = lm_head(hidden[st:en]).float()
            tgt = torch.from_numpy(tokens[st + 1:en + 1]).to("cuda:0").long()
            tgt_logit = logits.gather(1, tgt[:, None])
            ranks[st:en] = (logits > tgt_logit).sum(1).cpu().numpy()

    for k in (1, 5, 10, 32, 128, 512, 2048):
        print(f"top{k}_contains_gt={(ranks < k).mean():.4f}")
    print("ranks: mean", ranks.mean(), "median", np.median(ranks),
          "p25", np.percentile(ranks, 25), "p75", np.percentile(ranks, 75),
          "min", ranks.min(), "max", ranks.max())


if __name__ == "__main__":
    main()
