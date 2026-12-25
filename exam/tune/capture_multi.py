"""Capture last-layer residual h and MLP input x for multiple samples (first 1024 tokens)."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
sys.path.insert(0, str(ROOT / "exam/ivf_inference"))
import run as R

SEQ = 1024
SAMPLES = [0, 1, 2, 3, 4, 5]
OUT = ROOT / "data/tune/cache_multi_6samples.npz"


def main():
    t0 = time.time()
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(R.MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    lm = model.model.language_model
    layers = lm.layers
    for l in range(R.N_GPU_LAYERS):
        layers[l].to("cuda:0")
    lm.embed_tokens.to("cuda:0")

    tokens_all = np.load(R.TOKENS)[SAMPLES, :SEQ]
    h_all = np.empty((len(SAMPLES), SEQ, R.HIDDEN), dtype=np.float32)
    x_all = np.empty_like(h_all)
    cap = {}

    def hook(mod, inp, out):
        cap["h"] = inp[0].detach().float().cpu().numpy()
        cap["x"] = out.detach().float().cpu().numpy()

    handle = layers[-1].post_attention_layernorm.register_forward_hook(hook)
    dummy = torch.zeros(1, SEQ, R.HIDDEN, dtype=torch.bfloat16, device="cuda:0")
    full_pos = torch.arange(SEQ, device="cuda:0").view(1, 1, -1).expand(4, 1, -1)
    text_pos = full_pos[0]
    pe = tuple(t.to("cuda:0") for t in lm.rotary_emb(dummy, full_pos[1:]))
    mask_kwargs = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
                   "cache": None, "position_ids": text_pos}
    masks = {
        "full_attention": create_causal_mask(**mask_kwargs),
        "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
    }
    masks = {k: (None if v is None else v.to("cpu")) for k, v in masks.items()}

    with torch.inference_mode():
        for si, s in enumerate(SAMPLES):
            t1 = time.time()
            ids = torch.from_numpy(tokens_all[si:si + 1]).long()
            hidden = lm.embed_tokens(ids.to("cuda:0"))
            pe_cache, pos_cache = {}, {}
            for l, layer in enumerate(layers):
                dev = "cuda:0" if l < R.N_GPU_LAYERS else "cpu"
                if dev not in pe_cache:
                    pe_cache[dev] = tuple(t.to(dev) for t in pe)
                    pos_cache[dev] = text_pos.to(dev)
                hidden = layer(hidden.to(dev), position_embeddings=pe_cache[dev],
                               attention_mask=masks[layer.block_type],
                               position_ids=pos_cache[dev], cache=None, use_cache=False)
            h_all[si] = cap["h"][0]
            x_all[si] = cap["x"][0]
            print(f"sample {s} done {time.time() - t1:.1f}s", flush=True)
    handle.remove()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, tokens=tokens_all, h=h_all, x=x_all)
    print("saved", OUT, f"total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
