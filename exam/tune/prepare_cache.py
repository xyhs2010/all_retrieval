"""Normal prefill capture: per-layer hidden inputs + full-attention normal K/V."""
import json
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

SEQ_LEN = 1024
OUT = ROOT / "data/tune/cache_sample0_1024.npz"


class RecKV:
    def __init__(self):
        self.kv = None

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        self.kv = (key_states.detach().float().cpu().numpy(),
                   value_states.detach().float().cpu().numpy())
        return key_states, value_states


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
    lm_head = model.lm_head
    layers = lm.layers
    for l in range(R.N_GPU_LAYERS):
        layers[l].to("cuda:0")
    lm.embed_tokens.to("cuda:0")

    tokens = np.load(R.TOKENS)[0, :SEQ_LEN]
    ids = torch.from_numpy(tokens).long().unsqueeze(0)
    layer_inputs = np.empty((R.N_LAYERS, SEQ_LEN, R.HIDDEN), dtype=np.float32)
    kv_arrays = {}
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
            layer_inputs[l] = hidden.detach().float().cpu().numpy()
            if dev not in pe_cache:
                pe_cache[dev] = tuple(t.to(dev) for t in pe_gpu)
                pos_cache[dev] = text_pos.to(dev)
            rec = RecKV() if layer.block_type == "full_attention" else None
            hidden = layer(
                hidden.to(dev), position_embeddings=pe_cache[dev],
                attention_mask=masks[layer.block_type],
                position_ids=pos_cache[dev], cache=rec, use_cache=False,
            )
            if rec is not None:
                kv_arrays[f"k{l}"] = rec.kv[0]
                kv_arrays[f"v{l}"] = rec.kv[1]
        z = hidden[0].float().cpu().numpy()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, tokens=tokens, layer_inputs=layer_inputs, z=z, **kv_arrays)
    print("saved", OUT, f"in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
