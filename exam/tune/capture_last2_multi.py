"""Capture layer38 post-attn residual/MLP input and layer39 normal attention KV for 6 samples."""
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
OUT = ROOT / "data/tune/cache_last2_6samples.npz"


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
    layers = lm.layers
    for l in range(R.N_GPU_LAYERS):
        layers[l].to("cuda:0")
    lm.embed_tokens.to("cuda:0")

    tokens_all = np.load(R.TOKENS)[SAMPLES, :SEQ]
    S = len(SAMPLES)
    h38 = np.empty((S, SEQ, R.HIDDEN), dtype=np.float32)
    x38 = np.empty_like(h38)
    k39 = np.empty((S, 1, 2, SEQ, 256), dtype=np.float32)
    v39 = np.empty_like(k39)
    cap = {}

    def hook(mod, inp, out):
        cap["h"] = inp[0].detach().float().cpu().numpy()
        cap["x"] = out.detach().float().cpu().numpy()

    handle = layers[38].post_attention_layernorm.register_forward_hook(hook)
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
            cap.clear()
            ids = torch.from_numpy(tokens_all[si:si + 1]).long()
            hidden = lm.embed_tokens(ids.to("cuda:0"))
            pe_cache, pos_cache = {}, {}
            for l, layer in enumerate(layers):
                dev = "cuda:0" if l < R.N_GPU_LAYERS else "cpu"
                if dev not in pe_cache:
                    pe_cache[dev] = tuple(t.to(dev) for t in pe)
                    pos_cache[dev] = text_pos.to(dev)
                rec = RecKV() if l == 39 else None
                hidden = layer(hidden.to(dev), position_embeddings=pe_cache[dev],
                               attention_mask=masks[layer.block_type],
                               position_ids=pos_cache[dev], cache=rec, use_cache=False)
                if rec is not None:
                    k39[si] = rec.kv[0]
                    v39[si] = rec.kv[1]
            h38[si] = cap["h"][0]
            x38[si] = cap["x"][0]
            print(f"sample {s} done {time.time() - t1:.1f}s", flush=True)
    handle.remove()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, tokens=tokens_all, h38=h38, x38=x38, k39=k39, v39=v39)
    print("saved", OUT, f"total {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
