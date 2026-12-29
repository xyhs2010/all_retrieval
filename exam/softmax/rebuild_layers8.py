"""Rebuild data/moe_as_ivf/layers/layer_XX.npy for samples 0..7 (8x4096x2048 fp16)."""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
OUT = DATA / "moe_as_ivf/layers"
HIDDEN, T, NS = 2048, 4096, 8


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    torch.set_grad_enabled(False)
    lm = model.model.language_model
    lm.embed_tokens.to("cuda:0")
    layers = lm.layers
    tokens = np.load(DATA / "text/tokens.npy")  # (32, 4096)
    ids_all = [torch.from_numpy(tokens[s].astype(np.int64)).unsqueeze(0).to("cuda:0") for s in range(NS)]

    dummy = torch.zeros(1, T, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
    full_pos = torch.arange(T, device="cuda:0").view(1, 1, -1).expand(4, 1, -1)
    text_pos = full_pos[0]
    pe = tuple(t.to("cuda:0") for t in lm.rotary_emb(dummy, full_pos[1:]))
    mask_kwargs = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
                   "cache": None, "position_ids": text_pos}
    m_full = create_causal_mask(**mask_kwargs)
    m_lin = create_recurrent_attention_mask(**mask_kwargs)
    if m_full is not None:
        m_full = m_full.to("cuda:0")
    if m_lin is not None:
        m_lin = m_lin.to("cuda:0")

    hidden = [lm.embed_tokens(ids) for ids in ids_all]
    cap = {}

    for l in range(40):
        tl = time.time()
        layer = layers[l]
        layer.to("cuda:0")
        mask = m_full if layer.block_type == "full_attention" else m_lin
        path = OUT / f"layer_{l:02d}.npy"
        arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(NS, T, HIDDEN))

        def hook(mod, inp, out):
            cap["x"] = out.detach().to(torch.float16).cpu().numpy()[0]

        h = layer.post_attention_layernorm.register_forward_hook(hook)
        for s in range(NS):
            hidden[s] = layer(hidden[s], position_embeddings=pe, attention_mask=mask,
                              position_ids=text_pos, cache=None, use_cache=False)
            arr[s] = cap["x"]
        h.remove()
        arr.flush()
        del arr
        layer.to("cpu")
        torch.cuda.empty_cache()
        print(f"layer {l:02d} done {time.time()-tl:.1f}s total={time.time()-t0:.1f}s", flush=True)
    print(f"ALL DONE {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
