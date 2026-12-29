"""Capture normal prefill layer_inputs + full-attn KV + z for sample0 4096 tokens (exam4 sweep)."""
import time
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
OUT = DATA / "softmax/exam4/normal4096.npz"
HIDDEN = 2048
T = 4096


class RecKV:
    def __init__(self):
        self.k = self.v = None

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        self.k = key_states.detach().to(torch.float16).cpu().numpy()
        self.v = value_states.detach().to(torch.float16).cpu().numpy()
        return key_states, value_states


def main():
    t0 = time.time()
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
    tokens = np.load(DATA / "text/tokens.npy")[0, :T]
    ids = torch.from_numpy(tokens.astype(np.int64)).unsqueeze(0).to("cuda:0")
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

    layer_inputs = np.empty((40, T, HIDDEN), dtype=np.float16)
    kv = {}
    hidden = lm.embed_tokens(ids)
    for l in range(40):
        layer = layers[l]
        layer.to("cuda:0")
        layer_inputs[l] = hidden[0].to(torch.float16).cpu().numpy()
        rec = RecKV() if layer.block_type == "full_attention" else None
        mask = m_full if layer.block_type == "full_attention" else m_lin
        hidden = layer(hidden, position_embeddings=pe, attention_mask=mask,
                       position_ids=text_pos, cache=rec, use_cache=False)
        if rec is not None:
            kv[f"k{l}"] = rec.k
            kv[f"v{l}"] = rec.v
        layer.to("cpu")
        torch.cuda.empty_cache()
        if l % 5 == 0:
            print(f"layer {l} done {time.time()-t0:.1f}s", flush=True)
    z = hidden[0].float().cpu().numpy()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, tokens=tokens, layer_inputs=layer_inputs, z=z, **kv)
    print(f"saved {OUT} {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
