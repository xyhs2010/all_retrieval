"""Capture normal hidden inputs entering each layer for samples 0..7 (for grad exam1 backward)."""
import time
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
OUT = ROOT / "exam/grad/hidden_in8.npy"
HIDDEN, T, NS = 2048, 4096, 8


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
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    torch.set_grad_enabled(False)
    lm = model.model.language_model
    lm.embed_tokens.to("cuda:0")
    layers = lm.layers
    tokens = np.load(DATA / "text/tokens.npy")[:NS, :T]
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
    out = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.float16, shape=(40, NS, T, HIDDEN))
    for l in range(40):
        layer = layers[l]
        layer.to("cuda:0")
        for s in range(NS):
            out[l, s] = hidden[s][0].to(torch.float16).cpu().numpy()
        is_full = layer.block_type == "full_attention"
        for s in range(NS):
            rec = RecKV() if is_full else None
            hidden[s] = layer(hidden[s], position_embeddings=pe,
                              attention_mask=(m_full if is_full else m_lin),
                              position_ids=text_pos, cache=rec, use_cache=False)
        layer.to("cpu")
        torch.cuda.empty_cache()
        if l % 5 == 0:
            print(f"layer {l} done {time.time()-t0:.1f}s", flush=True)
    out.flush()
    print(f"DONE {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
