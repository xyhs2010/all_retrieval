"""Capture layer38 input h_in / FFN input x38 and normal final hidden z for 32 samples + val8 h_in."""
import time
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
OUT = DATA / "fitlog/exam4/cache"
HIDDEN, T = 2048, 4096


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    torch.set_grad_enabled(False)
    lm = model.model.language_model
    lm.embed_tokens.to("cuda:0")
    tok_main = np.load(DATA / "text/tokens.npy")[:32]
    tok_val = np.load(DATA / "text/tokens_val8.npy")
    ids_main = [torch.from_numpy(tok_main[s].astype(np.int64)).unsqueeze(0).to("cuda:0")
                for s in range(32)]
    ids_val = [torch.from_numpy(tok_val[s].astype(np.int64)).unsqueeze(0).to("cuda:0")
               for s in range(len(tok_val))]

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

    h_in_main = np.lib.format.open_memmap(OUT / "h_in38_main.npy", mode="w+", dtype=np.float16,
                                          shape=(32, T, HIDDEN))
    x38_main = np.lib.format.open_memmap(OUT / "x38_main.npy", mode="w+", dtype=np.float16,
                                         shape=(32, T, HIDDEN))
    z_main = np.lib.format.open_memmap(OUT / "z39_main.npy", mode="w+", dtype=np.float16,
                                       shape=(32, T, HIDDEN))
    h_in_val = np.lib.format.open_memmap(OUT / "h_in38_val8.npy", mode="w+", dtype=np.float16,
                                         shape=(len(tok_val), T, HIDDEN))

    hidden_m = [lm.embed_tokens(ids) for ids in ids_main]
    hidden_v = [lm.embed_tokens(ids) for ids in ids_val]
    cap = {}
    for l in range(40):
        layer = lm.layers[l]
        layer.to("cuda:0")
        mask = m_full if layer.block_type == "full_attention" else m_lin
        if l == 38:
            def hook(mod, inp, out):
                cap["x"] = out.detach().to(torch.float16).cpu().numpy()[0]
            h = layer.post_attention_layernorm.register_forward_hook(hook)
        for s in range(32):
            if l == 38:
                h_in_main[s] = hidden_m[s][0].to(torch.float16).cpu().numpy()
            hidden_m[s] = layer(hidden_m[s], position_embeddings=pe, attention_mask=mask,
                                position_ids=text_pos, cache=None, use_cache=False)
            if l == 38:
                x38_main[s] = cap["x"]
            if l == 39:
                z_main[s] = hidden_m[s][0].to(torch.float16).cpu().numpy()
        for s in range(len(ids_val)):
            if l == 38:
                h_in_val[s] = hidden_v[s][0].to(torch.float16).cpu().numpy()
            hidden_v[s] = layer(hidden_v[s], position_embeddings=pe, attention_mask=mask,
                                position_ids=text_pos, cache=None, use_cache=False)
        if l == 38:
            h.remove()
            x38_main.flush()
        layer.to("cpu")
        del layer
        torch.cuda.empty_cache()
        print(f"layer {l:02d} done total={time.time()-t0:.1f}s", flush=True)
    for a in (h_in_main, h_in_val, z_main):
        a.flush()
    print(f"ALL DONE {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
