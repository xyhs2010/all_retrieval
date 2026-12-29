"""Capture layer38 h_in and normal final hidden z for a token range."""
import time
from pathlib import Path
import numpy as np
import torch
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval"); DATA = ROOT / "data"; MODEL = DATA / "model/Qwen3.5-35B-A3B"
OUT = DATA / "fitlog/exam4/cache"; HIDDEN, T = 2048, 4096

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, default=DATA / "text/tokens_more128.npy")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=128)
    ap.add_argument("--out-h", type=Path, default=OUT / "h_in38_more128.npy")
    ap.add_argument("--out-z", type=Path, default=OUT / "z39_more128.npy")
    args = ap.parse_args()
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval(); torch.set_grad_enabled(False)
    lm = model.model.language_model; lm.embed_tokens.to("cuda")
    tokens = np.load(args.tokens)
    ids_all = [torch.from_numpy(tokens[s].astype(np.int64)).unsqueeze(0).to("cuda") for s in range(args.start, args.end)]
    ns = args.end - args.start
    dummy = torch.zeros(1, T, HIDDEN, dtype=torch.bfloat16, device="cuda")
    full_pos = torch.arange(T, device="cuda").view(1, 1, -1).expand(4, 1, -1); text_pos = full_pos[0]
    pe = tuple(t.to("cuda") for t in lm.rotary_emb(dummy, full_pos[1:]))
    mk = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None, "cache": None,
          "position_ids": text_pos}
    m_full = create_causal_mask(**mk); m_lin = create_recurrent_attention_mask(**mk)
    if m_full is not None: m_full = m_full.to("cuda")
    if m_lin is not None: m_lin = m_lin.to("cuda")
    args.out_h.parent.mkdir(parents=True, exist_ok=True); args.out_z.parent.mkdir(parents=True, exist_ok=True)
    h_in = np.lib.format.open_memmap(args.out_h, mode="w+", dtype=np.float16, shape=(ns, T, HIDDEN))
    z_arr = np.lib.format.open_memmap(args.out_z, mode="w+", dtype=np.float16, shape=(ns, T, HIDDEN))
    hidden = [lm.embed_tokens(ids) for ids in ids_all]
    for l in range(40):
        layer = lm.layers[l]; layer.to("cuda")
        mask = m_full if layer.block_type == "full_attention" else m_lin
        for s in range(ns):
            if l == 38:
                h_in[s] = hidden[s][0].to(torch.float16).cpu().numpy()
            hidden[s] = layer(hidden[s], position_embeddings=pe, attention_mask=mask,
                              position_ids=text_pos, cache=None, use_cache=False)
            if l == 39:
                z_arr[s] = hidden[s][0].to(torch.float16).cpu().numpy()
        if l == 38: h_in.flush()
        layer.to("cpu"); del layer; torch.cuda.empty_cache()
        print(f"layer {l:02d} done total={time.time()-t0:.1f}s", flush=True)
    z_arr.flush(); print(f"ALL DONE {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
