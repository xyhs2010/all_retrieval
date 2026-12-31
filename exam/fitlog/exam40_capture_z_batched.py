"""Capture teacher final hidden z for a token range with batched GPU-resident forward.

Compared with exam40_capture_z.py (layer-by-layer CPU/GPU transfer, one sample at
a time, ~2.0s/sample), this keeps the language model on GPU and runs batch=16:
~0.45s/sample on RTX PRO 6000 (96GB). Batch forward changes bf16 GEMM rounding
slightly (teacher logit KL ~0.004), which is negligible for KD/hidden_mse.

Usage:
  .venv/bin/python exam/fitlog/exam40_capture_z_batched.py \
      --tokens data/text/tokens5738.npy --start 738 --end 5738 \
      --out data/fitlog/exam40/z_more5000.npy
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
HIDDEN, T = 2048, 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, default=DATA / "text/tokens5738.npy")
    ap.add_argument("--start", type=int, default=738)
    ap.add_argument("--end", type=int, default=5738)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", type=Path, default=DATA / "fitlog/exam40/z_more5000.npy")
    args = ap.parse_args()
    if args.end <= args.start:
        raise ValueError("--end must be greater than --start")
    t0 = time.time()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    torch.set_grad_enabled(False)
    lm = model.model.language_model
    lm.to("cuda")
    tokens = np.load(args.tokens)
    ns = args.end - args.start
    dummy = torch.zeros(1, T, HIDDEN, dtype=torch.bfloat16, device="cuda")
    fp = torch.arange(T, device="cuda").view(1, 1, -1).expand(4, 1, -1)
    text_pos = fp[0]
    pe = tuple(t.to("cuda") for t in lm.rotary_emb(dummy, fp[1:]))
    mk = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
          "cache": None, "position_ids": text_pos}
    m_full = create_causal_mask(**mk)
    m_lin = create_recurrent_attention_mask(**mk)
    if m_full is not None:
        m_full = m_full.to("cuda")
    if m_lin is not None:
        m_lin = m_lin.to("cuda")
    out = np.lib.format.open_memmap(args.out, mode="w+", dtype=np.float16, shape=(ns, T, HIDDEN))
    print(f"init done t={time.time()-t0:.1f}s memG={torch.cuda.memory_allocated()/2**30:.1f}",
          flush=True)
    B = args.batch
    for cs in range(0, ns, B):
        ce = min(cs + B, ns)
        ids = torch.from_numpy(tokens[args.start + cs:args.start + ce].astype(np.int64)).to("cuda")
        h = lm.embed_tokens(ids)
        for layer in lm.layers:
            mask = m_full if layer.block_type == "full_attention" else m_lin
            h = layer(h, position_embeddings=pe, attention_mask=mask,
                      position_ids=text_pos, cache=None, use_cache=False)
        out[cs:ce] = h.to(torch.float16).cpu().numpy()
        if (cs // B) % 16 == 0 or ce == ns:
            out.flush()
            print(f"batch {cs}-{ce} t={time.time()-t0:.1f}s "
                  f"memG={torch.cuda.max_memory_allocated()/2**30:.1f}", flush=True)
    out.flush()
    print(f"ALL DONE {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
