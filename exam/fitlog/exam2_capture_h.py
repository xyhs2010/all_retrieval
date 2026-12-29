"""Capture layer39 h_mid (residual after attention) for 32 samples -> data/fitlog/exam2/h39_mid32.npy."""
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
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, default=DATA / "text/tokens135.npy")
    ap.add_argument("--start", type=int, default=32)
    ap.add_argument("--end", type=int, default=135)
    ap.add_argument("--out", type=Path, default=DATA / "fitlog/exam2/h39_mid_extra103.npy")
    ap.add_argument("--x-out", type=Path, default=None)
    args = ap.parse_args()
    OUT = args.out
    NS = args.end - args.start
    t0 = time.time()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    torch.set_grad_enabled(False)
    lm = model.model.language_model
    lm.embed_tokens.to("cuda:0")
    tokens = np.load(args.tokens)
    ids_all = [torch.from_numpy(tokens[s].astype(np.int64)).unsqueeze(0).to("cuda:0")
               for s in range(args.start, args.end)]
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
        layer = lm.layers[l]
        layer.to("cuda:0")
        mask = m_full if layer.block_type == "full_attention" else m_lin
        if l == 39:
            arr = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.float16, shape=(NS, T, HIDDEN))
            xarr = None
            if args.x_out is not None:
                args.x_out.parent.mkdir(parents=True, exist_ok=True)
                xarr = np.lib.format.open_memmap(args.x_out, mode="w+", dtype=np.float16,
                                                 shape=(NS, T, HIDDEN))

            def hook(mod, inp, out):
                cap["h"] = inp[0].detach().to(torch.float16).cpu().numpy()[0]
                if xarr is not None:
                    cap["x"] = out.detach().to(torch.float16).cpu().numpy()[0]

            h = layer.post_attention_layernorm.register_forward_hook(hook)
        for s in range(NS):
            hidden[s] = layer(hidden[s], position_embeddings=pe, attention_mask=mask,
                              position_ids=text_pos, cache=None, use_cache=False)
            if l == 39:
                arr[s] = cap["h"]
                if xarr is not None:
                    xarr[s] = cap["x"]
        if l == 39:
            h.remove()
            arr.flush()
            del arr
            if xarr is not None:
                xarr.flush()
                del xarr
        layer.to("cpu")
        del layer
        torch.cuda.empty_cache()
        print(f"layer {l:02d} done total={time.time()-t0:.1f}s", flush=True)
    print(f"ALL DONE {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
