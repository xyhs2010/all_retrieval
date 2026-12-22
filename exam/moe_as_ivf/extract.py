"""Prefill 32x4096 texts and save each layer's FFN input (post_attention_layernorm output)
plus actual router top-8 indices."""
import argparse
import gc
import time
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
OUT = DATA / "moe_as_ivf/layers"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
N_LAYERS, HIDDEN, TOPK = 40, 2048, 8
N_GPU_LAYERS = 11


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="first sample, first 128 tokens, no save")
    ap.add_argument("--limit", type=int, default=0, help="only first N samples")
    args = ap.parse_args()

    tokens = np.load(DATA / "text/tokens.npy")
    n_samples, seq_len = tokens.shape
    if args.smoke:
        tokens, n_samples, seq_len = tokens[:1, :128], 1, 128
    elif args.limit:
        tokens, n_samples, seq_len = tokens[:args.limit], args.limit, tokens.shape[1]

    print("loading model...", flush=True)
    t0 = time.time()
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.lm_head, model.model.visual
    gc.collect()
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    lm = model.model.language_model
    for l in range(N_GPU_LAYERS):
        lm.layers[l].to("cuda:0")
    lm.embed_tokens.to("cuda:0")
    print(f"loaded in {time.time() - t0:.1f}s", flush=True)

    captured = [None] * N_LAYERS
    router_idx = [None] * N_LAYERS

    def make_hook(l):
        def hook(mod, inp, out):
            captured[l] = out.detach().to(torch.float16).cpu()
        return hook

    def make_router_hook(l):
        def hook(mod, inp, out):
            router_idx[l] = out[2].detach().cpu()
        return hook

    for l in range(N_LAYERS):
        lm.layers[l].post_attention_layernorm.register_forward_hook(make_hook(l))
        lm.layers[l].mlp.gate.register_forward_hook(make_router_hook(l))

    def run(ids_np):
        ids = torch.from_numpy(ids_np).long().unsqueeze(0)
        with torch.inference_mode():
            hidden = lm.embed_tokens(ids.to("cuda:0"))
            T = hidden.shape[1]
            full_pos = torch.arange(T, device="cuda:0").view(1, 1, -1).expand(4, 1, -1)
            text_pos = full_pos[0]
            pe_gpu = lm.rotary_emb(hidden, full_pos[1:])
            mask_kwargs = {
                "config": lm.config, "inputs_embeds": hidden, "attention_mask": None,
                "cache": None, "position_ids": text_pos,
            }
            masks = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
            masks = {k: (None if v is None else v.to("cpu")) for k, v in masks.items()}
            pe_cache, pos_cache = {}, {}
            for l, layer in enumerate(lm.layers):
                dev = "cuda:0" if l < N_GPU_LAYERS else "cpu"
                if dev not in pe_cache:
                    pe_cache[dev] = tuple(t.to(dev) for t in pe_gpu)
                    pos_cache[dev] = text_pos.to(dev)
                hidden = layer(
                    hidden.to(dev), position_embeddings=pe_cache[dev],
                    attention_mask=masks[layer.block_type],
                    position_ids=pos_cache[dev], cache=None, use_cache=False,
                )
        return hidden

    if args.smoke:
        t = time.time()
        run(tokens[0])
        print(f"smoke forward {seq_len} tokens: {time.time() - t:.1f}s")
        for l in range(N_LAYERS):
            x = captured[l]
            assert x is not None and x.shape == (1, seq_len, HIDDEN), (l, None if x is None else x.shape)
            assert torch.isfinite(x).all(), f"layer {l} non-finite"
        for l in [0, 1, 3, 20, 39]:
            w = lm.layers[l].mlp.gate.weight.detach()
            x = captured[l].to(torch.bfloat16).reshape(-1, HIDDEN).to(w.device)
            re = torch.nn.functional.linear(x, w).topk(TOPK, dim=-1).indices.cpu()
            actual = router_idx[l].view(-1, TOPK)
            pos_match = (re == actual).float().mean().item()
            set_match = (re.sort(-1).values == actual.sort(-1).values).all(-1).float().mean().item()
            print(f"layer {l} router recompute (bf16): pos_match={pos_match:.4f} set_match={set_match:.4f}")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    xs = [np.lib.format.open_memmap(OUT / f"layer_{l:02d}.npy", mode="w+", dtype=np.float16,
                                    shape=(n_samples, seq_len, HIDDEN)) for l in range(N_LAYERS)]
    rs = [np.lib.format.open_memmap(OUT / f"router_topk_{l:02d}.npy", mode="w+", dtype=np.int16,
                                    shape=(n_samples, seq_len, TOPK)) for l in range(N_LAYERS)]
    for s in range(n_samples):
        t = time.time()
        run(tokens[s])
        with torch.no_grad():
            for l in range(N_LAYERS):
                xs[l][s] = captured[l][0].numpy()
                rs[l][s] = router_idx[l].numpy()
                captured[l] = router_idx[l] = None
        print(f"sample {s + 1}/{n_samples} done in {time.time() - t:.1f}s", flush=True)
    for a in xs + rs:
        a.flush()
        del a
    print("saved", OUT)


if __name__ == "__main__":
    main()
