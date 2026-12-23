"""IVF FFN inference: replace each layer's MoE FFN with clustered gate/up/down blocks."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
TOKENS = DATA / "text/tokens.npy"
CLUSTERS = ROOT / "exam/ivf_inference/results/clusters"
OUT_ROOT = ROOT / "exam/ivf_inference/results"

N_LAYERS, N_SAMPLES, HIDDEN, INTER, TOPK, K = 40, 32, 2048, 512, 8, 256
N_GPU_LAYERS = 10
LOGIT_CHUNK = 256
BRANCHES = ["normal", "sqrt", "ratio", "pow03"]
SCALE_MODES = {"sqrt": 1, "ratio": 2, "pow03": 3, "shared": 0}


class IVFMoeBlock(nn.Module):
    def __init__(self, shared_expert, shared_expert_gate, gate, up, down, centers, offsets, sizes):
        super().__init__()
        self.shared_expert = shared_expert
        self.shared_expert_gate = shared_expert_gate
        self.register_buffer("gate", gate)
        self.register_buffer("up", up)
        self.register_buffer("down", down)
        self.register_buffer("centers", centers)
        self.register_buffer("sizes", sizes)
        self.offsets = [int(x) for x in offsets]
        self.scale_mode = 1

    def forward(self, hidden_states):
        B, T, H = hidden_states.shape
        x = hidden_states.reshape(-1, H)
        shared = self.shared_expert(x)
        shared = torch.sigmoid(self.shared_expert_gate(x)) * shared
        if self.scale_mode == 0:
            return shared.reshape(B, T, H)

        scores = F.linear(x.float(), self.centers)
        top = torch.topk(scores, TOPK, dim=-1).indices
        flat = top.reshape(-1)
        sorted_c, perm = torch.sort(flat)
        tok_ids = torch.arange(x.shape[0], device=x.device).repeat_interleave(TOPK)
        sorted_tok = tok_ids[perm]
        counts = torch.bincount(sorted_c, minlength=K)
        toff = [0] + counts.cumsum(0).tolist()

        y = torch.zeros((x.shape[0], H), dtype=torch.float32, device=x.device)
        off = self.offsets
        for c in range(K):
            a, b = toff[c], toff[c + 1]
            if a == b:
                continue
            toks = sorted_tok[a:b]
            xc = x.index_select(0, toks)
            wa, wb = off[c], off[c + 1]
            g = F.linear(xc, self.gate[wa:wb])
            u = F.linear(xc, self.up[wa:wb])
            yc = F.linear(F.silu(g) * u, self.down[wa:wb].T)
            y.index_add_(0, toks, yc.float())

        lens = self.sizes[top].sum(dim=1).float()
        if self.scale_mode == 1:
            scale = torch.sqrt(512.0 / lens)
        elif self.scale_mode == 2:
            scale = 512.0 / lens
        else:
            scale = (512.0 ** 0.5) / (lens ** 0.3)
        y = (y * scale.unsqueeze(1)).to(x.dtype) + shared
        return y.reshape(B, T, H)


def convert_model(layers, only_last=False):
    for l, layer in enumerate(layers):
        if only_last and l != N_LAYERS - 1:
            continue
        labels = np.load(CLUSTERS / f"layer_{l:02d}_labels.npy")
        idx = np.load(CLUSTERS / f"layer_{l:02d}_idx.npy")
        centers = np.load(CLUSTERS / f"layer_{l:02d}_centers.npy")
        sizes = np.bincount(labels, minlength=K)
        offsets = np.concatenate([[0], np.cumsum(sizes)])
        order = torch.from_numpy(idx[np.argsort(labels, kind="stable")].astype(np.int64))

        old = layer.mlp
        gu = old.experts.gate_up_proj.detach()
        gate = gu[:, :INTER].reshape(-1, HIDDEN).index_select(0, order).contiguous()
        up = gu[:, INTER:].reshape(-1, HIDDEN).index_select(0, order).contiguous()
        del gu
        dw = old.experts.down_proj.detach()
        down = dw.permute(0, 2, 1).reshape(-1, HIDDEN).index_select(0, order).contiguous()
        del dw
        block = IVFMoeBlock(
            old.shared_expert, old.shared_expert_gate, gate, up, down,
            torch.from_numpy(np.ascontiguousarray(centers)),
            offsets, torch.from_numpy(sizes.astype(np.int64)),
        )
        layer.mlp = block
        del old
        print(f"converted layer {l:02d}: neurons={int(len(order))} "
              f"size min/max={int(sizes.min())}/{int(sizes.max())}", flush=True)


def soft_logits(hidden, tokens, lm_head):
    """hidden: (1, T, H) on GPU; returns log-softmax of tokens[1:] at positions 0..T-2."""
    L = tokens.shape[0] - 1
    out = np.empty(L, dtype=np.float32)
    dev = hidden.device
    for st in range(0, L, LOGIT_CHUNK):
        en = min(st + LOGIT_CHUNK, L)
        logits = lm_head(hidden[0, st:en])
        lse = torch.logsumexp(logits.float(), dim=-1)
        tgt = torch.from_numpy(tokens[st + 1:en + 1]).to(dev).long()
        out[st:en] = (logits.gather(1, tgt[:, None]).squeeze(1).float() - lse).cpu().numpy()
    return out


def forward_sample(lm, lm_head, layers, ids_np):
    ids = torch.from_numpy(np.asarray(ids_np)).long().unsqueeze(0)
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
        for l, layer in enumerate(layers):
            dev = "cuda:0" if l < N_GPU_LAYERS else "cpu"
            if dev not in pe_cache:
                pe_cache[dev] = tuple(t.to(dev) for t in pe_gpu)
                pos_cache[dev] = text_pos.to(dev)
            hidden = layer(
                hidden.to(dev), position_embeddings=pe_cache[dev],
                attention_mask=masks[layer.block_type],
                position_ids=pos_cache[dev], cache=None, use_cache=False,
            )
        hidden = lm.norm(hidden.to("cuda:0"))
        return soft_logits(hidden, ids_np, lm_head)


def to_gpu(lm, lm_head, layers):
    for l in range(N_GPU_LAYERS):
        layers[l].to("cuda:0")
    lm.embed_tokens.to("cuda:0")
    lm.norm.to("cuda:0")
    lm_head.to("cuda:0")


def layers_to_cpu(layers):
    for l in range(N_GPU_LAYERS):
        layers[l].to("cpu")
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=N_SAMPLES)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--branches", nargs="*", default=BRANCHES)
    ap.add_argument("--only-last-layer", action="store_true")
    ap.add_argument("--out-name", default="")
    args = ap.parse_args()

    out_dir = OUT_ROOT / (args.out_name or f"seq_{args.seq_len}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens = np.load(TOKENS)[:args.samples, :args.seq_len]
    n = tokens.shape[0]

    existing = {}
    todo = {}
    for br in args.branches:
        path = out_dir / f"{br}.npy"
        if path.exists():
            old = np.load(path)
            if old.shape == (n, args.seq_len - 1):
                arr = old
            else:
                assert old.shape[1] == args.seq_len - 1 and old.shape[0] <= n, (path, old.shape)
                arr = np.full((n, args.seq_len - 1), np.nan, dtype=np.float32)
                arr[:old.shape[0]] = old
                np.save(path, arr)
        else:
            arr = np.full((n, args.seq_len - 1), np.nan, dtype=np.float32)
            np.save(path, arr)
        existing[br] = path
        todo[br] = [i for i in range(n) if not np.isfinite(arr[i]).all()]
        print(f"branch {br}: {n - len(todo[br])}/{n} done", flush=True)

    if all(len(v) == 0 for v in todo.values()):
        print("all done")
        return

    print("loading model...", flush=True)
    t0 = time.time()
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    lm = model.model.language_model
    lm_head = model.lm_head
    layers = lm.layers
    print(f"loaded in {time.time() - t0:.1f}s", flush=True)

    if todo.get("normal"):
        to_gpu(lm, lm_head, layers)
        path = existing["normal"]
        arr = np.load(path)
        for i in todo["normal"]:
            t1 = time.time()
            arr[i] = forward_sample(lm, lm_head, layers, tokens[i])
            np.save(path, arr)
            print(f"normal sample {i} ({time.time() - t1:.1f}s) "
                  f"mean={arr[i].mean():.4f}", flush=True)
        layers_to_cpu(layers)

    ivf_branches = [b for b in args.branches if b != "normal" and todo.get(b)]
    if ivf_branches:
        convert_model(layers, args.only_last_layer)
        to_gpu(lm, lm_head, layers)
        for br in ivf_branches:
            for l, layer in enumerate(layers):
                if args.only_last_layer and l != N_LAYERS - 1:
                    continue
                layer.mlp.scale_mode = SCALE_MODES[br]
            path = existing[br]
            arr = np.load(path)
            for i in todo[br]:
                t1 = time.time()
                arr[i] = forward_sample(lm, lm_head, layers, tokens[i])
                np.save(path, arr)
                print(f"{br} sample {i} ({time.time() - t1:.1f}s) "
                      f"mean={arr[i].mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
