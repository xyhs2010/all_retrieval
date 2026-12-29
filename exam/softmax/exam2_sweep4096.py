"""exam4 progressive suffix sweep on sample0 4096 tokens; report train/valid top1."""
import argparse
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "exam/ivf_inference"))
import run as R

HIDDEN, INTER, NK = 2048, 512, 256 * 512
SPARSE_K = int(round(NK * 0.01))
T, N_TR = 4096, 3584
N_POS = T - 1
CACHE = DATA / "softmax/exam4/normal4096.npz"
W4 = DATA / "softmax/exam4"
RESULTS = ROOT / "exam/softmax/results/exam2_sweep4096.json"
KEEP_GPU = 3


class FixedKV:
    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        return self.k, self.v


def summarize(r, s):
    return {"top1": float((r < 1).mean()), "top10": float((r < 10).mean()),
            "mean": float(r.mean()), "soft_mean": float(s.mean())}


@torch.inference_mode()
def eval_hidden_split(hidden, tokens, lm, lm_head):
    ranks = np.empty(N_POS, dtype=np.int32)
    soft = np.empty(N_POS, dtype=np.float32)
    for st in range(0, N_POS, 128):
        en = min(st + 128, N_POS)
        hn = lm.norm(hidden[st:en].to("cuda").to(torch.bfloat16))
        logits = lm_head(hn).float()
        tgt = torch.from_numpy(tokens[st + 1:en + 1]).to("cuda").long()
        tl = logits.gather(1, tgt[:, None])
        ranks[st:en] = (logits > tl).sum(1).cpu().numpy()
        soft[st:en] = (tl.squeeze(1) - torch.logsumexp(logits, dim=-1)).cpu().numpy()
    return {"train": summarize(ranks[:N_TR], soft[:N_TR]),
            "val": summarize(ranks[N_TR:], soft[N_TR:]),
            "all": summarize(ranks, soft)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-k", type=int, default=40)
    ap.add_argument("--k-start", type=int, default=1)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    d = np.load(CACHE)
    tokens = d["tokens"]
    layer_inputs = torch.from_numpy(d["layer_inputs"]).to(torch.bfloat16)
    kv = {l: (torch.from_numpy(d[f"k{l}"]).to(torch.bfloat16).to("cuda:0"),
              torch.from_numpy(d[f"v{l}"]).to(torch.bfloat16).to("cuda:0"))
          for l in range(40) if f"k{l}" in d.files}
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(R.MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    lm = model.model.language_model
    lm_head = model.lm_head
    layers = lm.layers
    lm.norm.to("cuda:0")
    lm_head.to("cuda:0")
    dummy = torch.zeros(1, T, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
    full_pos = torch.arange(T, device="cuda:0").view(1, 1, -1).expand(4, 1, -1)
    text_pos = full_pos[0]
    pe = tuple(t.to("cuda:0") for t in lm.rotary_emb(dummy, full_pos[1:]))
    mask_kwargs = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
                   "cache": None, "position_ids": text_pos}
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
    m_full = create_causal_mask(**mask_kwargs)
    m_lin = create_recurrent_attention_mask(**mask_kwargs)
    if m_full is not None:
        m_full = m_full.to("cuda:0")
    if m_lin is not None:
        m_lin = m_lin.to("cuda:0")
    print(f"loaded {time.time():.1f}", flush=True)

    cache = OrderedDict()

    def get_layer(l):
        if l in cache:
            cache.move_to_end(l)
            return cache[l]
        if len(cache) >= KEEP_GPU:
            ol, _ = cache.popitem(last=False)
            layers[ol].to("cpu")
            torch.cuda.empty_cache()
        layer = layers[l]
        layer.to("cuda:0")
        base = Path("/root/softmax_weights/exam0") if l < 20 else DATA / "softmax/exam0"
        meta = json.loads((base / f"layer_{l:02d}" / "meta.json").read_text())
        g1 = np.load(base / f"layer_{l:02d}" / "gate1_proj.npy")
        s = torch.from_numpy(g1).to("cuda:0")
        if s.dtype == torch.float16:
            s = s.float()
        W = torch.from_numpy(np.load(DATA / f"softmax/exam2/layer_{l:02d}/diff_W.npy").astype(np.float32)).to("cuda:0")
        b = torch.from_numpy(np.load(DATA / f"softmax/exam2/layer_{l:02d}/diff_b.npy")).to("cuda:0")
        cache[l] = (layer, s, float(meta["scale"]), W, b, float(meta["scale1"]))
        return cache[l]

    res_all = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for k in range(args.k_start, args.max_k + 1):
        t0 = time.time()
        start = 40 - k
        hs = layer_inputs[start].unsqueeze(0).to("cuda:0")
        for l in range(start, 40):
            layer, g1, sc, W, b, scale1 = get_layer(l)
            mlp = layer.mlp
            xin = layer.input_layernorm(hs)
            if layer.block_type == "full_attention":
                a_out, _ = layer.self_attn(
                    hidden_states=xin, position_embeddings=pe, attention_mask=m_full,
                    position_ids=text_pos, cache=FixedKV(*kv[l]))
            else:
                a_out = layer.linear_attn(hidden_states=xin, cache=None, attention_mask=m_lin)
            hs = hs + a_out
            residual = hs
            x2 = layer.post_attention_layernorm(hs)
            x2d = x2.reshape(-1, HIDDEN)
            gu = mlp.experts.gate_up_proj.detach()
            U = gu[:, INTER:].reshape(NK, HIDDEN)
            D = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().float()
            shared = (torch.sigmoid(mlp.shared_expert_gate(x2d)) * mlp.shared_expert(x2d))
            out = torch.empty(T, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
            for st in range(0, T, 512):
                en = min(st + 512, T)
                xb = x2d[st:en]
                xf = xb.float()
                logits = F.linear(xf, g1)
                up_x = F.linear(xb, U).float()
                vals, ii = torch.topk(logits, SPARSE_K, dim=-1, sorted=False)
                ws = torch.softmax(vals * sc, -1)
                coef = torch.zeros_like(logits).scatter(1, ii, ws * scale1 * up_x.gather(1, ii))
                sparse = coef @ D
                diff = xf @ W + b
                out[st:en] = (shared[st:en] + (sparse + diff).to(torch.bfloat16))
            hs = residual + out.reshape(hs.shape)
            del U, D, shared, out, xin, x2, x2d, a_out
        m = eval_hidden_split(hs[0], tokens, lm, lm_head)
        res_all[str(k)] = m
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(res_all, indent=2))
        print(f"k={k:2d} train top1={m['train']['top1']:.4f} soft={m['train']['soft_mean']:.4f} "
              f"| val top1={m['val']['top1']:.4f} soft={m['val']['soft_mean']:.4f} "
              f"t={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
