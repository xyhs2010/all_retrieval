"""Progressive suffix replacement sweep with exam2 ffn_sm_sparse + diff (layer39 top-down)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "exam/ivf_inference"))
import run as R

HIDDEN, INTER, TOPK, NK = 2048, 512, 8, 256 * 512
SPARSE_K = int(round(NK * 0.01))
N_TOK, SEQ = 1023, 1024
CACHE = DATA / "tune/cache_sample0_1024.npz"
RESULTS = ROOT / "exam/softmax/results/sweep.json"


class FixedKV:
    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        return self.k, self.v


def summarize(r, soft):
    return {"mean": float(r.mean()), "median": float(np.median(r)),
            "top1": float((r < 1).mean()), "top10": float((r < 10).mean()),
            "top128": float((r < 128).mean()), "soft_mean": float(soft.mean())}


def eval_hidden(h, tokens, lm, lm_head):
    with torch.inference_mode():
        hn = lm.norm(h.to("cuda").to(torch.bfloat16))
        ranks = np.empty(N_TOK, dtype=np.int32)
        soft = np.empty(N_TOK, dtype=np.float32)
        for st in range(0, N_TOK, 128):
            en = min(st + 128, N_TOK)
            logits = lm_head(hn[st:en]).float()
            tgt = torch.from_numpy(tokens[st + 1:en + 1]).to("cuda").long()
            tl = logits.gather(1, tgt[:, None])
            ranks[st:en] = (logits > tl).sum(1).cpu().numpy()
            soft[st:en] = (tl.squeeze(1) - torch.logsumexp(logits, dim=-1)).cpu().numpy()
    return summarize(ranks, soft)


def gate1_dir(l):
    base = Path("/root/softmax_weights/exam0") if l < 20 else DATA / "softmax/exam0"
    return base / f"layer_{l:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    args = ap.parse_args()
    t0 = time.time()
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
    torch.set_grad_enabled(False)
    lm = model.model.language_model
    lm_head = model.lm_head
    layers = lm.layers
    lm.norm.to("cuda:0")
    lm_head.to("cuda:0")
    dummy = torch.zeros(1, SEQ, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
    full_pos = torch.arange(SEQ, device="cuda:0").view(1, 1, -1).expand(4, 1, -1)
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
    print(f"model loaded {time.time() - t0:.1f}s", flush=True)

    start = 40 - args.k
    hs = layer_inputs[start].unsqueeze(0).to("cuda:0")
    for l in range(start, 40):
        tl = time.time()
        layer = layers[l]
        layer.to("cuda:0")
        mlp = layer.mlp
        residual = hs
        xin = layer.input_layernorm(hs)
        if layer.block_type == "full_attention":
            a_out, _ = layer.self_attn(
                hidden_states=xin, position_embeddings=pe, attention_mask=m_full,
                position_ids=text_pos, cache=FixedKV(*kv[l]),
            )
        else:
            a_out = layer.linear_attn(hidden_states=xin, cache=None, attention_mask=m_lin)
        hs = residual + a_out
        residual = hs
        x2 = layer.post_attention_layernorm(hs)
        x2d = x2.reshape(-1, HIDDEN)
        meta = json.loads((gate1_dir(l) / "meta.json").read_text())
        gate1 = torch.from_numpy(np.load(gate1_dir(l) / "gate1_proj.npy")).to("cuda:0")
        if gate1.dtype == torch.float16:
            gate1 = gate1.float()
        w2 = DATA / f"softmax/exam2/layer_{l:02d}"
        W = torch.from_numpy(np.load(w2 / "diff_W.npy").astype(np.float32)).to("cuda:0")
        b = torch.from_numpy(np.load(w2 / "diff_b.npy")).to("cuda:0")
        gu = mlp.experts.gate_up_proj.detach()
        U = gu[:, INTER:].reshape(NK, HIDDEN)
        up_x = F.linear(x2d, U).float()
        logits = F.linear(x2d.float(), gate1)
        vals, idx = torch.topk(logits, SPARSE_K, dim=-1, sorted=False)
        ws = torch.softmax(vals * meta["scale"], dim=-1)
        coef = torch.zeros_like(logits)
        coef.scatter_(1, idx, ws * meta["scale1"] * up_x.gather(1, idx))
        del logits, vals, idx, ws, up_x
        D = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN)
        sparse = coef @ D.float()
        del coef
        diff_hat = x2d.float() @ W + b
        shared = torch.sigmoid(mlp.shared_expert_gate(x2d)) * mlp.shared_expert(x2d)
        m = (shared + (sparse + diff_hat).to(torch.bfloat16)).reshape(x2.shape)
        hs = residual + m
        del gate1, W, b, m, shared, sparse, diff_hat, U, D, gu, xin, x2, x2d, a_out
        layer.to("cpu")
        torch.cuda.empty_cache()
        print(f"  k={args.k} layer {l} done {time.time() - tl:.1f}s", flush=True)
    m = eval_hidden(hs[0, :N_TOK], tokens, lm, lm_head)
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    res[str(args.k)] = m
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, indent=2))
    print(f"k={args.k}: top1={m['top1']:.4f} top10={m['top10']:.4f} "
          f"mean={m['mean']:.1f} soft={m['soft_mean']:.4f} total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
