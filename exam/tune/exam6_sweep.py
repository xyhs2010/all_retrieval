"""exam6 sweep: replace last k layers with gate1_normal FFN (topk dot weighted), with/without exam1 diff."""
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
sys.path.insert(0, str(ROOT / "exam/ivf_inference"))
import run as R

HIDDEN, INTER, NK = 2048, 512, 256 * 512
SPARSE_K = int(round(NK * 0.01))
N_TOK, SEQ = 1023, 1024
KS = (1, 10, 128, 1000)
CACHE = ROOT / "data/tune/cache_sample0_1024.npz"
WEIGHTS = ROOT / "data/tune/exam6"
DIFF_W = ROOT / "data/tune/exam1/weights"
OUT = ROOT / "exam/tune/results"
BRANCHES = ["gate1", "gate1_diff"]
KEEP = 3


class FixedKV:
    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        return self.k, self.v


def summarize(r, soft):
    out = {"mean": float(r.mean()), "median": float(np.median(r)),
           "top1": float((r < 1).mean()), "soft_mean": float(soft.mean())}
    for k in KS:
        out[f"top{k}"] = float((r < k).mean())
    return out


def eval_hidden(h2d, tokens, lm, lm_head):
    with torch.inference_mode():
        hn = lm.norm(h2d.to("cuda:0"))
        ranks = np.empty(N_TOK, dtype=np.int32)
        soft = np.empty(N_TOK, dtype=np.float32)
        for st in range(0, N_TOK, 128):
            en = min(st + 128, N_TOK)
            logits = lm_head(hn[st:en]).float()
            tgt = torch.from_numpy(tokens[st + 1:en + 1]).to("cuda:0").long()
            tl = logits.gather(1, tgt[:, None])
            ranks[st:en] = (logits > tl).sum(1).cpu().numpy()
            soft[st:en] = (tl.squeeze(1) - torch.logsumexp(logits, dim=-1)).cpu().numpy()
    return ranks, soft


def dist_ffn(x2, W1, U, D, chunk=256):
    outs = []
    for st in range(0, x2.shape[0], chunk):
        en = min(st + chunk, x2.shape[0])
        xx = x2[st:en].float()
        t = F.linear(xx, W1)
        vals, sel = torch.topk(t, SPARSE_K, dim=1, largest=True, sorted=False)
        u = F.linear(xx, U)
        coeff = torch.zeros_like(t).scatter_(1, sel, vals * u.gather(1, sel))
        outs.append(coeff @ D)
    return torch.cat(outs, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-start", type=int, default=1)
    ap.add_argument("--max-k", type=int, default=40)
    args = ap.parse_args()
    d = np.load(CACHE)
    tokens = d["tokens"]
    layer_inputs = torch.from_numpy(d["layer_inputs"]).to(torch.bfloat16)
    normal_z = torch.from_numpy(d["z"]).to(torch.bfloat16)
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
    _inf = torch.inference_mode()
    _inf.__enter__()
    lm = model.model.language_model
    lm_head = model.lm_head
    layers = lm.layers
    lm.norm.to("cuda:0")
    lm_head.to("cuda:0")
    W = {}
    DIF = {}

    def get_w(l):
        if l not in W:
            W[l] = torch.from_numpy(np.load(WEIGHTS / f"layer_{l:02d}_normal_W.npy").astype(np.float32)).to("cuda:0")
        return W[l]

    def get_diff(l):
        if l not in DIF:
            wd = torch.from_numpy(np.load(DIFF_W / f"layer_{l:02d}_all_W.npy").astype(np.float32)).to("cuda:0")
            bd = torch.from_numpy(np.load(DIFF_W / f"layer_{l:02d}_all_b.npy").astype(np.float32)).to("cuda:0")
            DIF[l] = (wd, bd)
        return DIF[l]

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

    OUT.mkdir(parents=True, exist_ok=True)
    ranks_path = OUT / "exam6_ranks.npz"
    soft_path = OUT / "exam6_soft.npz"
    metrics_path = OUT / "exam6_metrics.json"
    ranks_store = {}
    soft_store = {}
    if ranks_path.exists():
        z = np.load(ranks_path); ranks_store.update({k: z[k] for k in z.files})
    if soft_path.exists():
        z = np.load(soft_path); soft_store.update({k: z[k] for k in z.files})
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    if "normal" not in ranks_store:
        r, s = eval_hidden(normal_z[:N_TOK], tokens, lm, lm_head)
        ranks_store["normal"], soft_store["normal"] = r, s
        metrics["normal"] = summarize(r, s)
        np.savez(ranks_path, **ranks_store); np.savez(soft_path, **soft_store)
        metrics_path.write_text(json.dumps(metrics, indent=2))
    print("normal top1=", metrics["normal"]["top1"], flush=True)

    loaded = set()
    for l in range(40 - KEEP, 40):
        layers[l].to("cuda:0"); loaded.add(l)

    for k in range(args.k_start, args.max_k + 1):
        t_k = time.time()
        start = 40 - k
        hs = {b: layer_inputs[start].unsqueeze(0).to("cuda:0") for b in BRANCHES}
        for l in range(start, 40):
            t_l = time.time()
            layer = layers[l]
            evict = False
            if l not in loaded:
                layer.to("cuda:0"); loaded.add(l); evict = l < 40 - KEEP
            mlp = layer.mlp
            W1 = get_w(l)
            gu = mlp.experts.gate_up_proj.detach()
            U = gu[:, INTER:].reshape(NK, HIDDEN).to(torch.float32).contiguous()
            del gu
            dw = mlp.experts.down_proj.detach()
            D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).to(torch.float32).contiguous()
            del dw
            is_full = layer.block_type == "full_attention"
            fkv = FixedKV(*kv[l]) if is_full else None
            for b in BRANCHES:
                h = hs[b]
                residual = h
                xin = layer.input_layernorm(h)
                if is_full:
                    a_out, _ = layer.self_attn(
                        hidden_states=xin, position_embeddings=pe, attention_mask=m_full,
                        position_ids=text_pos, cache=fkv,
                    )
                else:
                    a_out = layer.linear_attn(hidden_states=xin, cache=None, attention_mask=m_lin)
                h = residual + a_out
                residual = h
                x = layer.post_attention_layernorm(h)
                x2 = x.reshape(-1, HIDDEN)
                shared = torch.sigmoid(mlp.shared_expert_gate(x2)) * mlp.shared_expert(x2)
                ffn = dist_ffn(x2, W1, U, D)
                if b == "gate1_diff":
                    wd, bd = get_diff(l)
                    ffn = ffn + x2.float() @ wd + bd
                hs[b] = residual + (shared.float() + ffn).to(torch.bfloat16).reshape(x.shape)
            del U, D
            if evict:
                layer.to("cpu"); loaded.remove(l)
                W.pop(l, None); DIF.pop(l, None)
            torch.cuda.empty_cache()
            if l in (start, 39):
                print(f"  k={k} l={l} {time.time()-t_l:.1f}s", flush=True)
        for b in BRANCHES:
            key = f"k{k}_{b}"
            r, s = eval_hidden(hs[b][0, :N_TOK], tokens, lm, lm_head)
            ranks_store[key], soft_store[key] = r, s
            metrics[key] = summarize(r, s)
            print(f"k={k:02d} {b:10s}: top1={metrics[key]['top1']:.4f} "
                  f"mean={r.mean():8.1f} top128={metrics[key]['top128']:.4f} "
                  f"soft={s.mean():.3f}", flush=True)
        np.savez(ranks_path, **ranks_store); np.savez(soft_path, **soft_store)
        metrics_path.write_text(json.dumps(metrics, indent=2))
        print(f"k={k} done {time.time() - t_k:.1f}s", flush=True)


if __name__ == "__main__":
    main()
