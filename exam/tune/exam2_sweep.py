"""exam2: replace routed FFN with ffn_sparse + fitted diff, fixed normal attention KV cache."""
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

HIDDEN, INTER, TOPK, NK = 2048, 512, 8, 256 * 512
N_TOK, SEQ = 1023, 1024
SPARSE_K = int(round(NK * 0.01))
BRANCHES = ["sparse_only", "sparse_diff"]
KS = (1, 10, 128, 1000)
CACHE = ROOT / "data/tune/cache_sample0_1024.npz"
WEIGHTS = ROOT / "data/tune/exam1/weights"
OUT = ROOT / "exam/tune/results"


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


def sparse_ffn(x2, mlp, gate, up, down, chunk=256):
    outs = []
    for st in range(0, x2.shape[0], chunk):
        en = min(st + chunk, x2.shape[0])
        xx = x2[st:en]
        n = xx.shape[0]
        gate_x = F.linear(xx, gate)
        up_x = F.linear(xx, up)
        act = F.silu(gate_x) * up_x
        del up_x
        probs = torch.softmax(F.linear(xx, mlp.gate.weight).float(), dim=-1)
        p2 = probs.pow(2)
        p2 = p2 / p2.sum(-1, keepdim=True)
        imp = gate_x.view(n, 256, INTER).float() * p2[:, :, None]
        del gate_x
        sel = torch.topk(imp.reshape(n, NK), SPARSE_K, dim=-1, largest=True, sorted=False).indices
        del imp
        w = torch.zeros(n, NK, dtype=act.dtype, device=xx.device)
        w.scatter_(1, sel, p2.gather(1, sel // INTER).to(act.dtype))
        outs.append((act * w) @ down)
        del act, w
    return torch.cat(outs, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-k", type=int, default=40)
    ap.add_argument("--k-start", type=int, default=1)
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
    B = {}

    def get_wb(l):
        if l not in W:
            W[l] = torch.from_numpy(np.load(WEIGHTS / f"layer_{l:02d}_all_W.npy").astype(np.float32)).to("cuda:0")
            B[l] = torch.from_numpy(np.load(WEIGHTS / f"layer_{l:02d}_all_b.npy").astype(np.float32)).to("cuda:0")
        return W[l], B[l]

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
    ranks_path = OUT / "exam2_ranks.npz"
    soft_path = OUT / "exam2_soft.npz"
    metrics_path = OUT / "exam2_metrics.json"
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
    for l in range(34, 40):
        layers[l].to("cuda:0"); loaded.add(l)

    for k in range(args.k_start, args.max_k + 1):
        t_k = time.time()
        start = 40 - k
        hs = {b: layer_inputs[start].unsqueeze(0).to("cuda:0") for b in BRANCHES}
        for l in range(start, 40):
            layer = layers[l]
            evict = False
            if l not in loaded:
                layer.to("cuda:0"); loaded.add(l); evict = l < 34
            mlp = layer.mlp
            if "sparse_diff" in BRANCHES:
                get_wb(l)
            gu = mlp.experts.gate_up_proj.detach()
            gate = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
            up = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
            down = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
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
                sparse = sparse_ffn(x2, mlp, gate, up, down)
                m = shared + sparse
                if b == "sparse_diff":
                    m = m + (x2.float() @ W[l] + B[l]).to(m.dtype)
                hs[b] = residual + m.reshape(x.shape)
            del gu, gate, up, down
            if evict:
                layer.to("cpu"); loaded.remove(l)
            torch.cuda.empty_cache()
        for b in BRANCHES:
            key = f"k{k}_{b}"
            r, s = eval_hidden(hs[b][0, :N_TOK], tokens, lm, lm_head)
            ranks_store[key], soft_store[key] = r, s
            metrics[key] = summarize(r, s)
            print(f"k={k:02d} {b:12s}: top1={metrics[key]['top1']:.4f} "
                  f"mean={r.mean():8.1f} top128={metrics[key]['top128']:.4f} "
                  f"soft={s.mean():.3f}", flush=True)
        np.savez(ranks_path, **ranks_store); np.savez(soft_path, **soft_store)
        metrics_path.write_text(json.dumps(metrics, indent=2))
        print(f"k={k} done {time.time() - t_k:.1f}s", flush=True)


if __name__ == "__main__":
    main()
