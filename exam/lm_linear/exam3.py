"""lm_linear exam3: replace last k FFNs (39, 38+39, ..., 30..39) with sparse_bw_exam2 FFN, 4 samples x 1024 tokens."""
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
MODEL = DATA / "model/Qwen3.5-35B-A3B"
CACHE = DATA / "lm_linear/exam3"
RESULTS = ROOT / "exam/lm_linear/results/exam3.json"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
NS, T, CHUNK = 4, 1024, 256


class FixedKV:
    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        return self.k, self.v


class RecKV:
    def __init__(self):
        self.k = self.v = None

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        self.k = key_states.detach().to(torch.float16).cpu().numpy()
        self.v = value_states.detach().to(torch.float16).cpu().numpy()
        return key_states, value_states


def load_model():
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    lm = model.model.language_model
    return model, lm, lm.layers, model.lm_head


def make_pos_embs(lm):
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
    return pe, text_pos, m_full, m_lin


@torch.inference_mode()
def eval_hidden(hs_list, tokens, lm, lm_head):
    """hs_list: list of (1,T,H) bf16 cuda tensors; returns per-sample and overall metrics."""
    ranks, softs, per_sample = [], [], []
    for s, h in enumerate(hs_list):
        h2 = h[0]
        rs, ss = [], []
        for st in range(0, T - 1, 128):
            en = min(st + 128, T - 1)
            hn = lm.norm(h2[st:en].to(torch.bfloat16))
            logits = lm_head(hn).float()
            tgt = torch.from_numpy(tokens[s, st + 1:en + 1].astype(np.int64)).to("cuda:0")
            tl = logits.gather(1, tgt[:, None])
            rs.append((logits > tl).sum(1).cpu())
            ss.append((tl.squeeze(1) - torch.logsumexp(logits, -1)).cpu())
        r = torch.cat(rs).numpy()
        ss = torch.cat(ss).numpy()
        ranks.append(r); softs.append(ss)
        per_sample.append({"top1": float((r < 1).mean()),
                           "mean_rank": float(r.mean()), "soft_mean": float(ss.mean())})
    r = np.concatenate(ranks); ss = np.concatenate(softs)
    overall = {"top1": float((r < 1).mean()), "top10": float((r < 10).mean()),
               "mean_rank": float(r.mean()), "soft_mean": float(ss.mean())}
    return {"all": overall, "samples": per_sample}


@torch.inference_mode()
def prepare_normal(lm, layers, tokens, lm_head):
    CACHE.mkdir(parents=True, exist_ok=True)
    pe, text_pos, m_full, m_lin = make_pos_embs(lm)
    lm.embed_tokens.to("cuda:0")
    ids_all = [torch.from_numpy(tokens[s].astype(np.int64)).unsqueeze(0).to("cuda:0")
               for s in range(NS)]
    hidden = [lm.embed_tokens(ids) for ids in ids_all]
    kv_by_sample = [dict() for _ in range(NS)]
    layer_inputs = np.empty((10, NS, T, HIDDEN), dtype=np.float16)
    t0 = time.time()
    for l in range(40):
        if l >= 30:
            for s in range(NS):
                layer_inputs[l - 30, s] = hidden[s][0].to(torch.float16).cpu().numpy()
        layer = layers[l]
        layer.to("cuda:0")
        is_full = layer.block_type == "full_attention"
        for s in range(NS):
            if is_full:
                rec = RecKV()
                hidden[s] = layer(hidden[s], position_embeddings=pe, attention_mask=m_full,
                                  position_ids=text_pos, cache=rec, use_cache=False)
                if l >= 30:
                    kv_by_sample[s][f"k{l}"] = rec.k
                    kv_by_sample[s][f"v{l}"] = rec.v
            else:
                hidden[s] = layer(hidden[s], position_embeddings=pe, attention_mask=m_lin,
                                  position_ids=text_pos, cache=None, use_cache=False)
        layer.to("cpu")
        torch.cuda.empty_cache()
        if l % 5 == 0:
            print(f"normal layer {l} {time.time()-t0:.1f}s", flush=True)

    z = [h.to(torch.bfloat16) for h in hidden]
    np.save(CACHE / "layer_inputs.npy", layer_inputs)
    np.save(CACHE / "normal_z.npy", torch.stack([h[0] for h in hidden]).to(torch.float16).cpu().numpy())
    np.save(CACHE / "tokens.npy", tokens)
    for s in range(NS):
        np.savez(CACHE / f"kv_s{s}.npz", **kv_by_sample[s])
    torch.set_grad_enabled(False)
    lm.norm.to("cuda:0"); lm_head.to("cuda:0")
    normal_metrics = eval_hidden(z, tokens, lm, lm_head)
    lm.norm.to("cpu"); lm_head.to("cpu")
    (CACHE / "normal_metrics.json").write_text(json.dumps(normal_metrics, indent=2))
    print("normal:", json.dumps(normal_metrics["all"]), flush=True)
    return normal_metrics


def new_routed(x2d, G, U, D, Wr):
    """sparse_bw_exam2 routed FFN in hidden space (shared excluded). x2d: (T,H) bf16."""
    out = torch.empty((x2d.shape[0], HIDDEN), dtype=torch.bfloat16, device="cuda:0")
    for st in range(0, x2d.shape[0], CHUNK):
        en = min(st + CHUNK, x2d.shape[0])
        xb = x2d[st:en]
        p = torch.softmax(F.linear(xb, Wr).float(), dim=-1)
        rw = p * p
        rw = rw / rw.sum(-1, keepdim=True)
        bw = F.silu(F.linear(xb, G)).float()
        up = F.linear(xb, U).float()
        ww = (bw * rw.repeat_interleave(INTER, dim=-1) - 0.01).clamp_min(0)
        s_neg = torch.minimum(bw, torch.zeros((), device="cuda:0")).view(-1, 256, INTER).sum(-1)
        corr = (2.0 * rw * s_neg / INTER).repeat_interleave(INTER, dim=-1)
        coef = (ww + corr) * up
        out[st:en] = coef.to(torch.bfloat16) @ D
    return out


@torch.inference_mode()
def run_k(k):
    torch.set_grad_enabled(False)
    start = 40 - k
    tokens = np.load(CACHE / "tokens.npy")
    layer_inputs = np.load(CACHE / "layer_inputs.npy", mmap_mode="r")
    kv = []
    for s in range(NS):
        d = np.load(CACHE / f"kv_s{s}.npz")
        kv.append({l: (torch.from_numpy(d[f"k{l}"]).to(torch.bfloat16).to("cuda:0"),
                       torch.from_numpy(d[f"v{l}"]).to(torch.bfloat16).to("cuda:0"))
                   for l in range(start, 40) if f"k{l}" in d.files})

    model, lm, layers, lm_head = load_model()
    pe, text_pos, m_full, m_lin = make_pos_embs(lm)
    lm.norm.to("cuda:0"); lm_head.to("cuda:0")
    hs = [torch.from_numpy(np.array(layer_inputs[start - 30, s])).unsqueeze(0)
          .to("cuda:0", torch.bfloat16) for s in range(NS)]
    t0 = time.time()
    for l in range(start, 40):
        layer = layers[l]
        layer.to("cuda:0")
        mlp = layer.mlp
        gu = mlp.experts.gate_up_proj.detach()
        G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
        U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
        D = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
        Wr = mlp.gate.weight.detach()
        for s in range(NS):
            h = hs[s]
            xin = layer.input_layernorm(h)
            if layer.block_type == "full_attention":
                a_out, _ = layer.self_attn(hidden_states=xin, position_embeddings=pe,
                                           attention_mask=m_full, position_ids=text_pos,
                                           cache=FixedKV(*kv[s][l]))
            else:
                a_out = layer.linear_attn(hidden_states=xin, cache=None, attention_mask=m_lin)
            hmid = h + a_out
            x2 = layer.post_attention_layernorm(hmid)
            x2d = x2.reshape(-1, HIDDEN)
            shared = torch.sigmoid(mlp.shared_expert_gate(x2d)) * mlp.shared_expert(x2d)
            routed = new_routed(x2d, G, U, D, Wr)
            hs[s] = hmid + (shared + routed).reshape(hmid.shape)
            del a_out, hmid, x2, x2d, shared, routed, xin
        del G, U, D
        layer.to("cpu")
        torch.cuda.empty_cache()
        print(f"k={k} layer {l} done {time.time()-t0:.1f}s", flush=True)

    metrics = eval_hidden(hs, tokens, lm, lm_head)
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    res[str(k)] = {"layers": list(range(start, 40)), **metrics}
    RESULTS.write_text(json.dumps(res, indent=2))
    print(f"k={k} layers={start}..39 all={json.dumps(metrics['all'])}", flush=True)
    print("per_sample:", json.dumps(metrics["samples"]), flush=True)
    print(f"k={k} total {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--prep", action="store_true")
    args = ap.parse_args()
    if args.prep:
        torch.set_grad_enabled(False)
        tokens = np.load(DATA / "text/tokens.npy")[:NS, :T]
        model, lm, layers, lm_head = load_model()
        prepare_normal(lm, layers, tokens, lm_head)
    if args.k:
        run_k(args.k)


if __name__ == "__main__":
    main()
