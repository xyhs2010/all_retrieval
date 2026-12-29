"""exam3 prep: all-layers-replaced hidden entering layer39 for sample0 4096 tokens + normal target z, G."""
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
OUT = DATA / "softmax/exam3/prep4096.npz"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
SPARSE_K = int(round(NK * 0.01))
T = 4096
CHUNK = 512


class FixedKV:
    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        return self.k, self.v


class RecKV:
    def __init__(self):
        self.k = self.v = None

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        self.k = key_states.detach().to(torch.bfloat16).cpu()
        self.v = value_states.detach().to(torch.bfloat16).cpu()
        return key_states, value_states


def gate1_dir(l):
    base = Path("/root/softmax_weights/exam0") if l < 20 else DATA / "softmax/exam0"
    return base / f"layer_{l:02d}"


def main():
    t0 = time.time()
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    torch.set_grad_enabled(False)
    lm = model.model.language_model
    lm.embed_tokens.to("cuda:0")
    layers = lm.layers
    tokens = np.load(DATA / "text/tokens.npy")[0, :T]
    ids = torch.from_numpy(tokens.astype(np.int64)).unsqueeze(0).to("cuda:0")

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
    print(f"setup {time.time()-t0:.1f}s", flush=True)

    # 1) normal prefill: KV for full-attention layers + final hidden z
    hidden = lm.embed_tokens(ids)
    kv = {}
    for l in range(40):
        layer = layers[l]
        layer.to("cuda:0")
        rec = RecKV() if layer.block_type == "full_attention" else None
        mask = m_full if layer.block_type == "full_attention" else m_lin
        hidden = layer(hidden, position_embeddings=pe, attention_mask=mask,
                       position_ids=text_pos, cache=rec, use_cache=False)
        if rec is not None:
            kv[l] = (rec.k, rec.v)
        layer.to("cpu")
        torch.cuda.empty_cache()
        if l % 5 == 0:
            print(f"normal layer {l} done {time.time()-t0:.1f}s", flush=True)
    normal_z = hidden[0].float().cpu().numpy()
    del hidden
    torch.cuda.empty_cache()
    print(f"normal prefill done {time.time()-t0:.1f}s", flush=True)

    # 2) all layers 0..38 replaced; layer39 attention only
    hidden = lm.embed_tokens(ids)
    for l in range(39):
        layer = layers[l]
        layer.to("cuda:0")
        mlp = layer.mlp
        xin = layer.input_layernorm(hidden)
        if layer.block_type == "full_attention":
            k, v = kv[l][0].to("cuda:0"), kv[l][1].to("cuda:0")
            a_out, _ = layer.self_attn(hidden_states=xin, position_embeddings=pe,
                                       attention_mask=m_full, position_ids=text_pos,
                                       cache=FixedKV(k, v))
        else:
            a_out = layer.linear_attn(hidden_states=xin, cache=None, attention_mask=m_lin)
        h = hidden + a_out
        x2 = layer.post_attention_layernorm(h)
        x2d = x2.reshape(-1, HIDDEN)

        meta = json.loads((gate1_dir(l) / "meta.json").read_text())
        gate1 = torch.from_numpy(np.load(gate1_dir(l) / "gate1_proj.npy")).to("cuda:0")
        if gate1.dtype == torch.float16:
            gate1 = gate1.float()
        W = torch.from_numpy(np.load(DATA / f"softmax/exam2/layer_{l:02d}/diff_W.npy").astype(np.float32)).to("cuda:0")
        b = torch.from_numpy(np.load(DATA / f"softmax/exam2/layer_{l:02d}/diff_b.npy")).to("cuda:0")
        gu = mlp.experts.gate_up_proj.detach()
        U = gu[:, INTER:].reshape(NK, HIDDEN)
        D = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().float()
        shared = (torch.sigmoid(mlp.shared_expert_gate(x2d)) * mlp.shared_expert(x2d))

        out = torch.empty(T, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
        for st in range(0, T, CHUNK):
            en = min(st + CHUNK, T)
            xb = x2d[st:en]
            xf = xb.float()
            up_x = F.linear(xb, U).float()
            logits = F.linear(xf, gate1)
            vals, ii = torch.topk(logits, SPARSE_K, dim=-1, sorted=False)
            ws = torch.softmax(vals * meta["scale"], -1)
            coef = torch.zeros_like(logits).scatter(1, ii, ws * meta["scale1"] * up_x.gather(1, ii))
            sparse = coef @ D
            diff = xf @ W + b
            out[st:en] = (shared[st:en] + (sparse + diff).to(torch.bfloat16))
        hidden = h + out
        del gate1, W, b, U, D, shared, out, xin, x2, x2d, a_out
        layer.to("cpu")
        torch.cuda.empty_cache()
        if l % 5 == 0:
            print(f"replaced layer {l} done {time.time()-t0:.1f}s", flush=True)

    layer = layers[39]
    layer.to("cuda:0")
    xin = layer.input_layernorm(hidden)
    k, v = kv[39][0].to("cuda:0"), kv[39][1].to("cuda:0")
    a_out, _ = layer.self_attn(hidden_states=xin, position_embeddings=pe,
                               attention_mask=m_full, position_ids=text_pos,
                               cache=FixedKV(k, v))
    h39_mid = hidden + a_out
    x39 = layer.post_attention_layernorm(h39_mid)
    shared39 = (torch.sigmoid(layer.mlp.shared_expert_gate(x39)) * layer.mlp.shared_expert(x39)).float()
    h39_mid_np = h39_mid[0].float().cpu().numpy()
    x39_np = x39[0].float().cpu().numpy()
    shared39_np = shared39[0].cpu().numpy()
    del layer, hidden, h39_mid, x39, shared39
    torch.cuda.empty_cache()
    print(f"h39/x39 ready {time.time()-t0:.1f}s", flush=True)

    # 3) G = L^T L, L = lm_head.weight * (1 + norm.weight)
    gamma = (1.0 + lm.norm.weight.detach().float()).to("cuda:0")
    lm_w = model.lm_head.weight.detach().float().to("cuda:0")
    L = lm_w * gamma[None, :]
    G = (L.T @ L).cpu().numpy()
    del L, lm_w, gamma
    torch.cuda.empty_cache()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, tokens=tokens, normal_z=normal_z, h39_mid=h39_mid_np,
             x39=x39_np, shared39=shared39_np, G=G)
    print(f"saved {OUT} {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
