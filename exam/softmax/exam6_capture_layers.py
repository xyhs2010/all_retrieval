"""Prepare all-layers-replaced (exam5 dense scale/scale1 + diff) hidden entering layer39 for sample0 4096."""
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
sys.path.insert(0, str(ROOT / "exam/softmax"))
from exam4_8x_sweep import FixedKV
HIDDEN, INTER, NK = 2048, 512, 256 * 512
SPARSE_K = int(round(NK * 0.01))
T, CHUNK = 4096, 512
OUT = DATA / "softmax/exam6/layer_inputs.npz"


def main():
    t0 = time.time()
    torch.set_grad_enabled(False)
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    lm = model.model.language_model
    lm.embed_tokens.to("cuda:0")
    layers = lm.layers
    tokens = np.load(DATA / "text/tokens.npy")[0, :T]
    ids = torch.from_numpy(tokens.astype(np.int64)).unsqueeze(0).to("cuda:0")
    d = np.load(DATA / "softmax/exam4/normal4096.npz")
    kv = {l: (torch.from_numpy(d[f"k{l}"]).to(torch.bfloat16).to("cuda:0"),
              torch.from_numpy(d[f"v{l}"]).to(torch.bfloat16).to("cuda:0"))
          for l in range(40) if f"k{l}" in d.files}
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

    hidden = lm.embed_tokens(ids)
    layer_inputs = np.empty((40, T, HIDDEN), dtype=np.float16)
    for l in range(39):
        layer_inputs[l] = hidden[0].to(torch.float16).cpu().numpy()
        layer = layers[l]
        layer.to("cuda:0")
        mlp = layer.mlp
        xin = layer.input_layernorm(hidden)
        if layer.block_type == "full_attention":
            a_out, _ = layer.self_attn(hidden_states=xin, position_embeddings=pe,
                                       attention_mask=m_full, position_ids=text_pos,
                                       cache=FixedKV(*kv[l]))
        else:
            a_out = layer.linear_attn(hidden_states=xin, cache=None, attention_mask=m_lin)
        h = hidden + a_out
        x2 = layer.post_attention_layernorm(h)
        x2d = x2.reshape(-1, HIDDEN)
        gu = mlp.experts.gate_up_proj.detach()
        G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous().float()
        U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
        D = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().float()
        s = torch.from_numpy(np.load(DATA / f"softmax/exam4_8x/layer_{l:02d}/s.npy")).to("cuda:0")
        W = torch.from_numpy(np.load(DATA / f"softmax/exam6_8x/layer_{l:02d}/diff_W.npy").astype(np.float32)).to("cuda:0")
        b = torch.from_numpy(np.load(DATA / f"softmax/exam6_8x/layer_{l:02d}/diff_b.npy")).to("cuda:0")
        Wr = mlp.gate.weight.detach()
        shared = (torch.sigmoid(mlp.shared_expert_gate(x2d)) * mlp.shared_expert(x2d))
        out = torch.empty(T, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
        for st in range(0, T, CHUNK):
            en = min(st + CHUNK, T)
            xb = x2d[st:en]
            xf = xb.float()
            g = F.linear(xf, G)
            logits = g * s
            _, ii = torch.topk(logits, SPARSE_K, dim=-1, sorted=False)
            up_sel = F.linear(xb, U).float().gather(1, ii)
            rw = torch.softmax(F.linear(xb, Wr).float() * 2.0, dim=-1)
            coef = torch.zeros_like(g).scatter(1, ii, rw.gather(1, ii // INTER) * g.gather(1, ii) * up_sel)
            pred = coef @ D + xf @ W + b
            out[st:en] = (shared[st:en] + pred.to(torch.bfloat16))
        hidden = h + out
        del G, U, D, s, W, b, shared, out, xin, x2, x2d, a_out, Wr
        layer.to("cpu")
        torch.cuda.empty_cache()
        if l % 5 == 0:
            print(f"layer {l} done {time.time()-t0:.1f}s", flush=True)

    layer = layers[39]
    layer.to("cuda:0")
    layer_inputs[39] = hidden[0].to(torch.float16).cpu().numpy()
    xin = layer.input_layernorm(hidden)
    a_out, _ = layer.self_attn(hidden_states=xin, position_embeddings=pe, attention_mask=m_full,
                               position_ids=text_pos, cache=FixedKV(*kv[39]))
    h39_mid = hidden + a_out
    x39 = layer.post_attention_layernorm(h39_mid)
    shared39 = (torch.sigmoid(layer.mlp.shared_expert_gate(x39)) * layer.mlp.shared_expert(x39)).float()
    # layer39 exam6 sparse part on x39
    mlp = layer.mlp
    gu = mlp.experts.gate_up_proj.detach()
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous().float()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    D = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().float()
    Wr = mlp.gate.weight.detach()
    s = torch.from_numpy(np.load(DATA / "softmax/exam4_8x/layer_39/s.npy")).to("cuda:0")
    x2d = x39.reshape(-1, HIDDEN)
    sparse39 = torch.empty(T, HIDDEN, dtype=torch.float32, device="cuda:0")
    for st in range(0, T, CHUNK):
        en = min(st + CHUNK, T)
        xb = x2d[st:en]
        xf = xb.float()
        g = F.linear(xf, G)
        _, ii = torch.topk(g * s, SPARSE_K, dim=-1, sorted=False)
        up_sel = F.linear(xb, U).float().gather(1, ii)
        rw = torch.softmax(F.linear(xb, Wr).float() * 2.0, dim=-1)
        coef = torch.zeros_like(g).scatter(1, ii, rw.gather(1, ii // INTER) * g.gather(1, ii) * up_sel)
        sparse39[st:en] = coef @ D
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, tokens=tokens, layer_inputs=layer_inputs,
             h39_mid=h39_mid[0].float().cpu().numpy(),
             x39=x39[0].float().cpu().numpy(),
             shared39=shared39[0].cpu().numpy(),
             sparse39=sparse39.cpu().numpy(),
             normal_z=d["z"])
    print(f"saved {OUT} total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
