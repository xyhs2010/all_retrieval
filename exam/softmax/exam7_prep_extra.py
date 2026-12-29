"""Prepare 8 samples for exam7 finetune: normal full-attn KV + all-replaced exam6 layer inputs."""
import json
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
OUTDIR = DATA / "softmax/exam7"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
SPARSE_K = int(round(NK * 0.01))
T, NS, CHUNK = 4096, 32, 512
S0 = 8


class RecKV:
    def __init__(self):
        self.k = self.v = None

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        self.k = key_states.detach().to(torch.float16).cpu().numpy()
        self.v = value_states.detach().to(torch.float16).cpu().numpy()
        return key_states, value_states


class FixedKV:
    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        return self.k, self.v


def main():
    t0 = time.time()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    torch.set_grad_enabled(False)
    lm = model.model.language_model
    lm.embed_tokens.to("cuda:0")
    layers = lm.layers
    tokens = np.load(DATA / "text/tokens.npy")[:NS, :T]
    ids_all = [torch.from_numpy(tokens[s].astype(np.int64)).unsqueeze(0).to("cuda:0") for s in range(S0, NS)]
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

    # 1) normal prefill: full-attn KV per sample
    hidden = [lm.embed_tokens(ids) for ids in ids_all]
    kv_by_sample = [dict() for _ in range(S0, NS)]
    for l in range(40):
        layer = layers[l]
        layer.to("cuda:0")
        is_full = layer.block_type == "full_attention"
        for si, s in enumerate(range(S0, NS)):
            rec = RecKV() if is_full else None
            hidden[si] = layer(hidden[si], position_embeddings=pe,
                               attention_mask=(m_full if is_full else m_lin),
                               position_ids=text_pos, cache=rec, use_cache=False)
            if is_full:
                kv_by_sample[si][f"k{l}"] = rec.k
                kv_by_sample[si][f"v{l}"] = rec.v
        layer.to("cpu")
        torch.cuda.empty_cache()
        if l % 5 == 0:
            print(f"normal layer {l} {time.time()-t0:.1f}s", flush=True)
    normal_z8 = np.load(OUTDIR / "normal_z8.npy")
    normal_z = np.empty((NS, T, HIDDEN), dtype=np.float16)
    normal_z[:S0] = normal_z8
    for si, s in enumerate(range(S0, NS)):
        normal_z[s] = hidden[si][0].to(torch.float16).cpu().numpy()
        np.savez(OUTDIR / f"kv32_s{s}.npz", **kv_by_sample[si])
    np.save(OUTDIR / "normal_z32.npy", normal_z)
    for s in range(S0):
        import shutil
        shutil.copyfile(OUTDIR / f"kv8_s{s}.npz", OUTDIR / f"kv32_s{s}.npz")
    del hidden
    torch.cuda.empty_cache()
    print(f"normal done {time.time()-t0:.1f}s", flush=True)

    # 2) all layers replaced with exam6 formula
    hidden = [lm.embed_tokens(ids) for ids in ids_all]
    lin = np.load(OUTDIR / "exam6_layer_inputs32.npy", mmap_mode="r+")
    for l in range(40):
        for si, s in enumerate(range(S0, NS)):
            lin[l, s] = hidden[si][0].to(torch.float16).cpu().numpy()
        if l == 39:
            break
        layer = layers[l]
        layer.to("cuda:0")
        mlp = layer.mlp
        s_vec = torch.from_numpy(np.load(DATA / f"softmax/exam4_8x/layer_{l:02d}/s.npy")).to("cuda:0")
        W = torch.from_numpy(np.load(DATA / f"softmax/exam6_8x/layer_{l:02d}/diff_W.npy").astype(np.float32)).to("cuda:0")
        b = torch.from_numpy(np.load(DATA / f"softmax/exam6_8x/layer_{l:02d}/diff_b.npy")).to("cuda:0")
        gu = mlp.experts.gate_up_proj.detach()
        Gf = gu[:, :INTER].reshape(NK, HIDDEN).contiguous().float()
        U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
        D = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().float()
        Wr = mlp.gate.weight.detach()
        for si, s in enumerate(range(S0, NS)):
            h = hidden[si]
            xin = layer.input_layernorm(h)
            if layer.block_type == "full_attention":
                k = torch.from_numpy(kv_by_sample[si][f"k{l}"]).to(torch.bfloat16).to("cuda:0")
                v = torch.from_numpy(kv_by_sample[si][f"v{l}"]).to(torch.bfloat16).to("cuda:0")
                a_out, _ = layer.self_attn(hidden_states=xin, position_embeddings=pe,
                                           attention_mask=m_full, position_ids=text_pos,
                                           cache=FixedKV(k, v))
            else:
                a_out = layer.linear_attn(hidden_states=xin, cache=None, attention_mask=m_lin)
            hmid = h + a_out
            x2 = layer.post_attention_layernorm(hmid)
            x2d = x2.reshape(-1, HIDDEN)
            shared = torch.sigmoid(mlp.shared_expert_gate(x2d)) * mlp.shared_expert(x2d)
            out = torch.empty(T, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
            for st in range(0, T, CHUNK):
                en = min(st + CHUNK, T)
                xb = x2d[st:en]
                xf = xb.float()
                g = F.linear(xf, Gf)
                _, ii = torch.topk(g * s_vec, SPARSE_K, dim=-1, sorted=False)
                up_sel = F.linear(xb, U).float().gather(1, ii)
                rw = torch.softmax(F.linear(xb, Wr).float() * 2.0, dim=-1)
                coef = torch.zeros_like(g).scatter(
                    1, ii, rw.gather(1, ii // INTER) * g.gather(1, ii) * up_sel)
                pred = coef @ D + xf @ W + b
                out[st:en] = shared[st:en] + pred.to(torch.bfloat16)
            hidden[si] = hmid + out.reshape(hmid.shape)
        del Gf, U, D, s_vec, W, b
        layer.to("cpu")
        torch.cuda.empty_cache()
        if l % 5 == 0:
            print(f"replaced layer {l} {time.time()-t0:.1f}s", flush=True)
    lin.flush()
    del lin
    print(f"ALL DONE {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
