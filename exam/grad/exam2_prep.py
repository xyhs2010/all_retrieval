"""Prepare top-10-layer (30..39) normal x, h_in, ffn_normal and full-attn KV for samples 0..9, T=2048."""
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
OUT = DATA / "softmax/grad_exam2"
HIDDEN, INTER, TOPK, NK = 2048, 512, 8, 256 * 512
T, NS, S0 = 2048, 10, 30


class RecKV:
    def __init__(self):
        self.k = self.v = None

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        self.k = key_states.detach().to(torch.float16).cpu().numpy()
        self.v = value_states.detach().to(torch.float16).cpu().numpy()
        return key_states, value_states


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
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
    ids_all = [torch.from_numpy(tokens[s].astype(np.int64)).unsqueeze(0).to("cuda:0") for s in range(NS)]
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

    x_mm = np.lib.format.open_memmap(OUT / "x.npy", mode="w+", dtype=np.float16, shape=(10, NS, T, HIDDEN))
    h_mm = np.lib.format.open_memmap(OUT / "h_in.npy", mode="w+", dtype=np.float16, shape=(10, NS, T, HIDDEN))
    t_mm = np.lib.format.open_memmap(OUT / "ffn_normal.npy", mode="w+", dtype=np.float16, shape=(10, NS, T, HIDDEN))
    kv_save = {}
    hidden = [lm.embed_tokens(ids) for ids in ids_all]
    cap = {}
    for l in range(40):
        layer = layers[l]
        layer.to("cuda:0")
        is_full = layer.block_type == "full_attention"
        x_l = np.empty((NS, T, HIDDEN), dtype=np.float16) if l >= S0 else None
        if l >= S0:
            h = layer.post_attention_layernorm.register_forward_hook(
                lambda mod, inp, out: cap.__setitem__("x", out[0].to(torch.float16).cpu().numpy()))
        ks, vs = [], []
        for s in range(NS):
            if l >= S0:
                h_mm[l - S0, s] = hidden[s][0].to(torch.float16).cpu().numpy()
            if is_full:
                rec = RecKV()
                hidden[s] = layer(hidden[s], position_embeddings=pe, attention_mask=m_full,
                                  position_ids=text_pos, cache=rec, use_cache=False)
                if l in (31, 35, 39):
                    ks.append(rec.k)
                    vs.append(rec.v)
            else:
                hidden[s] = layer(hidden[s], position_embeddings=pe, attention_mask=m_lin,
                                  position_ids=text_pos, cache=None, use_cache=False)
            if l >= S0:
                x_l[s] = cap["x"]
        if l >= S0:
            h.remove()
            x_mm[l - S0] = x_l
            # normal routed ffn target
            gu = layer.mlp.experts.gate_up_proj.detach()
            G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
            U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
            D = layer.mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
            Wr = layer.mlp.gate.weight.detach()
            flat = torch.from_numpy(x_l.reshape(-1, HIDDEN))
            out_t = torch.empty(len(flat), HIDDEN, dtype=torch.float32, device="cuda:0")
            for st in range(0, len(flat), 256):
                en = min(st + 256, len(flat))
                xb = flat[st:en].to("cuda:0", torch.bfloat16)
                B = en - st
                gx = F.linear(xb, G)
                ux = F.linear(xb, U)
                act = F.silu(gx) * ux
                probs = torch.softmax(F.linear(xb, Wr).float(), dim=-1)
                tw, ti = torch.topk(probs, TOPK, dim=-1)
                tw = tw / tw.sum(-1, keepdim=True)
                wn = torch.zeros(B, 256, dtype=act.dtype, device="cuda:0")
                wn.scatter_(1, ti, tw.to(act.dtype))
                out_t[st:en] = ((act.view(B, 256, INTER) * wn[:, :, None]).reshape(B, NK) @ D).float()
            t_mm[l - S0] = out_t.view(NS, T, HIDDEN).cpu().numpy().astype(np.float16)
            del G, U, D, Wr, flat, out_t
        if ks:
            kv_save[f"l{l}_k"] = np.stack(ks).astype(np.float16)
            kv_save[f"l{l}_v"] = np.stack(vs).astype(np.float16)
        layer.to("cpu")
        torch.cuda.empty_cache()
        if l % 5 == 0:
            print(f"layer {l} done {time.time()-t0:.1f}s", flush=True)
    x_mm.flush(); h_mm.flush(); t_mm.flush()
    np.savez(OUT / "kv_full.npz", **kv_save)
    print(f"ALL DONE {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
