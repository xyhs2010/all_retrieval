"""exam2 train: per-token w_i for top10 layers (30..39), 10 samples x 2048 tokens, fixed normal attention states."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import causal_conv1d_fn, l2norm

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
OUT = DATA / "softmax/grad_exam2"
HIDDEN, INTER, TOPK, NK = 2048, 512, 8, 256 * 512
T, NS, L0 = 2048, 10, 30
NL = 10
LIN_LAYERS = [30, 32, 33, 34, 36, 37, 38]
FULL_LAYERS = [31, 35, 39]


class FixedKV:
    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        return self.k, self.v


class TokCache:
    def __init__(self, rec, conv):
        self.rec = rec
        self.conv = conv

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self.rec

    def get_conv_state(self, layer_idx, state_idx=0):
        return self.conv.clone()

    def increase_count(self, *a, **k):
        pass

    def is_recording_past(self, layer_idx):
        return False

    def update_recurrent_state(self, *a, **k):
        pass


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["validate", "train"], default="validate")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam2", type=float, default=30.0)
    ap.add_argument("--lam1", type=float, default=0.01)
    ap.add_argument("--samples", type=int, nargs="*", default=list(range(NS)))
    ap.add_argument("--val-chunks", type=str, default="0,15")
    ap.add_argument("--max-chunks", type=int, default=0)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    x_mm = np.load(OUT / "x.npy", mmap_mode="r")
    h_mm = np.load(OUT / "h_in.npy", mmap_mode="r")
    t_mm = np.load(OUT / "ffn_normal.npy", mmap_mode="r")
    kv_npz = np.load(OUT / "kv_full.npz")

    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lm = model.model.language_model
    layers = lm.layers
    lm_head = model.lm_head.weight.to("cuda", torch.bfloat16)
    gamma = get_tensor(json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"],
                       "model.language_model.norm.weight").to("cuda", torch.float32) + 1.0
    down_list = []
    for l in range(L0, L0 + NL):
        layer = layers[l]
        layer.input_layernorm.to("cuda")
        layer.post_attention_layernorm.to("cuda")
        if l in FULL_LAYERS:
            layer.self_attn.to("cuda")
        else:
            layer.linear_attn.to("cuda")
        layer.mlp.shared_expert.to("cuda")
        layer.mlp.shared_expert_gate.to("cuda")
        layer.mlp.gate.to("cuda")
        dw = get_tensor(json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"],
                        f"model.language_model.layers.{l}.mlp.experts.down_proj")
        down_list.append(dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().to("cuda", torch.bfloat16))
        del dw
    torch.cuda.empty_cache()
    kv_gpu = {l: (torch.from_numpy(kv_npz[f"l{l}_k"]).to("cuda", torch.bfloat16),
                  torch.from_numpy(kv_npz[f"l{l}_v"]).to("cuda", torch.bfloat16))
              for l in FULL_LAYERS}
    tokens = np.load(DATA / "text/tokens.npy")[:NS, :T]
    print(f"weights loaded {time.time()-t0:.1f}s", flush=True)

    def prepare_sample(s):
        hs = torch.from_numpy(np.array(h_mm[:, s])).to("cuda", torch.bfloat16)
        data = {}
        for l in LIN_LAYERS:
            layer = layers[l]
            lin = layer.linear_attn
            hnorm = layer.input_layernorm(hs[l - L0])
            m_norm = F.linear(hnorm, lin.in_proj_qkv.weight)
            conv = causal_conv1d_fn(m_norm.T.unsqueeze(0), lin.conv1d.weight.squeeze(1),
                                    lin.conv1d.bias, activation=lin.activation)[0].transpose(0, 1).contiguous()
            kd, vd = lin.key_dim, lin.value_dim
            qc = conv[:, :kd].reshape(T, lin.num_k_heads, lin.head_k_dim)
            kc = conv[:, kd:2 * kd].reshape(T, lin.num_k_heads, lin.head_k_dim)
            vc = conv[:, 2 * kd:].reshape(T, lin.num_v_heads, lin.head_v_dim).float()
            rep = lin.num_v_heads // lin.num_k_heads
            q = l2norm(qc.repeat_interleave(rep, dim=1).float(), dim=-1, eps=1e-6) / (lin.head_k_dim ** 0.5)
            k = l2norm(kc.repeat_interleave(rep, dim=1).float(), dim=-1, eps=1e-6)
            beta = F.linear(hnorm, lin.in_proj_b.weight).sigmoid().float()
            a = F.linear(hnorm, lin.in_proj_a.weight)
            g = -lin.A_log.float().exp() * F.softplus(a.float() + lin.dt_bias)
            data[l] = {"m_norm": m_norm, "q": q, "k": k, "v": vc, "beta": beta, "g": g,
                       "state": torch.zeros(lin.num_v_heads, lin.head_k_dim, lin.head_v_dim,
                                            device="cuda", dtype=torch.float32)}
        return hs, data

    def make_fixed_states(sample_data, p0, p1):
        rec_all, conv_all = {}, {}
        C = p1 - p0
        for l in LIN_LAYERS:
            d = sample_data[l]
            lin = layers[l].linear_attn
            q, k, v, beta, g = d["q"], d["k"], d["v"], d["beta"], d["g"]
            state = d["state"]
            recs = []
            for t in range(p0, p1):
                recs.append(state.clone())
                qt, kt, vt = q[t], k[t], v[t]
                state = state * g[t].exp()[..., None, None]
                kv_mem = (state * kt.unsqueeze(-1)).sum(-2)
                delta = (vt - kv_mem) * beta[t].unsqueeze(-1)
                state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            d["state"] = state
            rec_all[l] = torch.stack(recs)
            Dc = lin.conv_dim
            pad = torch.zeros(3, Dc, device="cuda", dtype=d["m_norm"].dtype)
            padded = torch.cat([pad, d["m_norm"]], 0)
            idx = torch.arange(p0, p1, device="cuda")[:, None] + torch.arange(3, device="cuda")[None, :]
            hist = padded[idx]  # (C,3,D)
            conv_all[l] = hist.transpose(1, 2).contiguous()
        return rec_all, conv_all

    def normal_w_chunk(l, x_chunk):
        layer = layers[l]
        gu = layer.mlp.experts.gate_up_proj.detach().to("cuda", torch.bfloat16)
        G = gu[:, :INTER].reshape(NK, HIDDEN)
        U = gu[:, INTER:].reshape(NK, HIDDEN)
        xb = x_chunk.to(torch.bfloat16)
        C = xb.shape[0]
        gx = F.linear(xb, G)
        ux = F.linear(xb, U)
        probs = torch.softmax(F.linear(xb, layer.mlp.gate.weight).float(), dim=-1)
        tw, ti = torch.topk(probs, TOPK, dim=-1)
        tw = tw / tw.sum(-1, keepdim=True)
        wn = torch.zeros(C, 256, device="cuda", dtype=torch.float32)
        wn.scatter_(1, ti, tw)
        act = F.silu(gx).float() * ux.float()
        w = (wn[:, :, None] * act.view(C, 256, INTER)).reshape(C, NK)
        del gu, G, U
        return w

    def forward_chunk(s, p0, p1, W_list, rec_all, conv_all, hs_sample):
        global cur_s, cur_p0, cur_p1
        cur_s, cur_p0, cur_p1 = s, p0, p1
        C = p1 - p0
        h = hs_sample[0, p0:p1].unsqueeze(1)
        l2_list, l1_list = [], []
        for i, l in enumerate(range(L0, L0 + NL)):
            layer = layers[l]
            residual = h
            xin = layer.input_layernorm(h)
            if l in FULL_LAYERS:
                pos = torch.arange(p0, p1, device="cuda")
                pos_ids = pos.view(1, C, 1).expand(3, C, 1)
                dummy = torch.zeros(C, 1, HIDDEN, dtype=xin.dtype, device="cuda")
                pe_b = lm.rotary_emb(dummy, pos_ids)
                key_pos = torch.arange(T, device="cuda")
                mask = torch.zeros(C, 1, 1, T, dtype=torch.float32, device="cuda")
                mask.masked_fill_(key_pos[None, None, None, :] > pos[:, None, None, None], float("-inf"))
                kk = kv_gpu[l][0][s]
                vv = kv_gpu[l][1][s]
                attn_out, _ = layer.self_attn(
                    hidden_states=xin, position_embeddings=pe_b, attention_mask=mask,
                    cache=FixedKV(kk, vv))
            else:
                attn_out = layer.linear_attn(hidden_states=xin,
                                             cache=TokCache(rec_all[l], conv_all[l]), attention_mask=None)
            h_mid = residual + attn_out
            x2 = layer.post_attention_layernorm(h_mid)
            x2d = x2.reshape(C, HIDDEN)
            shared = torch.sigmoid(layer.mlp.shared_expert_gate(x2d)) * layer.mlp.shared_expert(x2d)
            ffn_new = (W_list[i].to(torch.bfloat16) @ down_list[l - L0]).float()
            targ_f = torch.from_numpy(np.array(t_mm[l - L0, s, p0:p1])).to("cuda", torch.float32)
            l2_list.append((ffn_new - targ_f).pow(2).sum(-1).mean())
            l1_list.append(W_list[i].abs().sum(-1).mean())
            h = (h_mid.reshape(C, HIDDEN).float() + shared.float() + ffn_new).to(torch.bfloat16).unsqueeze(1)
        hf = h.reshape(C, HIDDEN)
        hfn = hf.float()
        hn = (hfn * torch.rsqrt(hfn.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
        logits = F.linear(hn, lm_head).float()
        tgt_np = tokens[s, p0 + 1:min(p1 + 1, T)].astype(np.int64)
        tgt = torch.from_numpy(tgt_np).to("cuda")
        ce = F.cross_entropy(logits[:len(tgt_np)], tgt) if len(tgt_np) else logits.sum() * 0.0
        return hf, ce, l2_list, l1_list, logits, tgt

    # validation or training
    for s in args.samples:
        hs, sdata = prepare_sample(s)
        chunks = list(range(0, T, args.chunk))
        if args.max_chunks:
            chunks = chunks[:args.max_chunks]
        if args.mode == "validate":
            nz = np.load(DATA / "softmax/exam7/normal_z32.npy", mmap_mode="r")
            val_idxs = set(int(x) for x in args.val_chunks.split(","))
            for ci, p0 in enumerate(chunks):
                p1 = min(p0 + args.chunk, T)
                rec_all, conv_all = make_fixed_states(sdata, p0, p1)
                if ci in val_idxs:
                    W_list = [normal_w_chunk(l, torch.from_numpy(np.array(x_mm[l - L0, s, p0:p1])).to("cuda"))
                              for l in range(L0, L0 + NL)]
                    with torch.no_grad():
                        hf, ce, l2l, l1l, logits, tgt = forward_chunk(s, p0, p1, W_list, rec_all, conv_all, hs)
                    ref = torch.from_numpy(np.array(nz[s, p0:p1])).to("cuda", torch.bfloat16)
                    cos = F.cosine_similarity(hf.float(), ref.float(), dim=-1).mean().item()
                    maxd = (hf.float() - ref.float()).abs().max().item()
                    print(f"VALIDATE s{s} chunk{ci} p={p0}:{p1} cos={cos:.6f} maxdiff={maxd:.4f} "
                          f"ce={ce.item():.4f} l2_mean={torch.stack(l2l).mean().item():.6f}", flush=True)
        else:
            w_files = [OUT / f"w_layer{l:02d}.npy" for l in range(L0, L0 + NL)]
            for l, wf in zip(range(L0, L0 + NL), w_files):
                if not wf.exists():
                    np.lib.format.open_memmap(wf, mode="w+", dtype=np.float16, shape=(NS, T, NK)).flush()
            for ci, p0 in enumerate(chunks):
                p1 = min(p0 + args.chunk, T)
                rec_all, conv_all = make_fixed_states(sdata, p0, p1)
                W_list = [torch.nn.Parameter(normal_w_chunk(l, torch.from_numpy(
                    np.array(x_mm[l - L0, s, p0:p1])).to("cuda"))) for l in range(L0, L0 + NL)]
                opt = torch.optim.AdamW(W_list, lr=args.lr, weight_decay=0.0)
                tchunk = time.time()
                for step in range(1, args.steps + 1):
                    hf, ce, l2l, l1l, logits, tgt = forward_chunk(s, p0, p1, W_list, rec_all, conv_all, hs)
                    loss = ce + args.lam2 * torch.stack(l2l).mean() + args.lam1 * torch.stack(l1l).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    del hf, ce, l2l, l1l, logits, loss
                with torch.no_grad():
                    hf, ce, l2l, l1l, logits, tgt = forward_chunk(s, p0, p1, W_list, rec_all, conv_all, hs)
                    cos = F.cosine_similarity(
                        torch.from_numpy(np.array(t_mm[:, s, p0:p1])).float().cuda(),
                        torch.stack([(W_list[i].to(torch.bfloat16) @ down_list[i]).float() for i in range(NL)]),
                        dim=-1).mean(0).mean().item()
                # write w fp16 to memmaps
                for i, (l, wf) in enumerate(zip(range(L0, L0 + NL), w_files)):
                    mm = np.load(wf, mmap_mode="r+")
                    mm[s, p0:p1] = W_list[i].detach().cpu().numpy().astype(np.float16)
                    mm.flush()
                    del mm
                print(f"TRAIN s{s} chunk{ci} p={p0}:{p1} ce={ce.item():.4f} "
                      f"l2={torch.stack(l2l).mean().item():.6f} l1={torch.stack(l1l).mean().item():.1f} "
                      f"cos={cos:.5f} t={time.time()-tchunk:.1f}s", flush=True)
                del W_list, rec_all, conv_all, logits
                torch.cuda.empty_cache()
        del hs, sdata
        torch.cuda.empty_cache()
    print(f"ALL DONE {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
