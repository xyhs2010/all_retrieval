"""grad exam1: per-layer per-token -grad top1% sparse ffn + scalar scale + ridge diff, all 40 layers."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
OUT = DATA / "softmax/grad_exam1"
RES = ROOT / "exam/grad/exam1_results.json"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
K1PCT = int(round(NK * 0.01))
TOP8 = 8
NS, T, N_POS, N_TR = 8, 4096, 4095, 3584
N_VAL = N_POS - N_TR
LAMBDA_REL = 0.3


class FixedKV:
    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        return self.k, self.v


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def out_metrics(pred, target):
    return {"rel_norm": (pred - target).pow(2).sum().item() / target.pow(2).sum().item(),
            "norm_ratio": (pred.pow(2).sum().item() / target.pow(2).sum().item()) ** 0.5,
            "cos": F.cosine_similarity(pred, target, dim=-1).mean().item()}


def fit_ridge(x, y, lam_rel):
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    Cxx = (xc.T @ xc).double().cpu()
    Cxy = (xc.T @ yc).double().cpu()
    lam = lam_rel * float(torch.trace(Cxx) / Cxx.shape[0])
    W = torch.linalg.solve(Cxx + lam * torch.eye(Cxx.shape[0], dtype=torch.float64), Cxy)
    b = my.double().cpu() - mx.double().cpu() @ W
    return W.float(), b.float()


def main():
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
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
    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    lm_head = get_tensor(idx_w, "lm_head.weight").to("cuda:0", torch.float32)
    gamma = get_tensor(idx_w, "model.language_model.norm.weight").to("cuda:0", torch.float32) + 1.0
    tokens = np.load(DATA / "text/tokens.npy")[:NS, :T]
    hidden_in = np.load(ROOT / "exam/grad/hidden_in8.npy", mmap_mode="r")
    Z = np.load(DATA / "softmax/exam7/normal_z8.npy", mmap_mode="r")
    kv8 = [np.load(DATA / "softmax/exam7" / f"kv8_s{s}.npz") for s in range(NS)]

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

    # gradient of gt CE loss wrt final hidden z for each sample (float32)
    grad_out = []
    for s in range(NS):
        g = torch.zeros(T, HIDDEN, dtype=torch.float32, device="cuda:0")
        for st in range(0, N_POS, 64):
            en = min(st + 64, N_POS)
            z = torch.from_numpy(np.array(Z[s, st:en])).to("cuda:0", torch.float32)
            tgt = torch.from_numpy(tokens[s, st + 1:en + 1].astype(np.int64)).to("cuda:0")
            inv_rms = torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-6)
            xhat = z * inv_rms
            y = (xhat * gamma).to(torch.bfloat16).float()
            logits = y @ lm_head.T
            probs = torch.softmax(logits, dim=-1)
            gl = probs
            gl[torch.arange(en - st, device="cuda:0"), tgt] -= 1.0
            gy = gl @ lm_head
            gxhat = gy * gamma
            g[st:en] = inv_rms * (gxhat - xhat * (gxhat * xhat).mean(-1, keepdim=True))
        grad_out.append(g)
    print(f"grad z done {time.time()-t0:.1f}s", flush=True)
    del lm_head
    torch.cuda.empty_cache()

    results = {}
    for l in range(39, -1, -1):
        tl = time.time()
        layer = layers[l]
        layer.to("cuda:0")
        mlp = layer.mlp
        gu = mlp.experts.gate_up_proj.detach()
        G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
        U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
        D_bf = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
        D_f = D_bf.float()
        down_norm = D_f / D_f.norm(dim=1, keepdim=True).clamp_min(1e-12)
        Wr = mlp.gate.weight.detach()
        X_mm = np.load(DATA / f"moe_as_ivf/layers/layer_{l:02d}.npy", mmap_mode="r")

        sparse0_all = torch.empty(NS, N_POS, HIDDEN, dtype=torch.float32, device="cuda:0")
        target_all = torch.empty(NS, N_POS, HIDDEN, dtype=torch.float32, device="cuda:0")
        min_top = torch.tensor(1e9, device="cuda:0")
        chunk = 128
        for s in range(NS):
            for st in range(0, N_POS, chunk):
                en = min(st + chunk, N_POS)
                B = en - st
                xb = torch.from_numpy(np.array(X_mm[s, st:en])).to("cuda:0", torch.bfloat16)
                xf = xb.float()
                grad_b = grad_out[s][st:en]
                scores = grad_b @ down_norm.T
                vals, ii = torch.topk(scores, K1PCT, dim=-1)
                w = vals / vals.sum(-1, keepdim=True).clamp_min(1e-12)
                min_top = torch.minimum(min_top, vals.min())
                coef = torch.zeros_like(scores).scatter(1, ii, w)
                sparse0_all[s, st:en] = coef @ down_norm
                del scores, vals, ii, w, coef
                gx = F.linear(xb, G)
                ux = F.linear(xb, U)
                act = F.silu(gx) * ux
                probs = torch.softmax(F.linear(xb, Wr).float(), dim=-1)
                tw, ti = torch.topk(probs, TOP8, dim=-1)
                tw = tw / tw.sum(-1, keepdim=True)
                wn = torch.zeros(B, 256, dtype=act.dtype, device="cuda:0")
                wn.scatter_(1, ti, tw.to(act.dtype))
                target_all[s, st:en] = (
                    (act.view(B, 256, INTER) * wn[:, :, None]).reshape(B, NK) @ D_bf).float()
                del xb, xf, gx, ux, act, probs, tw, ti, wn

        # scalar s on train tokens
        num = den = 0.0
        for s in range(NS):
            sp = sparse0_all[s, :N_TR]
            tg = target_all[s, :N_TR]
            num += float((sp * tg).sum().item())
            den += float((sp * sp).sum().item())
        s_scalar = num / max(den, 1e-30)

        # sample0 cached ffn_sparse for sweep
        sp_s0 = torch.zeros(T, HIDDEN, dtype=torch.float32, device="cuda:0")
        sp_s0[:N_POS] = sparse0_all[0] * s_scalar

        # diff LS on 8x train
        diff_tr = torch.empty(NS * N_TR, HIDDEN, dtype=torch.float32, device="cuda:0")
        X_tr = torch.empty(NS * N_TR, HIDDEN, dtype=torch.float32, device="cuda:0")
        for s in range(NS):
            sl = slice(s * N_TR, (s + 1) * N_TR)
            diff_tr[sl] = target_all[s, :N_TR] - s_scalar * sparse0_all[s, :N_TR]
            X_tr[sl] = torch.from_numpy(np.array(X_mm[s, :N_TR])).to("cuda:0", torch.float32)
        W, b = fit_ridge(X_tr, diff_tr, LAMBDA_REL)
        Wg, bg = W.to("cuda:0"), b.to("cuda:0")

        # metrics train/val (flatten)
        sp_val = torch.cat([s_scalar * sparse0_all[s, N_TR:] for s in range(NS)], 0)
        tg_val = torch.cat([target_all[s, N_TR:] for s in range(NS)], 0)
        X_val = torch.cat([torch.from_numpy(np.array(X_mm[s, N_TR:N_POS])).to("cuda:0", torch.float32)
                           for s in range(NS)], 0)
        comb_val = sp_val + X_val @ Wg + bg
        sp_tr = torch.cat([s_scalar * sparse0_all[s, :N_TR] for s in range(NS)], 0)
        tg_tr = torch.cat([target_all[s, :N_TR] for s in range(NS)], 0)
        comb_tr = sp_tr + X_tr @ Wg + bg
        row = {"layer": l, "s_scalar": s_scalar, "min_top_score": float(min_top.item()),
               "sparse": {"train": out_metrics(sp_tr, tg_tr), "val": out_metrics(sp_val, tg_val)},
               "combine": {"train": out_metrics(comb_tr, tg_tr),
                           "val": out_metrics(comb_val, tg_val)},
               "time": round(time.time() - tl, 1)}
        OD = OUT / f"layer_{l:02d}"
        OD.mkdir(parents=True, exist_ok=True)
        np.save(OD / "sparse.npy", sp_s0.cpu().numpy().astype(np.float32))
        np.save(OD / "diff_W.npy", W.cpu().numpy().astype(np.float16))
        np.save(OD / "diff_b.npy", b.cpu().numpy().astype(np.float32))
        results[str(l)] = row
        RES.parent.mkdir(parents=True, exist_ok=True)
        RES.write_text(json.dumps(results, indent=2))
        print(f"layer {l:02d} s={s_scalar:.4f} sparse val rel={row['sparse']['val']['rel_norm']:.4f} "
              f"combine val rel={row['combine']['val']['rel_norm']:.4f} "
              f"cos={row['combine']['val']['cos']:.3f} t={row['time']}s", flush=True)

        del sparse0_all, target_all, D_f, down_norm, D_bf, G, U
        torch.cuda.empty_cache()

        # backprop through this normal layer to get grad_out for previous layer
        torch.set_grad_enabled(True)
        for s in range(NS):
            h_in = torch.from_numpy(np.array(hidden_in[l, s])).unsqueeze(0).to(
                "cuda:0", torch.bfloat16).requires_grad_(True)
            if layer.block_type == "full_attention":
                kv = torch.from_numpy(kv8[s][f"k{l}"]).to(torch.bfloat16).to("cuda:0")
                vv = torch.from_numpy(kv8[s][f"v{l}"]).to(torch.bfloat16).to("cuda:0")
                out = layer(h_in, position_embeddings=pe, attention_mask=m_full,
                            position_ids=text_pos, cache=FixedKV(kv, vv), use_cache=False)
            else:
                out = layer(h_in, position_embeddings=pe, attention_mask=m_lin,
                            position_ids=text_pos, cache=None, use_cache=False)
            gin = torch.autograd.grad(out, h_in, grad_outputs=grad_out[s].unsqueeze(0).to(torch.bfloat16))[0]
            grad_out[s] = gin.squeeze(0).float()
            del h_in, out, gin
        torch.set_grad_enabled(False)
        layer.to("cpu")
        torch.cuda.empty_cache()
        print(f"layer {l:02d} total {time.time()-tl:.1f}s elapsed {time.time()-t0:.1f}s", flush=True)
    print(f"ALL DONE {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
