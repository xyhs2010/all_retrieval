"""Build the last-layer lm-linear dataset for sample0 (first 1024 tokens, N=128 incl. gt)."""
import argparse
import json
import shutil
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

SEQ_LEN = 1024
N = 128
HIDDEN, INTER, TOPK, K = 2048, 512, 8, 256 * 512
N_LAYERS = 40
OUT = ROOT / "data/lm_linear"
CLUSTERS = ROOT / "exam/ivf_inference/results/clusters"


def forward_capture(model):
    lm = model.model.language_model
    lm_head = model.lm_head
    layers = lm.layers
    R.to_gpu(lm, lm_head, layers)

    cap = {}
    layer = layers[-1]

    def hook(mod, inp, out):
        cap["h"] = inp[0].detach().cpu()
        cap["x"] = out.detach().cpu()

    handle = layer.post_attention_layernorm.register_forward_hook(hook)
    tokens = np.load(R.TOKENS)[0, :SEQ_LEN]
    ids = torch.from_numpy(tokens).long().unsqueeze(0)
    with torch.inference_mode():
        hidden = lm.embed_tokens(ids.to("cuda:0"))
        T = hidden.shape[1]
        full_pos = torch.arange(T, device="cuda:0").view(1, 1, -1).expand(4, 1, -1)
        text_pos = full_pos[0]
        pe_gpu = lm.rotary_emb(hidden, full_pos[1:])
        mask_kwargs = {"config": lm.config, "inputs_embeds": hidden, "attention_mask": None,
                       "cache": None, "position_ids": text_pos}
        masks = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
        }
        masks = {k: (None if v is None else v.to("cpu")) for k, v in masks.items()}
        pe_cache, pos_cache = {}, {}
        for l, decoder in enumerate(layers):
            dev = "cuda:0" if l < R.N_GPU_LAYERS else "cpu"
            if dev not in pe_cache:
                pe_cache[dev] = tuple(t.to(dev) for t in pe_gpu)
                pos_cache[dev] = text_pos.to(dev)
            hidden = decoder(hidden.to(dev), position_embeddings=pe_cache[dev],
                             attention_mask=masks[decoder.block_type],
                             position_ids=pos_cache[dev], cache=None, use_cache=False)
    handle.remove()
    R.layers_to_cpu(layers)
    return lm, lm_head, layers, hidden[0], cap["h"][0], cap["x"][0], tokens


def pick_topn(logits, gt, n_top):
    top = logits.topk(n_top, dim=-1).indices
    has_gt = (top == gt[:, None]).any(-1)
    if (~has_gt).any():
        rows = (~has_gt).nonzero().flatten()
        top[rows, -1] = gt[rows]
    pos = (top == gt[:, None]).long().argmax(-1)
    swap = (pos != 0).nonzero().flatten()
    if swap.numel():
        tmp = top[swap, 0].clone()
        top[swap, 0] = top[swap, pos[swap]]
        top[swap, pos[swap]] = tmp
    return top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(R.MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    print(f"loaded in {time.time() - t0:.1f}s", flush=True)
    _inf = torch.inference_mode()
    _inf.__enter__()

    lm, lm_head, layers, z, h, x, tokens = forward_capture(model)
    n_all = tokens.shape[0] - 1
    n = min(n_all, args.limit) if args.limit else n_all
    z = z[:n + 1].to("cuda:0")
    h = h[:n].to("cuda:0")
    x = x[:n].to("cuda:0")
    tokens_np = tokens[:n + 1]

    # Normal logits (with final RMSNorm) and topN indices.
    top_idx = np.empty((n, N), dtype=np.int32)
    normal_top = np.empty((n, N), dtype=np.float32)
    with torch.inference_mode():
        z_norm = lm.norm(z)
        for st in range(0, n, 128):
            en = min(st + 128, n)
            logits = lm_head(z_norm[st:en]).float()
            gt = torch.from_numpy(tokens_np[st + 1:en + 1]).to("cuda:0").long()
            idx = pick_topn(logits, gt, N)
            top_idx[st:en] = idx.cpu().numpy()
            normal_top[st:en] = logits.gather(1, idx).cpu().numpy()
    del z_norm
    print(f"topN picked in {time.time() - t0:.1f}s", flush=True)
    t0 = time.time()

    # Last-layer weights and captured activations on GPU.
    layer = layers[-1]
    layer.to("cuda:0")
    mlp = layer.mlp
    gu = mlp.experts.gate_up_proj.detach()
    gate = gu[:, :INTER].reshape(K, HIDDEN)
    up = gu[:, INTER:].reshape(K, HIDDEN)
    dw = mlp.experts.down_proj.detach()
    down = dw.permute(0, 2, 1).reshape(K, HIDDEN).float()
    del dw
    gamma = (1.0 + lm.norm.weight).float()
    d_scaled = (down * gamma).contiguous()  # (K, H) fp32
    del down
    lm_w = lm_head.weight.detach()

    with torch.inference_mode():
        up_x = F.linear(x, up).float()
        barew = F.silu(F.linear(x, gate)).float()
        shared = torch.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
        shared = shared.float()
        router_probs = torch.softmax(F.linear(x, mlp.gate.weight), dtype=torch.float, dim=-1)
        rw, ri = torch.topk(router_probs, TOPK, dim=-1)
        rw = rw / rw.sum(-1, keepdim=True)

    np.save(out / "topN_idx.npy", top_idx)
    np.save(out / "normal_top_logits.npy", normal_top)
    np.save(out / "router_topk.npy", ri.cpu().numpy().astype(np.int16))
    np.save(out / "router_w.npy", router_probs.half().cpu().numpy())

    barew_half = barew.half().cpu().numpy()
    np.save(out / "barew.npy", barew_half)
    c_half = np.empty((n, N), dtype=np.float16)
    base_path = out / "base.npy"
    base_mm = np.lib.format.open_memmap(base_path, mode="w+", dtype=np.float16,
                                        shape=(n, N, K))

    h_plus_shared = (gamma * (h + shared)).float()
    barew_g = barew_half.astype(np.float32)
    router_idx_np = ri.cpu().numpy()
    router_w_np = rw.half().cpu().numpy().astype(np.float32)

    order_exact = []  # validation using fp32 before fp16 cast
    order_saved = []
    rhos_exact = []
    rhos_saved = []
    rel_err_exact = []
    rel_err_saved = []

    for p in range(n):
        if p % 100 == 0:
            print(f"token {p}/{n} ({time.time() - t0:.1f}s)", flush=True)
        idx = torch.from_numpy(top_idx[p]).to("cuda:0").long()
        lm_i = lm_w[idx].float()  # (N, H)
        c = lm_i @ h_plus_shared[p]
        base = (lm_i @ d_scaled.T) * up_x[p]  # (N, K) fp32
        base_half = base.half()
        base_mm[p] = base_half.cpu().numpy()
        c_half[p] = c.half().cpu().numpy()

        # neuron weights from saved-precision router/barew
        w = torch.zeros(K, dtype=torch.float32, device="cuda:0")
        ew = torch.from_numpy(router_w_np[p]).to("cuda:0")
        ei = torch.from_numpy(router_idx_np[p].astype(np.int64)).to("cuda:0")
        bw = torch.from_numpy(barew_g[p]).to("cuda:0").view(256, INTER)
        wv = torch.zeros(256, INTER, dtype=torch.float32, device="cuda:0")
        wv[ei] = ew[:, None] * bw[ei]
        w = wv.reshape(K)
        recon_exact = c + base @ w
        recon_saved = c.half().float() + base_half.float() @ w
        normal = torch.from_numpy(normal_top[p]).to("cuda:0")
        for tag, recon, res_l, rhos_l, rel_l in (
            ("exact", recon_exact, order_exact, rhos_exact, rel_err_exact),
            ("saved", recon_saved, order_saved, rhos_saved, rel_err_saved),
        ):
            o_r = torch.argsort(recon)
            o_n = torch.argsort(normal)
            res_l.append(float(torch.equal(o_r, o_n)))
            # Spearman on 128 values
            rr = torch.argsort(torch.argsort(recon)).float()
            rn = torch.argsort(torch.argsort(normal)).float()
            rr -= rr.mean(); rn -= rn.mean()
            rhos_l.append(float((rr * rn).sum() / (rr.norm() * rn.norm()).clamp_min(1e-12)))
            # relative residual after best scalar fit (normal should be recon / rms)
            alpha = (recon * normal).sum() / recon.square().sum().clamp_min(1e-12)
            rel_l.append(float((alpha * recon - normal).norm() / normal.norm().clamp_min(1e-12)))
        del base, base_half, lm_i, c

    base_mm.flush()
    del base_mm
    np.save(out / "C.npy", c_half)

    # clustering labels for layer 39 (dead neurons -1)
    labels_alive = np.load(CLUSTERS / "layer_39_labels.npy")
    idx_alive = np.load(CLUSTERS / "layer_39_idx.npy")
    cluster_full = np.full(K, -1, dtype=np.int16)
    cluster_full[idx_alive] = labels_alive
    np.save(out / "cluster_labels.npy", cluster_full)
    shutil.copyfile(CLUSTERS / "layer_39_centers.npy", out / "cluster_centers.npy")

    val = {
        "exact": {
            "order_match": float(np.mean(order_exact)),
            "spearman_mean": float(np.mean(rhos_exact)),
            "rel_err_mean": float(np.mean(rel_err_exact)),
        },
        "saved_fp16": {
            "order_match": float(np.mean(order_saved)),
            "spearman_mean": float(np.mean(rhos_saved)),
            "rel_err_mean": float(np.mean(rel_err_saved)),
        },
    }
    meta = {
        "sample": 0, "seq_len": SEQ_LEN, "n_tokens": n, "N": N,
        "layer": N_LAYERS - 1, "base_shape": [n, N, K], "base_dtype": "float16",
        "formula": "C_i=sum_j lm_ij*gamma_j*(h_j+shared_j); "
                   "base_ik=sum_j lm_ij*gamma_j*down_kj*(up_k.x); "
                   "barew_k=silu(gate_k.x); logit=C+sum_k router_k*barew_k*base_ik",
        "note": "final RMSNorm denominator omitted; residual h and MLP input x both actual.",
        "validation": val,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(val, indent=2), flush=True)
    print("saved", out, f"({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
