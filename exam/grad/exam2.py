"""grad exam2: per-token per-layer neuron weights w_i, layer39 single-layer test on 1024 tokens."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
CACHE = ROOT / "exam/tune/cache_sample0_1024.npz"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
N_TOK = 1023


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam2", type=float, default=0.0)
    ap.add_argument("--lam1", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--layer", type=int, default=39)
    ap.add_argument("--save", type=str, default="")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    d = np.load(CACHE)
    tokens = d["tokens"]
    h = torch.from_numpy(d["h"][:N_TOK]).to("cuda", torch.float32)
    x = torch.from_numpy(d["x"][:N_TOK]).to("cuda", torch.float32)
    tgt = torch.from_numpy(tokens[1:N_TOK + 1].astype(np.int64)).to("cuda")
    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    gu = get_tensor(idx_w, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu
    dw = get_tensor(idx_w, f"{key}.experts.down_proj").to("cuda", torch.bfloat16)
    D_bf = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    D = D_bf.float()
    del dw
    Wr = get_tensor(idx_w, f"{key}.gate.weight").to("cuda", torch.bfloat16)
    sg = get_tensor(idx_w, f"{key}.shared_expert.gate_proj.weight").to("cuda", torch.bfloat16)
    su = get_tensor(idx_w, f"{key}.shared_expert.up_proj.weight").to("cuda", torch.bfloat16)
    sd = get_tensor(idx_w, f"{key}.shared_expert.down_proj.weight").to("cuda", torch.bfloat16)
    sw = get_tensor(idx_w, f"{key}.shared_expert_gate.weight").to("cuda", torch.bfloat16)
    lm_head = get_tensor(idx_w, "lm_head.weight").to("cuda", torch.bfloat16)
    gamma = get_tensor(idx_w, "model.language_model.norm.weight").to("cuda", torch.float32) + 1.0

    w_norm = torch.empty(N_TOK, NK, dtype=torch.float32, device="cuda")
    target = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
    shared = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        for st in range(0, N_TOK, 256):
            en = min(st + 256, N_TOK)
            xb = x[st:en].to(torch.bfloat16)
            B = en - st
            gx = F.linear(xb, G)
            ux = F.linear(xb, U)
            probs = torch.softmax(F.linear(xb, Wr).float(), dim=-1)
            tw, ti = torch.topk(probs, 8, dim=-1)
            tw = tw / tw.sum(-1, keepdim=True)
            wn = torch.zeros(B, 256, dtype=torch.float32, device="cuda")
            wn.scatter_(1, ti, tw)
            act = F.silu(gx).float() * ux.float()
            wv = (wn[:, :, None] * act.view(B, 256, INTER)).reshape(B, NK)
            w_norm[st:en] = wv
            # normal target with bf16 path
            wn_bf = wn.to(torch.bfloat16)
            act_bf = F.silu(gx) * ux
            target[st:en] = ((act_bf.view(B, 256, INTER) * wn_bf[:, :, None]).reshape(B, NK) @ D_bf).float()
            sh = torch.sigmoid(F.linear(xb, sw)) * F.linear(
                F.silu(F.linear(xb, sg)) * F.linear(xb, su), sd)
            shared[st:en] = sh.float()
    del G, U, D_bf, sg, su, sd, sw
    torch.cuda.empty_cache()
    w = torch.nn.Parameter(w_norm.clone())
    print(f"init w: l1={w.abs().sum(-1).mean().item():.3f}", flush=True)

    def eval_and_metrics(W):
        with torch.inference_mode():
            ffn = W @ D
            l2 = (ffn - target).pow(2).sum(-1).mean().item()
            l1 = W.abs().sum(-1).mean().item()
            hidden = h + shared + ffn
            hb = hidden.to(torch.bfloat16)
            hf = hb.float()
            hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
            logits = F.linear(hn, lm_head).float()
            ce = F.cross_entropy(logits, tgt).item()
            tl = logits.gather(1, tgt[:, None])
            ranks = (logits > tl).sum(1)
            soft = tl.squeeze(1) - torch.logsumexp(logits, dim=-1)
            rel = (ffn - target).norm(dim=-1).mean().item() / target.norm(dim=-1).mean().item()
            cos = F.cosine_similarity(ffn, target, dim=-1).mean().item()
        return {"ce": ce, "l2": l2, "l1": l1, "rel_ffn": rel, "cos_ffn": cos,
                "top1": float((ranks < 1).float().mean().item()),
                "top10": float((ranks < 10).float().mean().item()),
                "mean_rank": float(ranks.float().mean().item()),
                "soft_logit": float(soft.mean().item())}

    before = eval_and_metrics(w)
    print("before:", before, flush=True)
    opt = torch.optim.AdamW([w], lr=args.lr, weight_decay=0.0)
    hist = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        ffn = w @ D
        hb = (h + shared + ffn).to(torch.bfloat16)
        hf = hb.float()
        hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
        logits = F.linear(hn, lm_head).float()
        loss_ce = F.cross_entropy(logits, tgt)
        loss_l2 = (ffn - target).pow(2).sum(-1).mean()
        loss_l1 = w.abs().sum(-1).mean()
        loss = loss_ce + args.lam2 * loss_l2 + args.lam1 * loss_l1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == 1 or step == args.steps:
            m = eval_and_metrics(w)
            row = {"step": step, "loss": float(loss.item()), **m,
                   "time": round(time.time() - t0, 1)}
            hist.append(row)
            print(f"step {step:3d} ce={m['ce']:.4f} l2={m['l2']:.4f} l1={m['l1']:.2f} "
                  f"ffn rel={m['rel_ffn']:.4f} cos={m['cos_ffn']:.3f} "
                  f"top1={m['top1']:.4f} soft={m['soft_logit']:.4f}", flush=True)
    def w_dist(W):
        with torch.no_grad():
            a = W.abs()
            vals = W.reshape(-1)[::64].float().cpu().numpy()
            qs = np.percentile(vals, [1, 25, 50, 75, 99])
            l1 = a.sum(-1)
            out = {
                "mean": float(vals.mean()), "std": float(vals.std()),
                "min": float(W.min().item()), "max": float(W.max().item()),
                "positive_frac": float((W > 0).float().mean().item()),
                "negative_frac": float((W < 0).float().mean().item()),
                "exact_zero_frac": float((W == 0).float().mean().item()),
                "abs_lt_1e-6_frac": float((a < 1e-6).float().mean().item()),
                "abs_lt_1e-4_frac": float((a < 1e-4).float().mean().item()),
                "abs_lt_1e-3_frac": float((a < 1e-3).float().mean().item()),
                "abs_lt_1e-2_frac": float((a < 1e-2).float().mean().item()),
                "q1_q25_q50_q75_q99": [float(x) for x in qs],
                "per_token_l1_mean": float(l1.mean().item()), "per_token_l1_std": float(l1.std().item()),
                "per_token_l1_q25_q50_q75": [float(x) for x in np.percentile(l1.cpu().numpy(), [25, 50, 75])],
                "per_token_nnz_abs_gt_1e-5_mean": float(((a > 1e-5).sum(1)).float().mean().item()),
                "per_token_nnz_abs_gt_1e-4_mean": float(((a > 1e-4).sum(1)).float().mean().item()),
            }
            return out
    res = {"args": vars(args), "before": before, "history": hist,
           "w_stats_before": w_dist(w_norm), "w_stats": w_dist(w.detach())}
    out = ROOT / f"exam/grad/exam2_layer39_lr{args.lr}_l2{args.lam2}_l1{args.lam1}.json"
    out.write_text(json.dumps(res, indent=2))
    print("w_stats_before:", json.dumps(res["w_stats_before"], indent=2), flush=True)
    print("w_stats:", json.dumps(res["w_stats"], indent=2), flush=True)
    if args.save:
        np.save(args.save, w.detach().cpu().numpy().astype(np.float16))


if __name__ == "__main__":
    main()
