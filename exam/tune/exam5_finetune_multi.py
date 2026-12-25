"""exam5 with 6 samples: finetune layer39 gate1_w + diff linear term on gt logit."""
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
CACHE = DATA / "tune/cache_multi_6samples.npz"
GATE1 = DATA / "tune/exam3/layer_39_both_W.npy"
OUT = DATA / "tune/exam5"
METRICS = ROOT / "exam/tune/results/exam5_multi_metrics.json"

HIDDEN, INTER, NK = 2048, 512, 256 * 512
T = 1024
N_POS = T - 1


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def eval_val(x, h, shared, W1, u, D, gamma, lm_head, Wd, bd, targets, chunk=64):
    ranks = []
    soft = []
    with torch.inference_mode():
        for st in range(0, x.shape[0], chunk):
            en = min(st + chunk, x.shape[0])
            xb = x[st:en]
            t = F.linear(xb, W1)
            coeff = t * u[st:en]
            hidden = h[st:en] + shared[st:en] + coeff @ D + xb @ Wd + bd
            hn = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma
            logits = hn @ lm_head.T
            tgt = targets[st:en]
            tl = logits.gather(1, tgt[:, None])
            ranks.append((logits > tl).sum(1).cpu().numpy())
            soft.append((tl.squeeze(1) - torch.logsumexp(logits, dim=-1)).cpu().numpy())
    r = np.concatenate(ranks)
    s = np.concatenate(soft)
    return {"top1": float((r < 1).mean()), "mean_rank": float(r.mean()),
            "median_rank": float(np.median(r)), "soft_mean": float(s.mean()),
            "top128": float((r < 128).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    d = np.load(CACHE)
    tokens = d["tokens"]  # (S,T)
    S = tokens.shape[0]
    x_all = torch.from_numpy(d["x"][:, :N_POS].reshape(-1, HIDDEN)).to("cuda", torch.float32)
    h_all = torch.from_numpy(d["h"][:, :N_POS].reshape(-1, HIDDEN)).to("cuda", torch.float32)
    targets_all = torch.from_numpy(tokens[:, 1:].reshape(-1)).long().to("cuda")
    print(f"loaded {S} samples, tokens={x_all.shape[0]}", flush=True)

    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    gu = get_tensor(idx_w, f"{key}.experts.gate_up_proj")
    U = gu[:, INTER:].reshape(NK, HIDDEN).to("cuda", torch.float32)
    del gu
    dw = get_tensor(idx_w, f"{key}.experts.down_proj")
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).to("cuda", torch.float32)
    del dw
    sg = get_tensor(idx_w, f"{key}.shared_expert.gate_proj.weight").to("cuda", torch.float32)
    su = get_tensor(idx_w, f"{key}.shared_expert.up_proj.weight").to("cuda", torch.float32)
    sd = get_tensor(idx_w, f"{key}.shared_expert.down_proj.weight").to("cuda", torch.float32)
    sw = get_tensor(idx_w, f"{key}.shared_expert_gate.weight").to("cuda", torch.float32)
    with torch.no_grad():
        s_out = F.linear(F.silu(F.linear(x_all, sg)) * F.linear(x_all, su), sd)
        shared = torch.sigmoid(F.linear(x_all, sw)) * s_out
        u = F.linear(x_all, U)
        del sg, su, sd, sw, s_out, U
        torch.cuda.empty_cache()
    gamma = 1.0 + get_tensor(idx_w, "model.language_model.norm.weight").to("cuda", torch.float32)
    lm_head = get_tensor(idx_w, "lm_head.weight").to("cuda", torch.float32)
    W1_init = torch.from_numpy(np.load(GATE1).astype(np.float32)).to("cuda")

    per = S * N_POS
    val_start = (S - 1) * N_POS
    W1 = torch.nn.Parameter(W1_init)
    Wd = torch.nn.Parameter(torch.zeros(HIDDEN, HIDDEN, device="cuda"))
    bd = torch.nn.Parameter(torch.zeros(HIDDEN, device="cuda"))
    va = (slice(val_start, per),)
    before = eval_val(x_all[val_start:], h_all[val_start:], shared[val_start:], W1,
                      u[val_start:], D, gamma, lm_head, Wd, bd, targets_all[val_start:])
    print("before:", before, flush=True)

    opt = torch.optim.AdamW([W1, Wd, bd], lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        b = rng.integers(0, val_start, size=args.batch)
        bi = torch.from_numpy(b).long().to("cuda")
        xb = x_all[bi]
        t = F.linear(xb, W1)
        coeff = t * u[bi]
        hidden = h_all[bi] + shared[bi] + coeff @ D + xb @ Wd + bd
        hn = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma
        logits = hn @ lm_head.T
        loss = F.cross_entropy(logits, targets_all[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == 1:
            print(f"step {step} loss={loss.item():.4f} ({time.time() - t0:.1f}s)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            vm = eval_val(x_all[val_start:], h_all[val_start:], shared[val_start:], W1,
                          u[val_start:], D, gamma, lm_head, Wd, bd, targets_all[val_start:])
            print(f"  val@{step}: top1={vm['top1']:.4f} soft={vm['soft_mean']:.4f} "
                  f"mean={vm['mean_rank']:.1f}", flush=True)
        del t, coeff, hidden, hn, logits, loss
    after = eval_val(x_all[val_start:], h_all[val_start:], shared[val_start:], W1,
                     u[val_start:], D, gamma, lm_head, Wd, bd, targets_all[val_start:])
    print("after:", after, flush=True)
    row = {"samples": S, "steps": args.steps, "lr": args.lr, "batch": args.batch,
           "before": before, "after": after, "train_seconds": time.time() - t0}
    metrics = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    metrics[f"lr{args.lr}_steps{args.steps}"] = row
    METRICS.write_text(json.dumps(metrics, indent=2))
    if args.save:
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(OUT / f"layer39_multi_lr{args.lr}_steps{args.steps}_W.npy", W1.detach().half().cpu().numpy())
        np.save(OUT / f"layer39_multi_lr{args.lr}_steps{args.steps}_Wdiff.npy", Wd.detach().cpu().numpy())
        np.save(OUT / f"layer39_multi_lr{args.lr}_steps{args.steps}_bdiff.npy", bd.detach().cpu().numpy())


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    main()
