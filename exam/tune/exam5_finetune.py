"""exam5: finetune exam3 gate1_w on last layer with ground-truth next-token logit loss."""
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
GATE1 = DATA / "tune/exam3/layer_39_both_W.npy"
OUT = DATA / "tune/exam5"
METRICS = ROOT / "exam/tune/results/exam5_metrics.json"

HIDDEN, INTER, NK = 2048, 512, 256 * 512
N_TOK = 1023


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def eval_model(x, h, shared, W1, u, D, gamma, lm_head, idx, Wd=None, bd=None, chunk=64):
    out = []
    with torch.inference_mode():
        for st in range(0, len(idx), chunk):
            ii = idx[st:st + chunk]
            xb = x[ii]
            t = F.linear(xb, W1)
            coeff = t * u[ii]
            hidden = h[ii] + shared[ii] + coeff @ D
            if Wd is not None:
                hidden = hidden + xb @ Wd + bd
            hn = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma
            logits = hn @ lm_head.T
            out.append(logits.float().cpu())
    return torch.cat(out, 0)


def metrics_from_logits(logits, tokens, idx):
    ranks = []
    soft = []
    for j, p in enumerate(idx):
        lg = logits[j]
        tgt = int(tokens[p + 1])
        tl = lg[tgt]
        ranks.append(int((lg > tl).sum()))
        soft.append(float((tl - torch.logsumexp(lg, dim=-1)).item()))
    r = np.array(ranks)
    s = np.array(soft)
    return {"top1": float((r < 1).mean()), "mean_rank": float(r.mean()),
            "median_rank": float(np.median(r)), "soft_mean": float(s.mean()),
            "top128": float((r < 128).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-tokens", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--diff-init", choices=["zero", "exam1"], default="zero")
    args = ap.parse_args()

    d = np.load(CACHE)
    tokens = d["tokens"]
    h_all = torch.from_numpy(d["h"][:N_TOK]).to("cuda", torch.float32)
    x_all = torch.from_numpy(d["x"][:N_TOK]).to("cuda", torch.float32)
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
        del sg, su, sd, sw, s_out
        torch.cuda.empty_cache()

    norm_w = get_tensor(idx_w, "model.language_model.norm.weight").to("cuda", torch.float32)
    gamma = 1.0 + norm_w
    lm_head = get_tensor(idx_w, "lm_head.weight").to("cuda", torch.float32)
    W1_init = torch.from_numpy(np.load(GATE1).astype(np.float32)).to("cuda")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(N_TOK)
    val_idx = torch.from_numpy(perm[:args.val_tokens]).long().to("cuda")
    tr_idx = torch.from_numpy(perm[args.val_tokens:]).long().to("cuda")

    if args.diff_init == "exam1":
        Wd_init = torch.from_numpy(np.load(DATA / "tune/exam1/weights/layer_39_all_W.npy").astype(np.float32)).to("cuda")
        bd_init = torch.from_numpy(np.load(DATA / "tune/exam1/weights/layer_39_all_b.npy").astype(np.float32)).to("cuda")
    else:
        Wd_init = torch.zeros(HIDDEN, HIDDEN, device="cuda", dtype=torch.float32)
        bd_init = torch.zeros(HIDDEN, device="cuda", dtype=torch.float32)
    W1 = torch.nn.Parameter(W1_init)
    Wd = torch.nn.Parameter(Wd_init)
    bd = torch.nn.Parameter(bd_init)

    def eval_w1(W, Wd_=None, bd_=None):
        logits = eval_model(x_all, h_all, shared, W, u, D, gamma, lm_head, val_idx, Wd_, bd_)
        return metrics_from_logits(logits, tokens, val_idx.cpu().numpy())

    before = eval_w1(W1_init, Wd, bd)
    print("before:", before, flush=True)
    opt = torch.optim.AdamW([W1, Wd, bd], lr=args.lr, weight_decay=0.0)
    rng_tr = np.random.default_rng(args.seed + 1)
    tr_np = tr_idx.cpu().numpy()
    t0 = time.time()
    for step in range(1, args.steps + 1):
        b = rng_tr.choice(tr_np, size=args.batch, replace=False)
        bi = torch.from_numpy(b).long().to("cuda")
        t = F.linear(x_all[bi], W1)
        coeff = t * u[bi]
        hidden = h_all[bi] + shared[bi] + coeff @ D + x_all[bi] @ Wd + bd
        hn = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma
        logits = hn @ lm_head.T
        tgt = torch.from_numpy(tokens[np.array(b) + 1]).long().to("cuda")
        loss = F.cross_entropy(logits, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == 1:
            print(f"step {step} loss={loss.item():.4f} ({time.time() - t0:.1f}s)", flush=True)
        del t, coeff, hidden, hn, logits, loss
    after = eval_w1(W1.detach(), Wd, bd)
    print("after:", after, flush=True)
    print(f"train {time.time() - t0:.1f}s", flush=True)
    row = {"steps": args.steps, "lr": args.lr, "batch": args.batch,
           "diff_init": args.diff_init,
           "before": before, "after": after, "train_seconds": time.time() - t0}
    metrics = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    metrics[f"layer39_lr{args.lr}_steps{args.steps}"] = row
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(metrics, indent=2))
    if args.save:
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(OUT / f"layer39_lr{args.lr}_steps{args.steps}_W.npy",
                W1.detach().half().cpu().numpy())
        np.save(OUT / f"layer39_lr{args.lr}_steps{args.steps}_Wdiff.npy",
                Wd.detach().cpu().numpy())
        np.save(OUT / f"layer39_lr{args.lr}_steps{args.steps}_bdiff.npy",
                bd.detach().cpu().numpy())


if __name__ == "__main__":
    main()
