"""exam3: learn gate1_w so topk(linear(gate1_w,x)) matches teacher importance topk."""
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
LAYERS = DATA / "moe_as_ivf/layers"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
OUT = DATA / "tune/exam3"
METRICS = ROOT / "exam/tune/results/exam3_metrics.json"

N_LAYERS, N_EXPERTS, INTER, HIDDEN = 40, 256, 512, 2048
NK = N_EXPERTS * INTER
N_ALL_TOKENS = 32 * 4096
SPARSE_K = int(round(NK * 0.01))


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def teacher_topk(X_sel, G, Wr, k, neg, chunk=128):
    n = len(X_sel)
    pos = np.empty((n, k), dtype=np.int32)
    negs = np.empty((n, neg), dtype=np.int32) if neg > 0 else None
    with torch.inference_mode():
        for st in range(0, n, chunk):
            en = min(st + chunk, n)
            x = torch.from_numpy(X_sel[st:en]).to("cuda", torch.bfloat16)
            nn = x.shape[0]
            gate_x = F.linear(x, G)
            probs = torch.softmax(F.linear(x, Wr).float(), dim=-1)
            p2 = probs.pow(2)
            p2 = p2 / p2.sum(-1, keepdim=True)
            imp = gate_x.view(nn, N_EXPERTS, INTER).float() * p2[:, :, None]
            idx = torch.topk(imp.reshape(nn, NK), k + neg, dim=-1, largest=True, sorted=True).indices
            pos[st:en] = idx[:, :k].cpu().numpy()
            if neg > 0:
                negs[st:en] = idx[:, k:k + neg].cpu().numpy()
    return pos, negs


def expert_init_c(X_sel, Wr, chunk=256):
    a_sum = torch.zeros(N_EXPERTS, dtype=torch.float64, device="cuda")
    n = len(X_sel)
    with torch.inference_mode():
        for st in range(0, n, chunk):
            en = min(st + chunk, n)
            x = torch.from_numpy(X_sel[st:en]).to("cuda", torch.bfloat16)
            p = torch.softmax(F.linear(x, Wr).float(), dim=-1)
            a = p.pow(2)
            a = a / a.sum(-1, keepdim=True)
            a_sum += a.double().sum(0)
    return (a_sum / n).float()


def eval_student(X_sel, print_idx, W1, chunk=128):
    n = len(X_sel)
    idx_stu = np.empty_like(print_idx)
    with torch.inference_mode():
        for st in range(0, n, chunk):
            en = min(st + chunk, n)
            x = torch.from_numpy(X_sel[st:en]).to("cuda", torch.float32)
            t = F.linear(x, W1)
            idx_stu[st:en] = torch.topk(t, print_idx.shape[1], dim=-1, largest=True, sorted=True).indices.cpu().numpy()
    k = print_idx.shape[1]
    recall = np.empty(n, dtype=np.float32)
    top1 = np.empty(n, dtype=np.float32)
    top10 = np.empty(n, dtype=np.float32)
    for st in range(0, n, 64):
        en = min(st + 64, n)
        tch = print_idx[st:en]
        stu = idx_stu[st:en]
        mask = torch.zeros(en - st, NK, dtype=torch.bool, device="cuda")
        mask.scatter_(1, torch.from_numpy(tch).to("cuda").long(), True)
        recall[st:en] = mask.gather(1, torch.from_numpy(stu).to("cuda").long()).float().mean(1).cpu().numpy()
        top1[st:en] = (stu[:, 0] == tch[:, 0]).astype(np.float32)
        top10[st:en] = mask.gather(1, torch.from_numpy(stu[:, :10]).to("cuda").long()).float().mean(1).cpu().numpy()
    return {"recall_at_k": float(recall.mean()), "top1_match": float(top1.mean()),
            "top10_recall": float(top10.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=39)
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--val-tokens", type=int, default=512)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=0.0)
    ap.add_argument("--neg", type=int, default=256)
    ap.add_argument("--loss", choices=["ce", "pair", "both"], default="both")
    ap.add_argument("--init", choices=["gate", "expert_mean"], default="expert_mean")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = f"model.language_model.layers.{args.layer}.mlp"
    gu = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    del gu
    Wr = get_tensor(idx, f"{key}.gate.weight").to("cuda", torch.bfloat16)

    rng = np.random.default_rng(args.seed)
    token_idx = rng.permutation(N_ALL_TOKENS)[:args.tokens]
    Xmm = np.load(LAYERS / f"layer_{args.layer:02d}.npy", mmap_mode="r").reshape(N_ALL_TOKENS, HIDDEN)
    X_sel = np.ascontiguousarray(Xmm[token_idx])  # fp16

    nval = args.val_tokens
    tr_idx = np.arange(nval, args.tokens)
    va_idx = np.arange(nval)
    t0 = time.time()
    pos, negs = teacher_topk(X_sel, G, Wr, SPARSE_K, args.neg if args.loss != "ce" else 0)
    print(f"teacher topk ready ({time.time() - t0:.1f}s)", flush=True)

    if args.init == "expert_mean":
        c = expert_init_c(X_sel[tr_idx], Wr)
        print(f"expert c stats: min={c.min().item():.6g} mean={c.mean().item():.6g} max={c.max().item():.6g}", flush=True)
    else:
        c = None
    del Wr
    W1_init = G.float().clone()
    if c is not None:
        W1_init.view(N_EXPERTS, INTER, HIDDEN).mul_(c[:, None, None].to(W1_init.device))
    del G
    W1 = torch.nn.Parameter(W1_init)
    print(f"init={args.init} W1 shape={tuple(W1.shape)} params={W1.numel() / 1e6:.1f}M", flush=True)

    init_metrics = eval_student(X_sel[va_idx], pos[va_idx], W1)
    print("init val:", init_metrics, flush=True)

    opt = torch.optim.AdamW([W1], lr=args.lr, weight_decay=0.0)
    pos_t = torch.from_numpy(pos).to("cuda").long()
    neg_t = torch.from_numpy(negs).to("cuda").long() if negs is not None else None
    rng_tr = np.random.default_rng(args.seed + 1)
    t_train = time.time()
    loss_val = 0.0
    for step in range(1, args.steps + 1):
        b_idx = tr_idx[rng_tr.integers(0, len(tr_idx), size=args.batch)]
        xb = torch.from_numpy(X_sel[b_idx]).to("cuda", torch.float32)
        t = F.linear(xb, W1)  # (B, NK) fp32
        p = pos_t[b_idx]
        lse = torch.logsumexp(t / args.temp, dim=-1)
        pos_mean = t.gather(1, p).mean(-1) / args.temp
        if args.loss in ("ce", "both"):
            loss_ce = (lse - pos_mean).mean()
        else:
            loss_ce = torch.zeros((), device="cuda")
        if args.loss in ("pair", "both") and neg_t is not None:
            ps = t.gather(1, p)
            ns = t.gather(1, neg_t[b_idx])
            loss_pair = F.softplus((ns - ps.mean(-1, keepdim=True) + args.margin) / args.temp).mean()
        else:
            loss_pair = torch.zeros((), device="cuda")
        loss = loss_ce + loss_pair
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        loss_val = float(loss.item())
        if step % 50 == 0 or step == 1:
            print(f"step {step:4d} loss={loss_val:.4f} ce={float(loss_ce):.4f} "
                  f"pair={float(loss_pair):.4f} ({time.time() - t_train:.1f}s)", flush=True)
        del t
    t_loss = time.time() - t_train
    val_metrics = eval_student(X_sel[va_idx], pos[va_idx], W1.detach())
    print("norm val:", val_metrics, flush=True)
    print(f"train time {t_loss:.1f}s ({t_loss / args.steps:.3f}s/step)", flush=True)

    row = {"layer": args.layer, "tokens": args.tokens, "steps": args.steps,
           "lr": args.lr, "loss": args.loss, "temp": args.temp, "margin": args.margin,
           "init": args.init, "init_metrics": init_metrics, "trained": val_metrics, "train_seconds": t_loss}
    metrics = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    metrics[f"layer_{args.layer}_{args.loss}_lr{args.lr}_steps{args.steps}"] = row
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(metrics, indent=2))
    if args.save:
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(OUT / f"layer_{args.layer:02d}_{args.loss}_W.npy", W1.detach().half().cpu().numpy())


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    main()
