"""exam0 (softmax): train gate1_proj + scale on layer39 sample0 (4096 tokens, 3584/512 split)."""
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
N_EXPERTS, INTER, HIDDEN, TOPK = 256, 512, 2048, 8
NK = N_EXPERTS * INTER
SPARSE_K = int(round(NK * 0.01))
LAYER = 39
N_TOK, N_VAL = 4096, 512
LAMBDA_REL = 0.3


def load_layer_weights(l):
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = f"model.language_model.layers.{l}.mlp"

    def get(name):
        with safe_open(str(MODEL / idx[name]), framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    gu = get(f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu
    D = get(f"{key}.experts.down_proj").to("cuda", torch.bfloat16).permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    Wr = get(f"{key}.gate.weight").to("cuda", torch.bfloat16)
    return G, U, D, Wr


@torch.no_grad()
def prepare(X, G, U, D, Wr, chunk=256):
    x = torch.from_numpy(X).to("cuda", torch.bfloat16)
    target = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
    up_x = torch.empty(N_TOK, NK, dtype=torch.float32, device="cuda")
    for st in range(0, N_TOK, chunk):
        en = min(st + chunk, N_TOK)
        xc = x[st:en]
        n = xc.shape[0]
        gx = F.linear(xc, G)
        ux = F.linear(xc, U)
        up_x[st:en] = ux.float()
        act = F.silu(gx) * ux
        probs = torch.softmax(F.linear(xc, Wr).float(), dim=-1)
        tw, ti = torch.topk(probs, TOPK, dim=-1)
        tw = tw / tw.sum(-1, keepdim=True)
        wn = torch.zeros(n, N_EXPERTS, dtype=act.dtype, device="cuda")
        wn.scatter_(1, ti, tw.to(act.dtype))
        target[st:en] = ((act.view(n, N_EXPERTS, INTER) * wn[:, :, None]).reshape(n, NK) @ D).float()
    return x, target, up_x


@torch.inference_mode()
def evaluate(x, target, up_x, D, gate1, scale, scale1, sl, chunk=256):
    p_norm2 = t_norm2 = err2 = cos_sum = 0.0
    n = sl.stop - sl.start
    for st in range(sl.start, sl.stop, chunk):
        en = min(st + chunk, sl.stop)
        xc = x[st:en].float()
        w = torch.softmax(F.linear(xc, gate1) * scale, dim=-1)
        pred = scale1 * ((w * up_x[st:en]) @ D)
        t = target[st:en]
        p_norm2 += pred.pow(2).sum().item()
        t_norm2 += t.pow(2).sum().item()
        err2 += (pred - t).pow(2).sum().item()
        cos_sum += F.cosine_similarity(pred, t, dim=-1).sum().item()
    return {"rel_norm": err2 / t_norm2, "norm_ratio": (p_norm2 / t_norm2) ** 0.5,
            "cos": cos_sum / n}


def out_metrics(pred, target, sl):
    p, t = pred[sl], target[sl]
    return {"rel_norm": (p - t).pow(2).sum().item() / t.pow(2).sum().item(),
            "norm_ratio": (p.pow(2).sum().item() / t.pow(2).sum().item()) ** 0.5,
            "cos": F.cosine_similarity(p, t, dim=-1).mean().item()}


def fit_ridge(x_np, d_np, lam_rel):
    x = torch.from_numpy(x_np).to("cuda", torch.float32)
    d = torch.from_numpy(d_np).to("cuda", torch.float32)
    mx, md = x.mean(0), d.mean(0)
    xc, dc = x - mx, d - md
    Cxx = (xc.T @ xc).double().cpu()
    Cxy = (xc.T @ dc).double().cpu()
    lam = lam_rel * float(torch.trace(Cxx) / Cxx.shape[0])
    W = torch.linalg.solve(Cxx + lam * torch.eye(Cxx.shape[0], dtype=torch.float64), Cxy)
    b = md.double().cpu() - mx.double().cpu() @ W
    return W.float(), b.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=LAYER)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--scale-init", type=float, default=1.5)
    ap.add_argument("--init", choices=["gate", "router"], default="gate")
    ap.add_argument("--scale1-init", type=float, default=-1.0)
    ap.add_argument("--lr-scale1", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    l = args.layer
    base = Path("/root/softmax_weights/exam0") if l < 20 else DATA / "softmax/exam0"
    OUT = base / f"layer_{l:02d}"
    RES = ROOT / f"exam/softmax/results/exam0_fit_layer{l:02d}.json"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)

    X = np.load(LAYERS / f"layer_{l:02d}.npy")[0].astype(np.float32)
    G, U, D, Wr = load_layer_weights(l)
    gate1 = torch.nn.Parameter(G.float().contiguous())
    if args.init == "router":
        with torch.no_grad():
            xs = torch.from_numpy(X[:N_TOK - N_VAL]).to("cuda", torch.bfloat16)
            c = torch.zeros(N_EXPERTS, dtype=torch.float64, device="cuda")
            for st in range(0, len(xs), 512):
                c += torch.exp(F.linear(xs[st:st + 512], Wr).float()).double().sum(0)
            c = (c / len(xs)).float()
            print(f"router c: min={c.min().item():.4f} mean={c.mean().item():.4f} "
                  f"max={c.max().item():.4f}", flush=True)
            c = c / c.mean()
            gate1.mul_(c.repeat_interleave(INTER)[:, None])
    x, target, up_x = prepare(X, G, U, D, Wr)
    D = D.float()
    del G, U, Wr
    torch.cuda.empty_cache()
    scale = torch.nn.Parameter(torch.tensor(args.scale_init, dtype=torch.float32, device="cuda"))
    s1_init = args.scale1_init
    if s1_init < 0:
        with torch.no_grad():
            xs_tr = x[:N_TOK - N_VAL].float()
            s1_init = F.linear(xs_tr[:512], gate1).abs().mean().item()
    print(f"scale1 init = {s1_init:.4f}", flush=True)
    scale1 = torch.nn.Parameter(torch.tensor(s1_init, dtype=torch.float32, device="cuda"))

    tr = slice(0, N_TOK - N_VAL)
    va = slice(N_TOK - N_VAL, N_TOK)
    tgt_ms = target[tr].pow(2).mean().item()
    tr_ids = list(range(tr.start, tr.stop, args.chunk))

    opt = torch.optim.AdamW([{"params": [gate1, scale], "lr": args.lr},
                             {"params": [scale1], "lr": args.lr_scale1}], weight_decay=0.0)
    metrics = {"args": vars(args), "history": []}
    best_rel, best_state = float("inf"), None
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        for st in tr_ids:
            en = min(st + args.chunk, tr.stop)
            xc = x[st:en].float()
            t = target[st:en]
            w = torch.softmax(F.linear(xc, gate1) * scale, dim=-1)
            pred = scale1 * ((w * up_x[st:en]) @ D)
            loss = (pred - t).pow(2).sum() / (tgt_ms * (tr.stop - tr.start) * HIDDEN)
            loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == args.steps - 1:
            ev = evaluate(x, target, up_x, D, gate1, scale, scale1, va)
            tr_ev = evaluate(x, target, up_x, D, gate1, scale, scale1, slice(0, N_VAL))
            row = {"step": step, "scale": float(scale.item()), "scale1": float(scale1.item()),
                   "train": tr_ev, "val": ev,
                   "time": round(time.time() - t0, 1)}
            metrics["history"].append(row)
            print(f"step {step:4d} scale={float(scale.item()):.4f} scale1={float(scale1.item()):.3f} "
                  f"train rel={tr_ev['rel_norm']:.4f} cos={tr_ev['cos']:.3f} | "
                  f"val rel={ev['rel_norm']:.4f} nr={ev['norm_ratio']:.3f} "
                  f"cos={ev['cos']:.3f} t={time.time() - t0:.1f}s", flush=True)
            if ev["rel_norm"] < best_rel:
                best_rel = ev["rel_norm"]
                best_state = (gate1.detach().clone(), float(scale.item()),
                              float(scale1.item()), step)
            RES.parent.mkdir(parents=True, exist_ok=True)
            RES.write_text(json.dumps(metrics, indent=2))
    bg, bs, bs1, bstep = best_state
    np.save(OUT / "gate1_proj.npy", bg.cpu().numpy().astype(np.float16))
    (OUT / "meta.json").write_text(json.dumps({"layer": l, "scale": bs, "scale1": bs1,
                                               "best_step": bstep, "best_val_rel": best_rel,
                                               "args": vars(args)}, indent=2))
    print(f"layer {l:02d} saved best step {bstep}: val rel_norm={best_rel:.4f} "
          f"scale1={bs1:.3f}", flush=True)

    # exam2: sparse topk softmax + ridge diff fit on train split
    with torch.inference_mode():
        sparse = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
        for st in range(0, N_TOK, args.chunk):
            en = min(st + args.chunk, N_TOK)
            logits = F.linear(x[st:en].float(), bg)
            vals, idx = torch.topk(logits, SPARSE_K, dim=-1)
            ws = torch.softmax(vals * bs, dim=-1)
            coef = torch.zeros_like(logits)
            coef.scatter_(1, idx, ws * bs1 * up_x[st:en].gather(1, idx))
            sparse[st:en] = coef @ D
    diff = (target - sparse).cpu().numpy()
    W, b = fit_ridge(X[:tr.stop], diff[:tr.stop], LAMBDA_REL)
    Wg, bg_ = W.to("cuda"), b.to("cuda")
    combine = sparse + x.float() @ Wg + bg_
    res2 = {"sparse": {"train": out_metrics(sparse, target, tr), "val": out_metrics(sparse, target, va)},
            "combine": {"train": out_metrics(combine, target, tr), "val": out_metrics(combine, target, va)},
            "diff_fit": {"train": out_metrics(combine - sparse, target - sparse, tr),
                         "val": out_metrics(combine - sparse, target - sparse, va)}}
    OD = DATA / f"softmax/exam2/layer_{l:02d}"
    OD.mkdir(parents=True, exist_ok=True)
    np.save(OD / "diff_W.npy", W.cpu().numpy().astype(np.float16))
    np.save(OD / "diff_b.npy", b.cpu().numpy().astype(np.float32))
    (ROOT / f"exam/softmax/results/exam2_layer{l:02d}.json").write_text(json.dumps(res2, indent=2))
    print(f"layer {l:02d} exam2 val: sparse rel={res2['sparse']['val']['rel_norm']:.4f} "
          f"cos={res2['sparse']['val']['cos']:.3f} | combine rel={res2['combine']['val']['rel_norm']:.4f} "
          f"cos={res2['combine']['val']['cos']:.3f}", flush=True)


if __name__ == "__main__":
    main()
