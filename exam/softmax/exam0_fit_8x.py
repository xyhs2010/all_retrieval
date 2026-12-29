"""exam0+exam2 on 8x data for one layer: 8 samples (3584 train/512 val each), mini-batch training."""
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
OUT0 = DATA / "softmax/exam0_8x"
OUT2 = DATA / "softmax/exam2_8x"
RES0 = ROOT / "exam/softmax/results"
HIDDEN, INTER, TOPK, NK = 2048, 512, 8, 256 * 512
SPARSE_K = int(round(NK * 0.01))
N_SAMPLES = 8
TOK_S, N_TR_S, N_VA_S = 4096, 3584, 512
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
def evaluate(X, T, U, D, gate1, scale, scale1, chunk=256):
    p2 = t2 = err2 = cossum = 0.0
    for st in range(0, len(X), chunk):
        en = min(st + chunk, len(X))
        xb = X[st:en]
        up_x = F.linear(xb.to(torch.bfloat16), U).float()
        w = torch.softmax(F.linear(xb, gate1) * scale, dim=-1)
        pred = scale1 * ((w * up_x) @ D)
        t = T[st:en]
        p2 += pred.pow(2).sum().item()
        t2 += t.pow(2).sum().item()
        err2 += (pred - t).pow(2).sum().item()
        cossum += F.cosine_similarity(pred, t, dim=-1).sum().item()
    return {"rel_norm": err2 / t2, "norm_ratio": (p2 / t2) ** 0.5, "cos": cossum / len(X)}


@torch.no_grad()
def sparse_pred(X, U, D, gate1, scale, scale1, chunk=256):
    out = torch.empty(len(X), HIDDEN, dtype=torch.float32, device="cuda")
    for st in range(0, len(X), chunk):
        en = min(st + chunk, len(X))
        xb = X[st:en]
        up_x = F.linear(xb.to(torch.bfloat16), U).float()
        logits = F.linear(xb, gate1)
        vals, ii = torch.topk(logits, SPARSE_K, dim=-1, sorted=False)
        ws = torch.softmax(vals * scale, -1)
        coef = torch.zeros_like(logits).scatter(1, ii, ws * scale1 * up_x.gather(1, ii))
        out[st:en] = coef @ D
    return out


def out_metrics(pred, target):
    return {"rel_norm": (pred - target).pow(2).sum().item() / target.pow(2).sum().item(),
            "norm_ratio": (pred.pow(2).sum().item() / target.pow(2).sum().item()) ** 0.5,
            "cos": F.cosine_similarity(pred, target, dim=-1).mean().item()}


def fit_ridge(x, y, lam_rel):
    if not torch.is_tensor(x):
        x = torch.from_numpy(x).to("cuda", torch.float32)
    if not torch.is_tensor(y):
        y = torch.from_numpy(y).to("cuda", torch.float32)
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    Cxx = (xc.T @ xc).double().cpu()
    Cxy = (xc.T @ yc).double().cpu()
    lam = lam_rel * float(torch.trace(Cxx) / Cxx.shape[0])
    W = torch.linalg.solve(Cxx + lam * torch.eye(Cxx.shape[0], dtype=torch.float64), Cxy)
    b = my.double().cpu() - mx.double().cpu() @ W
    return W.float(), b.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-scale1", type=float, default=0.1)
    ap.add_argument("--scale-init", type=float, default=1.5)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    l = args.layer
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    mm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r")
    X_tr_np = np.stack([mm[s, :N_TR_S] for s in range(N_SAMPLES)]).reshape(-1, HIDDEN).astype(np.float32)
    X_va_np = np.stack([mm[s, N_TR_S:TOK_S] for s in range(N_SAMPLES)]).reshape(-1, HIDDEN).astype(np.float32)
    X_all = torch.from_numpy(np.concatenate([X_tr_np, X_va_np])).to("cuda", torch.float32)
    n_tr = len(X_tr_np)
    del X_tr_np, X_va_np
    G, U, D, Wr = load_layer_weights(l)
    gate1 = torch.nn.Parameter(G.float().contiguous())
    target = torch.empty(len(X_all), HIDDEN, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        for st in range(0, len(X_all), args.chunk):
            en = min(st + args.chunk, len(X_all))
            xb = X_all[st:en].to(torch.bfloat16)
            n = en - st
            gx = F.linear(xb, G)
            ux = F.linear(xb, U)
            act = F.silu(gx) * ux
            probs = torch.softmax(F.linear(xb, Wr).float(), dim=-1)
            tw, ti = torch.topk(probs, TOPK, dim=-1)
            tw = tw / tw.sum(-1, keepdim=True)
            wn = torch.zeros(n, 256, dtype=act.dtype, device="cuda")
            wn.scatter_(1, ti, tw.to(act.dtype))
            target[st:en] = ((act.view(n, 256, INTER) * wn[:, :, None]).reshape(n, NK) @ D).float()
    del G, Wr
    D = D.float()
    torch.cuda.empty_cache()
    X_tr, X_va = X_all[:n_tr], X_all[n_tr:]
    T_tr, T_va = target[:n_tr], target[n_tr:]
    meta_path = OUT0 / f"layer_{l:02d}" / "meta.json"
    history = []
    if args.reuse and meta_path.exists():
        meta0 = json.loads(meta_path.read_text())
        del gate1
        torch.cuda.empty_cache()
        bg = torch.from_numpy(np.load(meta_path.parent / "gate1_proj.npy")).to("cuda")
        if bg.dtype == torch.float16:
            bg = bg.float()
        bs, bs1 = meta0["scale"], meta0["scale1"]
        bstep, best_rel = meta0.get("best_step"), meta0.get("best_val_rel")
        print(f"layer {l:02d} reuse saved exam0: step={bstep} scale1={bs1:.3f}", flush=True)
    else:
        scale = torch.nn.Parameter(torch.tensor(args.scale_init, device="cuda"))
        with torch.no_grad():
            s1_init = F.linear(X_tr[:512], gate1).abs().mean().item()
        scale1 = torch.nn.Parameter(torch.tensor(s1_init, device="cuda"))
        print(f"layer {l:02d} prep done {time.time()-t0:.1f}s s1_init={s1_init:.4f} n_tr={n_tr}", flush=True)
        opt = torch.optim.AdamW([{"params": [gate1, scale], "lr": args.lr},
                                 {"params": [scale1], "lr": args.lr_scale1}], weight_decay=0.0)
        tgt_ms = T_tr.pow(2).mean().item()
        rng = np.random.default_rng(args.seed)
        best_rel, best_state = float("inf"), None
        for step in range(args.steps + 1):
            if step > 0:
                torch.set_grad_enabled(True)
                bi = torch.from_numpy(rng.integers(0, n_tr, size=args.batch)).to("cuda")
                opt.zero_grad(set_to_none=True)
                for st in range(0, args.batch, args.chunk):
                    en = min(st + args.chunk, args.batch)
                    bidx = bi[st:en]
                    xb = X_tr[bidx]
                    tb = T_tr[bidx]
                    up_x = F.linear(xb.to(torch.bfloat16), U).float()
                    w = torch.softmax(F.linear(xb, gate1) * scale, dim=-1)
                    pred = scale1 * ((w * up_x) @ D)
                    loss = (pred - tb).pow(2).sum() / (tgt_ms * args.batch * HIDDEN)
                    loss.backward()
                opt.step()
            if step % args.eval_every == 0 or step == args.steps:
                torch.set_grad_enabled(False)
                tr_m = evaluate(X_tr[::28][:1024], T_tr[::28][:1024], U, D, gate1, scale, scale1)
                va_m = evaluate(X_va, T_va, U, D, gate1, scale, scale1)
                row = {"step": step, "scale1": float(scale1.item()), "train1k": tr_m, "val": va_m,
                       "time": round(time.time() - t0, 1)}
                history.append(row)
                print(f"layer {l:02d} step {step:3d} scale1={row['scale1']:.3f} "
                      f"tr1k rel={tr_m['rel_norm']:.4f} cos={tr_m['cos']:.3f} | "
                      f"val rel={va_m['rel_norm']:.4f} nr={va_m['norm_ratio']:.3f} "
                      f"cos={va_m['cos']:.3f} t={time.time()-t0:.1f}s", flush=True)
                if va_m["rel_norm"] < best_rel:
                    best_rel = va_m["rel_norm"]
                    best_state = (gate1.detach().clone(), float(scale.item()),
                                  float(scale1.item()), step)
        bg, bs, bs1, bstep = best_state
        OD0 = OUT0 / f"layer_{l:02d}"
        OD0.mkdir(parents=True, exist_ok=True)
        np.save(OD0 / "gate1_proj.npy", bg.cpu().numpy().astype(np.float16))
        meta = {"layer": l, "scale": bs, "scale1": bs1, "best_step": bstep, "best_val_rel": best_rel,
                "args": vars(args)}
        (OD0 / "meta.json").write_text(json.dumps(meta, indent=2))
        res0 = {"meta": meta, "history": history}
        (RES0 / f"exam0_8x_layer{l:02d}.json").write_text(json.dumps(res0, indent=2))
        print(f"layer {l:02d} exam0 saved best step {bstep} val rel={best_rel:.4f} scale1={bs1:.3f}", flush=True)

    # exam2: sparse + ridge diff on 8x train
    torch.set_grad_enabled(False)
    sp_tr = sparse_pred(X_tr, U, D, bg, bs, bs1)
    sp_va = sparse_pred(X_va, U, D, bg, bs, bs1)
    diff = (T_tr - sp_tr).cpu().numpy()
    W, b = fit_ridge(X_tr, diff, LAMBDA_REL)
    Wg, bgd = W.to("cuda"), b.to("cuda")
    comb_tr = sp_tr + X_tr @ Wg + bgd
    comb_va = sp_va + X_va @ Wg + bgd
    res2 = {"scale": bs, "scale1": bs1,
            "sparse": {"train": out_metrics(sp_tr, T_tr), "val": out_metrics(sp_va, T_va)},
            "combine": {"train": out_metrics(comb_tr, T_tr), "val": out_metrics(comb_va, T_va)},
            "diff_fit": {"train": out_metrics(comb_tr - sp_tr, T_tr - sp_tr),
                         "val": out_metrics(comb_va - sp_va, T_va - sp_va)}}
    OD2 = OUT2 / f"layer_{l:02d}"
    OD2.mkdir(parents=True, exist_ok=True)
    np.save(OD2 / "diff_W.npy", W.cpu().numpy().astype(np.float16))
    np.save(OD2 / "diff_b.npy", b.cpu().numpy().astype(np.float32))
    (RES0 / f"exam2_8x_layer{l:02d}.json").write_text(json.dumps(res2, indent=2))
    print(f"layer {l:02d} exam2 done: sparse val rel={res2['sparse']['val']['rel_norm']:.4f} "
          f"combine val rel={res2['combine']['val']['rel_norm']:.4f} "
          f"cos={res2['combine']['val']['cos']:.3f} total={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
