"""exam4: gate1_proj = gate_proj * per-neuron scale (init exam0 scale), learnable scale + scale1, sparse softmax + ridge diff."""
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
OUT = DATA / "softmax/exam4"
HIDDEN, INTER, TOPK, NK = 2048, 512, 8, 256 * 512
SPARSE_K = int(round(NK * 0.01))
N_TOK, N_TR = 4096, 3584
LAMBDA_REL = 0.3


def gate1_dir(l):
    base = Path("/root/softmax_weights/exam0") if l < 20 else DATA / "softmax/exam0"
    return base / f"layer_{l:02d}"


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
    x_bf = torch.from_numpy(X).to("cuda", torch.bfloat16)
    xf_all = x_bf.float()
    target = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
    gate_x = torch.empty(N_TOK, NK, dtype=torch.float32, device="cuda")
    up_x = torch.empty(N_TOK, NK, dtype=torch.bfloat16, device="cuda")
    Gf = G.float()
    for st in range(0, N_TOK, chunk):
        en = min(st + chunk, N_TOK)
        xc = x_bf[st:en]
        n = en - st
        gx = F.linear(xf_all[st:en], Gf)
        gate_x[st:en] = gx
        ux = F.linear(xc, U)
        up_x[st:en] = ux
        act = F.silu(gx) * ux.float()
        probs = torch.softmax(F.linear(xc, Wr).float(), dim=-1)
        tw, ti = torch.topk(probs, TOPK, dim=-1)
        tw = tw / tw.sum(-1, keepdim=True)
        wn = torch.zeros(n, 256, dtype=act.dtype, device="cuda")
        wn.scatter_(1, ti, tw.to(act.dtype))
        target[st:en] = ((act.view(n, 256, INTER) * wn[:, :, None]).reshape(n, NK) @ D.float())
    del Gf
    return x_bf, target, gate_x, up_x


@torch.inference_mode()
def sparse_pred(gate_x, up_x, D, s, scale1, sl, chunk=256):
    out = torch.empty(sl.stop - sl.start, HIDDEN, dtype=torch.float32, device="cuda")
    for st in range(sl.start, sl.stop, chunk):
        en = min(st + chunk, sl.stop)
        logits = gate_x[st:en] * s
        vals, ii = torch.topk(logits, SPARSE_K, dim=-1, sorted=False)
        ws = torch.softmax(vals, -1)
        coef = torch.zeros_like(logits).scatter(1, ii, ws * scale1 * up_x[st:en].float().gather(1, ii))
        out[st - sl.start:en - sl.start] = coef @ D.float()
    return out


def out_metrics(pred, target):
    return {"rel_norm": (pred - target).pow(2).sum().item() / target.pow(2).sum().item(),
            "norm_ratio": (pred.pow(2).sum().item() / target.pow(2).sum().item()) ** 0.5,
            "cos": F.cosine_similarity(pred, target, dim=-1).mean().item()}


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
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-scale1", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    l = args.layer
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    X = np.load(LAYERS / f"layer_{l:02d}.npy")[0].astype(np.float32)
    meta0 = json.loads((gate1_dir(l) / "meta.json").read_text())
    G, U, D, Wr = load_layer_weights(l)
    x, target, gate_x, up_x = prepare(X, G, U, D, Wr)
    del G, U, Wr
    D = D.float()
    torch.cuda.empty_cache()
    s = torch.nn.Parameter(torch.full((NK,), float(meta0["scale"]), device="cuda", dtype=torch.float32))
    scale1 = torch.nn.Parameter(torch.tensor(float(meta0["scale1"]), device="cuda", dtype=torch.float32))
    tr, va = slice(0, N_TR), slice(N_TR, N_TOK)
    tgt_ms = target[tr].pow(2).mean().item()
    opt = torch.optim.AdamW([{"params": [s], "lr": args.lr},
                             {"params": [scale1], "lr": args.lr_scale1}], weight_decay=0.0)
    history = []
    best_val, best_state = float("inf"), None
    t0 = time.time()
    for step in range(args.steps + 1):
        if step > 0:
            torch.set_grad_enabled(True)
            opt.zero_grad(set_to_none=True)
            for st in range(tr.start, tr.stop, args.chunk):
                en = min(st + args.chunk, tr.stop)
                logits = gate_x[st:en] * s
                vals, ii = torch.topk(logits, SPARSE_K, dim=-1, sorted=False)
                ws = torch.softmax(vals, -1)
                coef = torch.zeros_like(logits).scatter(1, ii, ws * scale1 * up_x[st:en].float().gather(1, ii))
                pred = coef @ D
                loss = (pred - target[st:en]).pow(2).sum() / (tgt_ms * (tr.stop - tr.start) * HIDDEN)
                loss.backward()
            opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            torch.set_grad_enabled(False)
            with torch.inference_mode():
                tr_pred = sparse_pred(gate_x, up_x, D, s, scale1, tr, chunk=args.chunk)
                va_pred = sparse_pred(gate_x, up_x, D, s, scale1, va, chunk=args.chunk)
                tr_m = out_metrics(tr_pred, target[tr])
                va_m = out_metrics(va_pred, target[va])
            row = {"step": step, "scale1": float(scale1.item()), "train": tr_m, "val": va_m,
                   "s_mean": float(s.mean().item()), "time": round(time.time() - t0, 1)}
            history.append(row)
            print(f"layer {l:02d} step {step:3d} scale1={row['scale1']:.3f} "
                  f"train rel={tr_m['rel_norm']:.4f} cos={tr_m['cos']:.3f} | "
                  f"val rel={va_m['rel_norm']:.4f} nr={va_m['norm_ratio']:.3f} "
                  f"cos={va_m['cos']:.3f} t={time.time()-t0:.1f}s", flush=True)
            if va_m["rel_norm"] < best_val:
                best_val = va_m["rel_norm"]
                best_state = (s.detach().clone(), float(scale1.item()), step)
    bs, bs1, bstep = best_state
    # exam2 diff LS on train
    with torch.inference_mode():
        sp_tr = sparse_pred(gate_x, up_x, D, bs, bs1, tr, chunk=args.chunk)
    diff = (target[tr] - sp_tr).cpu().numpy()
    W, b = fit_ridge(X[:N_TR], diff, LAMBDA_REL)
    with torch.inference_mode():
        xf_tr = x[tr].float()
        xf_va = x[va].float()
        combine_tr = sp_tr + xf_tr @ W.to("cuda") + b.to("cuda")
        sp_va = sparse_pred(gate_x, up_x, D, bs, bs1, va, chunk=args.chunk)
        combine_va = sp_va + xf_va @ W.to("cuda") + b.to("cuda")
        res = {"args": vars(args), "best_step": bstep, "scale1": bs1,
               "sparse": {"train": out_metrics(sp_tr, target[tr]),
                          "val": out_metrics(sp_va, target[va])},
               "combine": {"train": out_metrics(combine_tr, target[tr]),
                           "val": out_metrics(combine_va, target[va])},
               "diff_fit": {"train": out_metrics(combine_tr - sp_tr, target[tr] - sp_tr),
                            "val": out_metrics(combine_va - sp_va, target[va] - sp_va)},
               "history": history}
    OUT.joinpath(f"layer_{l:02d}").mkdir(parents=True, exist_ok=True)
    OD = OUT / f"layer_{l:02d}"
    np.save(OD / "s.npy", bs.cpu().numpy().astype(np.float32))
    np.save(OD / "diff_W.npy", W.cpu().numpy().astype(np.float16))
    np.save(OD / "diff_b.npy", b.cpu().numpy().astype(np.float32))
    (OD / "meta.json").write_text(json.dumps({"layer": l, "scale1": bs1, "scale": meta0["scale"],
                                               "best_step": bstep}, indent=2))
    RES = ROOT / f"exam/softmax/results/exam4_layer{l:02d}.json"
    RES.write_text(json.dumps(res, indent=2))
    print(f"layer {l:02d} best step {bstep}: val sparse rel={res['sparse']['val']['rel_norm']:.4f} "
          f"combine rel={res['combine']['val']['rel_norm']:.4f} cos={res['combine']['val']['cos']:.3f}", flush=True)


if __name__ == "__main__":
    main()
