"""exam1: fit diff = ffn_normal_routed - ffn_sparse_routed from x with ridge least squares."""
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
OUT = DATA / "tune/exam1"
METRICS = ROOT / "exam/tune/results/exam1_metrics.json"

N_LAYERS, N_EXPERTS, INTER, HIDDEN, TOPK = 40, 256, 512, 2048, 8
NK = N_EXPERTS * INTER
SPARSE_K = int(round(NK * 0.01))
N_ALL_TOKENS = 32 * 4096


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def compute_layer(l, X_np, token_idx, idx, chunk=256):
    key = f"model.language_model.layers.{l}.mlp"
    gu = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu
    dw = get_tensor(idx, f"{key}.experts.down_proj").to("cuda", torch.bfloat16)
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    del dw
    Wr = get_tensor(idx, f"{key}.gate.weight").to("cuda", torch.bfloat16)

    N = len(token_idx)
    diff = np.empty((N, HIDDEN), dtype=np.float32)
    with torch.inference_mode():
        for st in range(0, N, chunk):
            en = min(st + chunk, N)
            ids = token_idx[st:en]
            x_np = np.ascontiguousarray(X_np[ids])
            x = torch.from_numpy(x_np).to("cuda", torch.bfloat16)
            n = x.shape[0]
            gate_x = F.linear(x, G)
            up_x = F.linear(x, U)
            act = F.silu(gate_x) * up_x
            del up_x
            router_logits = F.linear(x, Wr)
            probs = torch.softmax(router_logits.float(), dim=-1)
            # normal top8 routed
            tw, ti = torch.topk(probs, TOPK, dim=-1)
            tw = tw / tw.sum(-1, keepdim=True)
            w_norm = torch.zeros(n, N_EXPERTS, dtype=act.dtype, device="cuda")
            w_norm.scatter_(1, ti, tw.to(act.dtype))
            norm_out = (act.view(n, N_EXPERTS, INTER) * w_norm[:, :, None]).reshape(n, NK) @ D
            # sparse topk by importance p^2 * gate_x
            p2 = probs.pow(2)
            p2 = p2 / p2.sum(-1, keepdim=True)
            imp = gate_x.view(n, N_EXPERTS, INTER).float() * p2[:, :, None]
            del gate_x
            sel = torch.topk(imp.reshape(n, NK), SPARSE_K, dim=-1, largest=True, sorted=False).indices
            del imp
            w_sparse = torch.zeros(n, NK, dtype=act.dtype, device="cuda")
            ew = p2.gather(1, sel // INTER).to(act.dtype)
            w_sparse.scatter_(1, sel, ew)
            sparse_out = (act * w_sparse) @ D
            diff[st:en] = (norm_out - sparse_out).float().cpu().numpy()
            del act, w_norm, w_sparse, norm_out, sparse_out, probs, p2
            torch.cuda.empty_cache()
    del G, U, D, Wr
    torch.cuda.empty_cache()
    return diff


def fit_ridge(x_np, d_np, lam_rel):
    # torch float32 GPU accum -> float64 solve
    x = torch.from_numpy(x_np).to("cuda", torch.float32)
    d = torch.from_numpy(d_np).to("cuda", torch.float32)
    mx = x.mean(0)
    md = d.mean(0)
    xc = x - mx
    dc = d - md
    Cxx = (xc.T @ xc).double().cpu()
    Cxy = (xc.T @ dc).double().cpu()
    del x, d, xc, dc
    torch.cuda.empty_cache()
    lam = lam_rel * float(torch.trace(Cxx) / Cxx.shape[0])
    A = Cxx + lam * torch.eye(Cxx.shape[0], dtype=torch.float64)
    W = torch.linalg.solve(A, Cxy)
    b = md.double().cpu() - mx.double().cpu() @ W
    return W.float(), b.float()


def eval_fit(x_np, d_np, W, b):
    x = torch.from_numpy(x_np).to("cuda", torch.float32)
    d = torch.from_numpy(d_np).to("cuda", torch.float32)
    pred = x @ W.to("cuda") + b.to("cuda")
    err = (pred - d).norm()
    rel = err / d.norm().clamp_min(1e-12)
    cos = F.cosine_similarity(pred, d, dim=-1).mean()
    return float(rel), float(cos)


def param_metrics(W1, W2):
    a = W1.reshape(-1).double()
    b = W2.reshape(-1).double()
    cos = (a @ b) / (a.norm() * b.norm()).clamp_min(1e-12)
    rel = (a - b).norm() / ((a.norm() + b.norm()) / 2).clamp_min(1e-12)
    return float(cos), float(rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="*")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--lambda-rel", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    layers = args.layers if args.layers else list(range(N_LAYERS))

    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    rng = np.random.default_rng(args.seed)
    token_idx = rng.permutation(N_ALL_TOKENS)[:args.tokens]
    half = args.tokens // 2
    metrics = json.loads(METRICS.read_text()) if METRICS.exists() else {}

    for l in layers:
        t0 = time.time()
        Xmm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r").reshape(N_ALL_TOKENS, HIDDEN)
        X_sel = np.ascontiguousarray(Xmm[token_idx]).astype(np.float32)
        t_load = time.time() - t0
        t1 = time.time()
        D_sel = compute_layer(l, Xmm, token_idx, idx, args.chunk)
        t_diff = time.time() - t1
        t1 = time.time()
        W_A, b_A = fit_ridge(X_sel[:half], D_sel[:half], args.lambda_rel)
        W_B, b_B = fit_ridge(X_sel[half:], D_sel[half:], args.lambda_rel)
        W_all, b_all = fit_ridge(X_sel, D_sel, args.lambda_rel)
        t_fit = time.time() - t1
        rel_ab, cos_ab = eval_fit(X_sel[:half], D_sel[:half], W_A, b_A)
        rel_ba, cos_ba = eval_fit(X_sel[half:], D_sel[half:], W_B, b_B)
        rel_test_a, cos_test_a = eval_fit(X_sel[half:], D_sel[half:], W_A, b_A)
        rel_test_b, cos_test_b = eval_fit(X_sel[:half], D_sel[:half], W_B, b_B)
        pcos, prel = param_metrics(W_A, W_B)
        row = {
            "layer": l, "tokens": args.tokens, "lambda_rel": args.lambda_rel,
            "diff_abs_mean": float(np.abs(D_sel).mean()),
            "train_rel_A": rel_ab, "train_cos_A": cos_ab,
            "train_rel_B": rel_ba, "train_cos_B": cos_ba,
            "val_rel_A": rel_test_a, "val_cos_A": cos_test_a,
            "val_rel_B": rel_test_b, "val_cos_B": cos_test_b,
            "param_cos_AB": pcos, "param_rel_diff_AB": prel,
            "time_load": t_load, "time_diff": t_diff, "time_fit": t_fit,
        }
        metrics[str(l)] = row
        METRICS.parent.mkdir(parents=True, exist_ok=True)
        METRICS.write_text(json.dumps(metrics, indent=2))
        print(f"layer {l:02d} load={t_load:.1f}s diff={t_diff:.1f}s fit={t_fit:.1f}s | "
              f"val rel A/B={rel_test_a:.4f}/{rel_test_b:.4f} cos={cos_test_a:.4f}/{cos_test_b:.4f} | "
              f"W cos={pcos:.4f} rel={prel:.4f}", flush=True)
        if not args.no_save:
            wdir = out / "weights"
            wdir.mkdir(parents=True, exist_ok=True)
            for tag, W, b in (("A", W_A, b_A), ("B", W_B, b_B), ("all", W_all, b_all)):
                np.save(wdir / f"layer_{l:02d}_{tag}_W.npy", W.numpy().astype(np.float16))
                np.save(wdir / f"layer_{l:02d}_{tag}_b.npy", b.numpy().astype(np.float32))
        del X_sel, D_sel, W_A, W_B, W_all
        torch.cuda.empty_cache()


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    main()
