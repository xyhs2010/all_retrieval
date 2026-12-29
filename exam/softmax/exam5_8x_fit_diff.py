"""exam5 8x: fit diff LS for dense no-topk ffn (reuse exam4_8x scale/scale1)."""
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
EX4 = DATA / "softmax/exam4_8x"
OUT = DATA / "softmax/exam5_8x"
RES = ROOT / "exam/softmax/results"
HIDDEN, INTER, TOPK, NK = 2048, 512, 8, 256 * 512
N_SAMPLES = 8
TOK_S, N_TR_S = 4096, 3584
LAMBDA_REL = 0.3


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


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


@torch.no_grad()
def dense_pred(X, U, D, Gf, s, scale1, chunk=128):
    out = torch.empty(len(X), HIDDEN, dtype=torch.float32, device="cuda")
    for st in range(0, len(X), chunk):
        en = min(st + chunk, len(X))
        xb = X[st:en]
        up_x = F.linear(xb.to(torch.bfloat16), U).float()
        w = torch.softmax(F.linear(xb, Gf) * s, dim=-1)
        out[st:en] = (w * scale1 * up_x) @ D
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--chunk", type=int, default=256)
    args = ap.parse_args()
    l = args.layer
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    t0 = time.time()
    mm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r")
    X_tr_np = np.stack([mm[s, :N_TR_S] for s in range(N_SAMPLES)]).reshape(-1, HIDDEN).astype(np.float32)
    X_va_np = np.stack([mm[s, N_TR_S:TOK_S] for s in range(N_SAMPLES)]).reshape(-1, HIDDEN).astype(np.float32)
    n_tr = len(X_tr_np)
    X_tr = torch.from_numpy(X_tr_np).to("cuda", torch.float32)
    X_va = torch.from_numpy(X_va_np).to("cuda", torch.float32)
    X_all = torch.cat([X_tr, X_va])
    del X_tr_np, X_va_np
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = f"model.language_model.layers.{l}.mlp"
    gu = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu
    dw = get_tensor(idx, f"{key}.experts.down_proj").to("cuda", torch.bfloat16)
    D_bf = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    del dw
    Wr = get_tensor(idx, f"{key}.gate.weight").to("cuda", torch.bfloat16)
    target = torch.empty(len(X_all), HIDDEN, dtype=torch.float32, device="cuda")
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
        target[st:en] = ((act.view(n, 256, INTER) * wn[:, :, None]).reshape(n, NK) @ D_bf).float()
    del Wr, G
    Gf = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)[:, :INTER]
    Gf = Gf.reshape(NK, HIDDEN).contiguous().float()
    D = D_bf.float()
    T_tr, T_va = target[:n_tr], target[n_tr:]
    s = torch.from_numpy(np.load(EX4 / f"layer_{l:02d}" / "s.npy")).to("cuda")
    scale1 = float(json.loads((EX4 / f"layer_{l:02d}" / "meta.json").read_text())["scale1"])
    sp_tr = dense_pred(X_tr, U, D, Gf, s, scale1)
    sp_va = dense_pred(X_va, U, D, Gf, s, scale1)
    W, b = fit_ridge(X_tr, (T_tr - sp_tr).cpu().numpy(), LAMBDA_REL)
    Wg, bg = W.to("cuda"), b.to("cuda")
    comb_tr = sp_tr + X_tr @ Wg + bg
    comb_va = sp_va + X_va @ Wg + bg
    res = {"layer": l, "scale1": scale1,
           "dense": {"train": out_metrics(sp_tr, T_tr), "val": out_metrics(sp_va, T_va)},
           "combine": {"train": out_metrics(comb_tr, T_tr), "val": out_metrics(comb_va, T_va)},
           "diff_fit": {"train": out_metrics(comb_tr - sp_tr, T_tr - sp_tr),
                        "val": out_metrics(comb_va - sp_va, T_va - sp_va)},
           "time": round(time.time() - t0, 1)}
    OD = OUT / f"layer_{l:02d}"
    OD.mkdir(parents=True, exist_ok=True)
    np.save(OD / "diff_W.npy", W.cpu().numpy().astype(np.float16))
    np.save(OD / "diff_b.npy", b.cpu().numpy().astype(np.float32))
    (RES / f"exam5_8x_diff_layer{l:02d}.json").write_text(json.dumps(res, indent=2))
    print(f"layer {l:02d} exam5 diff done: dense val rel={res['dense']['val']['rel_norm']:.4f} "
          f"combine val rel={res['combine']['val']['rel_norm']:.4f} "
          f"cos={res['combine']['val']['cos']:.3f} t={res['time']}s", flush=True)


if __name__ == "__main__":
    main()
