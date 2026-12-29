"""exam2 on 8x data (layer39): sparse topk softmax from saved exam0-8x + ridge diff LS."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
C0 = DATA / "softmax/exam0_8x"
OUT = DATA / "softmax/exam2_8x/layer_39"
RES = ROOT / "exam/softmax/results/exam2_8x_layer39.json"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
SPARSE_K = int(round(NK * 0.01))
LAMBDA_REL = 0.3


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def sparse_pred(X, T, U, D, gate1, scale, scale1, chunk=256):
    out = torch.empty(len(X), HIDDEN, dtype=torch.float32, device="cuda")
    with torch.no_grad():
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


def fit_ridge(x, y, lam_rel=0.3):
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
    torch.backends.cuda.matmul.allow_tf32 = True
    Xtr = torch.from_numpy(np.array(np.load(C0 / "layer39_Xtr.npy"))).to("cuda", torch.float32)
    Xva = torch.from_numpy(np.array(np.load(C0 / "layer39_Xva.npy"))).to("cuda", torch.float32)
    T_all = np.load(C0 / "layer39_target.npy")
    Ttr = torch.from_numpy(T_all[:len(Xtr)]).to("cuda", torch.float32)
    Tva = torch.from_numpy(T_all[len(Xtr):]).to("cuda", torch.float32)
    meta = json.loads((C0 / "layer_39" / "meta.json").read_text())
    scale, scale1 = meta["scale"], meta["scale1"]
    gate1 = torch.from_numpy(np.load(C0 / "layer_39" / "gate1_proj.npy")).to("cuda")
    if gate1.dtype == torch.float16:
        gate1 = gate1.float()
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    gu = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu
    dw = get_tensor(idx, f"{key}.experts.down_proj").to("cuda", torch.bfloat16)
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().float()
    del dw
    torch.cuda.empty_cache()
    sp_tr = sparse_pred(Xtr, Ttr, U, D, gate1, scale, scale1)
    sp_va = sparse_pred(Xva, Tva, U, D, gate1, scale, scale1)
    diff = (Ttr - sp_tr).cpu().numpy()
    W, b = fit_ridge(Xtr, diff, LAMBDA_REL)
    Wg, bg = W.to("cuda"), b.to("cuda")
    comb_tr = sp_tr + Xtr @ Wg + bg
    comb_va = sp_va + Xva @ Wg + bg
    res = {"scale": scale, "scale1": scale1,
           "sparse": {"train": out_metrics(sp_tr, Ttr), "val": out_metrics(sp_va, Tva)},
           "combine": {"train": out_metrics(comb_tr, Ttr), "val": out_metrics(comb_va, Tva)},
           "diff_fit": {"train": out_metrics(comb_tr - sp_tr, Ttr - sp_tr),
                        "val": out_metrics(comb_va - sp_va, Tva - sp_va)}}
    print(json.dumps(res, indent=2), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "diff_W.npy", W.cpu().numpy().astype(np.float16))
    np.save(OUT / "diff_b.npy", b.cpu().numpy().astype(np.float32))
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
