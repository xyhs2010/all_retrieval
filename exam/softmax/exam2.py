"""exam2: topk-softmax ffn_sm_sparse + ridge-fitted diff vs ffn_normal (layer39 sample0)."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
LAYERS = DATA / "moe_as_ivf/layers"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
W0 = DATA / "softmax/exam0"
OUT = DATA / "softmax/exam2"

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


@torch.no_grad()
def ffn_sm(x, up_x, D, gate1, scale, scale1, sparse_k=None, chunk=256):
    out = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
    for st in range(0, N_TOK, chunk):
        en = min(st + chunk, N_TOK)
        logits = F.linear(x[st:en].float(), gate1)
        if sparse_k is None:
            w = torch.softmax(logits * scale, dim=-1)
            out[st:en] = scale1 * ((w * up_x[st:en]) @ D)
        else:
            vals, idx = torch.topk(logits, sparse_k, dim=-1)
            w = torch.softmax(vals * scale, dim=-1)
            coef = torch.zeros_like(logits)
            coef.scatter_(1, idx, w * scale1 * up_x[st:en].gather(1, idx))
            out[st:en] = coef @ D
    return out


def metrics(pred, target, sl):
    p, t = pred[sl], target[sl]
    err2 = (p - t).pow(2).sum().item()
    return {"rel_norm": err2 / t.pow(2).sum().item(),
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
    torch.backends.cuda.matmul.allow_tf32 = True
    X = np.load(LAYERS / f"layer_{LAYER:02d}.npy")[0].astype(np.float32)
    G, U, D, Wr = load_layer_weights(LAYER)
    D = D.float()
    x, target, up_x = prepare(X, G, U, D.bfloat16(), Wr)
    del G, U, Wr
    gate1 = torch.from_numpy(np.load(W0 / "gate1_proj.npy")).to("cuda")
    meta = json.loads((W0 / "meta.json").read_text())
    scale, scale1 = meta["scale"], meta["scale1"]

    tr, va = slice(0, N_TOK - N_VAL), slice(N_TOK - N_VAL, N_TOK)
    dense = ffn_sm(x, up_x, D, gate1, scale, scale1)
    sparse = ffn_sm(x, up_x, D, gate1, scale, scale1, sparse_k=SPARSE_K)
    diff = (target - sparse).cpu().numpy()
    W, b = fit_ridge(X[:N_TOK - N_VAL], diff[:N_TOK - N_VAL], LAMBDA_REL)
    Wg, bg = W.to("cuda"), b.to("cuda")
    combine = sparse + x.float() @ Wg + bg
    diff_hat = x.float() @ Wg + bg
    results = {
        "config": {"layer": LAYER, "sparse_k": SPARSE_K, "lambda_rel": LAMBDA_REL,
                   "scale": scale, "scale1": scale1},
        "dense": {"train": metrics(dense, target, tr), "val": metrics(dense, target, va)},
        "sparse": {"train": metrics(sparse, target, tr), "val": metrics(sparse, target, va)},
        "combine": {"train": metrics(combine, target, tr), "val": metrics(combine, target, va)},
        "diff_fit": {"train": metrics(diff_hat, target - sparse, tr),
                     "val": metrics(diff_hat, target - sparse, va)},
    }
    print(json.dumps(results, indent=2), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "diff_W.npy", W.cpu().numpy().astype(np.float16))
    np.save(OUT / "diff_b.npy", b.cpu().numpy().astype(np.float32))
    out = ROOT / "exam/softmax/results/exam2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
