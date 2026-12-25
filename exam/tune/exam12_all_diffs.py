"""Compute exam11-style new diff (fit x->normal-C*ffn_log) for all 40 layers."""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
LAYERS = DATA / "moe_as_ivf/layers"
OUT = DATA / "tune/exam12/weights"
CALS = DATA / "tune/exam11_cals.json"
HIDDEN, INTER, E, NK = 2048, 512, 256, 256 * 512
N_ALL = 32 * 4096
E2 = math.exp(2.0)
SCALE = 1.0
RIDGE_REL = 0.3


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def f_piece(u):
    return torch.where(u <= 2.0, torch.exp(u.clamp(max=2.0)), E2 * (u - 1.0))


def fit_ridge(x_np, d_np, lam_rel):
    x = torch.from_numpy(x_np).to("cuda", torch.float32)
    d = torch.from_numpy(d_np).to("cuda", torch.float32)
    mx, md = x.mean(0), d.mean(0)
    xc, dc = x - mx, d - md
    Cxx = (xc.T @ xc).double().cpu()
    Cxy = (xc.T @ dc).double().cpu()
    del x, d, xc, dc
    torch.cuda.empty_cache()
    lam = lam_rel * float(torch.trace(Cxx) / Cxx.shape[0])
    W = torch.linalg.solve(Cxx + lam * torch.eye(Cxx.shape[0], dtype=torch.float64), Cxy)
    b = md.double().cpu() - mx.double().cpu() @ W
    return W.float(), b.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--layers", type=int, nargs="*")
    args = ap.parse_args()
    layers = args.layers if args.layers else list(range(40))
    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    cals = json.loads(CALS.read_text())
    e_of_k = torch.arange(NK, device="cuda") // INTER
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12)
    tr_tok = rng.permutation(np.arange(4096, N_ALL))[:args.tokens]
    for l in layers:
        t0 = time.time()
        key = f"model.language_model.layers.{l}.mlp"
        gu = get_tensor(idx_w, f"{key}.experts.gate_up_proj").to("cuda", torch.float32)
        G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
        U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous(); del gu
        dw = get_tensor(idx_w, f"{key}.experts.down_proj").to("cuda", torch.float32)
        D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous(); del dw
        Wr = get_tensor(idx_w, f"{key}.gate.weight").to("cuda", torch.float32)
        Xmm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
        Xtr = np.ascontiguousarray(Xmm[tr_tok]).astype(np.float32)
        C = float(cals[str(l)])
        n = len(Xtr)
        diff_np = np.empty((n, HIDDEN), dtype=np.float32)
        tt = time.time()
        with torch.inference_mode():
            for st in range(0, n, 128):
                en = min(st + 128, n)
                xb = torch.from_numpy(Xtr[st:en]).to("cuda", torch.float32)
                y = F.linear(xb, G); r = F.linear(xb, Wr); upx = F.linear(xb, U)
                re = r[:, e_of_k]
                fw = f_piece(SCALE * y + 2.0 * re)
                w = fw / fw.sum(dim=1, keepdim=True)
                lo = (w * upx) @ D
                probs = torch.softmax(r, dim=-1)
                tw, ti = torch.topk(probs, 8, dim=-1); tw = tw / tw.sum(-1, keepdim=True)
                wn = torch.zeros(xb.shape[0], E, dtype=torch.float32, device="cuda")
                wn.scatter_(1, ti, tw)
                act = F.silu(y) * upx
                no = ((act.view(xb.shape[0], E, INTER) * wn[:, :, None]).reshape(xb.shape[0], NK) @ D)
                diff_np[st:en] = (no - C * lo).cpu().numpy()
        t_diff = time.time() - tt
        W, b = fit_ridge(Xtr, diff_np, RIDGE_REL)
        with torch.inference_mode():
            xv = torch.from_numpy(Xtr[:1024]).to("cuda", torch.float32)
            dv = torch.from_numpy(diff_np[:1024]).to("cuda", torch.float32)
            pv = xv @ W.to("cuda") + b.to("cuda")
            rel = float((pv - dv).norm() / dv.norm())
            cos = float(F.cosine_similarity(pv, dv, dim=-1).mean())
        np.save(OUT / f"layer_{l:02d}_all_W.npy", W.half().numpy())
        np.save(OUT / f"layer_{l:02d}_all_b.npy", b.numpy())
        print(f"L{l:02d} C={C:.2f} diff={t_diff:.1f}s fit+eval total={time.time()-t0:.1f}s "
              f"rel={rel:.4f} cos={cos:.4f}", flush=True)
        del G, U, D, Wr, Xtr, diff_np
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
