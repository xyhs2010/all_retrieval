"""exam13 without silu: recompute diff = normal - sparse_nosilu by linear x->diff fit, then check FFN consistency."""
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
LAYERS = DATA / "moe_as_ivf/layers"
OUT_DEFAULT = DATA / "tune/exam13/weights"
OUT_SILU = DATA / "tune/exam13_silu/weights"
RES_DEFAULT = ROOT / "exam/tune/results/exam13_nosilu_diff.json"
RES_SILU = ROOT / "exam/tune/results/exam13_silu_diff.json"
HIDDEN, INTER, E, NK = 2048, 512, 256, 256 * 512
SPARSE_K = int(round(NK * 0.01))
SCALE = 1.0
N_ALL = 32 * 4096
RIDGE_REL = 0.3


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def fit_ridge(x_np, d_np, lam_rel=RIDGE_REL):
    x = torch.from_numpy(x_np).to("cuda", torch.float32)
    d = torch.from_numpy(d_np).to("cuda", torch.float32)
    mx, md = x.mean(0), d.mean(0)
    xc, dc = x - mx, d - md
    Cxx = (xc.T @ xc).double().cpu(); Cxy = (xc.T @ dc).double().cpu()
    del x, d, xc, dc; torch.cuda.empty_cache()
    lam = lam_rel * float(torch.trace(Cxx) / Cxx.shape[0])
    W = torch.linalg.solve(Cxx + lam * torch.eye(Cxx.shape[0], dtype=torch.float64), Cxy)
    b = md.double().cpu() - mx.double().cpu() @ W
    return W.float(), b.float()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="*")
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--silu", action="store_true")
    args = ap.parse_args()
    layers = args.layers if args.layers else list(range(40))
    OUT = OUT_SILU if args.silu else OUT_DEFAULT
    RES = RES_SILU if args.silu else RES_DEFAULT
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    e_of_k = torch.arange(NK, device="cuda") // INTER
    rng_tr = np.random.default_rng(12)
    tr_tok = rng_tr.permutation(np.arange(4096, N_ALL))[:args.tokens]
    rng_va = np.random.default_rng(123)
    va_tok = rng_va.permutation(N_ALL)[:256]
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for l in layers:
        t0 = time.time()
        key = f"model.language_model.layers.{l}.mlp"
        gu = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.float32)
        G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
        U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous(); del gu
        dw = get_tensor(idx, f"{key}.experts.down_proj").to("cuda", torch.float32)
        D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous(); del dw
        Wr = get_tensor(idx, f"{key}.gate.weight").to("cuda", torch.float32)
        Xmm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
        Xtr = np.ascontiguousarray(Xmm[tr_tok]).astype(np.float32)
        n = len(Xtr)
        diff_np = np.empty((n, HIDDEN), dtype=np.float32)
        with torch.inference_mode():
            for st in range(0, n, 128):
                en = min(st + 128, n)
                xb = torch.from_numpy(Xtr[st:en]).to("cuda", torch.float32)
                y = F.linear(xb, G); r = F.linear(xb, Wr); upx = F.linear(xb, U)
                probs = torch.softmax(r, dim=-1)
                tw, ti = torch.topk(probs, 8, dim=-1); tw = tw / tw.sum(-1, keepdim=True)
                wn = torch.zeros(xb.shape[0], E, dtype=torch.float32, device="cuda"); wn.scatter_(1, ti, tw)
                act_s = F.silu(y) * upx
                normal = ((act_s.view(xb.shape[0], E, INTER) * wn[:, :, None]).reshape(xb.shape[0], NK) @ D)
                p2 = probs.pow(2); p2 = p2 / p2.sum(-1, keepdim=True)
                score = SCALE * y + 2.0 * r[:, e_of_k]
                sel = torch.topk(score, SPARSE_K, dim=-1, largest=True, sorted=False).indices
                ws = torch.zeros(xb.shape[0], NK, dtype=torch.float32, device="cuda")
                ws.scatter_(1, sel, p2[:, e_of_k].gather(1, sel))
                sparse = ((act_s * ws) @ D) if args.silu else (((y * ws) * upx) @ D)
                diff_np[st:en] = (normal - sparse).cpu().numpy()
        W, b = fit_ridge(Xtr, diff_np)
        np.save(OUT / f"layer_{l:02d}_all_W.npy", W.half().numpy())
        np.save(OUT / f"layer_{l:02d}_all_b.npy", b.numpy())
        # evaluate consistency on 256 tokens
        Xva = np.ascontiguousarray(Xmm[va_tok]).astype(np.float32)
        xv = torch.from_numpy(Xva).to("cuda", torch.float32)
        with torch.inference_mode():
            y = F.linear(xv, G); r = F.linear(xv, Wr); upx = F.linear(xv, U)
            probs = torch.softmax(r, dim=-1)
            tw, ti = torch.topk(probs, 8, dim=-1); tw = tw / tw.sum(-1, keepdim=True)
            wn = torch.zeros(len(Xva), E, dtype=torch.float32, device="cuda"); wn.scatter_(1, ti, tw)
            act_sv = F.silu(y) * upx
            normal = ((act_sv.view(len(Xva), E, INTER) * wn[:, :, None]).reshape(len(Xva), NK) @ D)
            p2 = probs.pow(2); p2 = p2 / p2.sum(-1, keepdim=True)
            score = SCALE * y + 2.0 * r[:, e_of_k]
            sel = torch.topk(score, SPARSE_K, dim=-1, largest=True, sorted=False).indices
            ws = torch.zeros(len(Xva), NK, dtype=torch.float32, device="cuda")
            ws.scatter_(1, sel, p2[:, e_of_k].gather(1, sel))
            sparse = ((act_sv * ws) @ D) if args.silu else (((y * ws) * upx) @ D)
            diff_new = xv @ W.to("cuda") + b.to("cuda")
            def mt(pred):
                rel = float((pred - normal).norm() / normal.norm())
                cos = float(F.cosine_similarity(pred, normal, dim=-1).mean())
                return rel, cos
            r0, c0 = mt(sparse); r1, c1 = mt(sparse + diff_new)
        results[l] = {"nosilu_cos": c0, "nosilu_rel": r0, "newdiff_cos": c1, "newdiff_rel": r1}
        print(f"L{l:02d} ({time.time()-t0:.1f}s): sparse cos/rel={c0:.4f}/{r0:.4f} "
              f"+newdiff={c1:.4f}/{r1:.4f}", flush=True)
        del G, U, D, Wr, Xtr, diff_np, Xva
        torch.cuda.empty_cache()
    old = json.loads(RES.read_text()) if RES.exists() else {}
    old.update({str(k): v for k, v in results.items()})
    RES.write_text(json.dumps(old, indent=2))


if __name__ == "__main__":
    main()
