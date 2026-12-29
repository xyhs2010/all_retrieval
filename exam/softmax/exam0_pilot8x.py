"""exam0 8x-data pilot: layer39, 8 samples (3584 train / 512 val each), mini-batch training."""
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
CACHE_DIR = DATA / "softmax/exam0_8x"
HIDDEN, INTER, TOPK, NK = 2048, 512, 8, 256 * 512
LAYER = 39
N_SAMPLES = 8
TOK_S, N_TR_S, N_VA_S = 4096, 3584, 512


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


def get_data():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target_path = CACHE_DIR / "layer39_target.npy"
    X_tr_path = CACHE_DIR / "layer39_Xtr.npy"
    X_va_path = CACHE_DIR / "layer39_Xva.npy"
    if not X_tr_path.exists():
        mm = np.load(LAYERS / f"layer_{LAYER:02d}.npy", mmap_mode="r")
        np.save(X_tr_path, np.stack([mm[s, :N_TR_S] for s in range(N_SAMPLES)]).reshape(-1, HIDDEN).astype(np.float32))
        np.save(X_va_path, np.stack([mm[s, N_TR_S:TOK_S] for s in range(N_SAMPLES)]).reshape(-1, HIDDEN).astype(np.float32))
    X_tr = np.load(X_tr_path, mmap_mode="r")
    X_va = np.load(X_va_path, mmap_mode="r")
    if not target_path.exists():
        X_all = torch.from_numpy(np.concatenate([np.array(X_tr), np.array(X_va)]))
        target = np.empty((len(X_all), HIDDEN), dtype=np.float32)
        G, U, D, Wr = load_layer_weights(LAYER)
        with torch.no_grad():
            for st in range(0, len(X_all), 256):
                en = min(st + 256, len(X_all))
                xb = X_all[st:en].to("cuda", torch.bfloat16)
                n = en - st
                gx = F.linear(xb, G)
                ux = F.linear(xb, U)
                act = F.silu(gx) * ux
                probs = torch.softmax(F.linear(xb, Wr).float(), dim=-1)
                tw, ti = torch.topk(probs, TOPK, dim=-1)
                tw = tw / tw.sum(-1, keepdim=True)
                wn = torch.zeros(n, 256, dtype=act.dtype, device="cuda")
                wn.scatter_(1, ti, tw.to(act.dtype))
                target[st:en] = ((act.view(n, 256, INTER) * wn[:, :, None]).reshape(n, NK) @ D).float().cpu().numpy()
        np.save(target_path, target)
        del G, U, D, Wr
    target = np.load(target_path)
    return X_tr, X_va, target


@torch.inference_mode()
def evaluate(X_gpu, T_gpu, U, D, gate1, scale, scale1, chunk=256):
    p2 = t2 = err2 = cossum = 0.0
    n = len(X_gpu)
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        xb = X_gpu[st:en]
        up_x = F.linear(xb.to(torch.bfloat16), U).float()
        w = torch.softmax(F.linear(xb, gate1) * scale, dim=-1)
        pred = scale1 * ((w * up_x) @ D)
        t = T_gpu[st:en]
        p2 += pred.pow(2).sum().item()
        t2 += t.pow(2).sum().item()
        err2 += (pred - t).pow(2).sum().item()
        cossum += F.cosine_similarity(pred, t, dim=-1).sum().item()
    return {"rel_norm": err2 / t2, "norm_ratio": (p2 / t2) ** 0.5, "cos": cossum / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-scale1", type=float, default=0.1)
    ap.add_argument("--scale-init", type=float, default=1.5)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    X_tr_np, X_va_np, target_np = get_data()
    n_tr = len(X_tr_np)
    X_tr = torch.from_numpy(np.asarray(X_tr_np)).to("cuda", torch.float32)
    X_va = torch.from_numpy(np.asarray(X_va_np)).to("cuda", torch.float32)
    T_tr = torch.from_numpy(target_np[:n_tr]).to("cuda", torch.float32)
    T_va = torch.from_numpy(target_np[n_tr:]).to("cuda", torch.float32)
    G, U, D, Wr = load_layer_weights(LAYER)
    del Wr
    gate1 = torch.nn.Parameter(G.float().contiguous())
    del G
    D = D.float()
    torch.cuda.empty_cache()
    scale = torch.nn.Parameter(torch.tensor(args.scale_init, device="cuda"))
    with torch.no_grad():
        s1_init = F.linear(X_tr[:512], gate1).abs().mean().item()
    scale1 = torch.nn.Parameter(torch.tensor(s1_init, device="cuda"))
    print(f"tag={args.tag} scale1_init={s1_init:.4f} n_tr={n_tr} lr={args.lr} steps={args.steps}", flush=True)
    opt = torch.optim.AdamW([{"params": [gate1, scale], "lr": args.lr},
                             {"params": [scale1], "lr": args.lr_scale1}], weight_decay=0.0)
    tgt_ms = T_tr.pow(2).mean().item()
    rng = np.random.default_rng(args.seed)
    history = []
    best = {"val_rel": 1e9}
    t0 = time.time()
    idx_small = torch.arange(1024, device="cuda")
    for step in range(args.steps + 1):
        if step > 0:
            bs = rng.integers(0, n_tr, size=args.batch)
            bi = torch.from_numpy(bs).to("cuda")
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
            tr_m = evaluate(X_tr[:1024], T_tr[:1024], U, D, gate1, scale, scale1)
            va_m = evaluate(X_va, T_va, U, D, gate1, scale, scale1)
            row = {"step": step, "scale1": float(scale1.item()), "train1k": tr_m, "val": va_m,
                   "time": round(time.time() - t0, 1)}
            history.append(row)
            print(f"[{args.tag}] step {step:4d} scale1={row['scale1']:.3f} "
                  f"tr1k rel={tr_m['rel_norm']:.4f} cos={tr_m['cos']:.3f} | "
                  f"val rel={va_m['rel_norm']:.4f} nr={va_m['norm_ratio']:.3f} "
                  f"cos={va_m['cos']:.3f} t={time.time()-t0:.1f}s", flush=True)
            if va_m["rel_norm"] < best["val_rel"]:
                best = {"val_rel": va_m["rel_norm"], "step": step, "val": va_m, "train1k": tr_m,
                        "scale1": row["scale1"]}
            torch.set_grad_enabled(True)
    if args.save:
        OD = CACHE_DIR / f"layer_{LAYER:02d}"
        OD.mkdir(parents=True, exist_ok=True)
        np.save(OD / "gate1_proj.npy", gate1.detach().cpu().numpy().astype(np.float16))
        (OD / "meta.json").write_text(json.dumps({
            "layer": LAYER, "scale": float(scale.item()), "scale1": float(scale1.item()),
            "args": vars(args), "best": best}, indent=2))
        print(f"saved model to {OD}", flush=True)
    out = {"args": vars(args), "best": best, "history": history}
    RES = ROOT / f"exam/softmax/results/pilot8x_l{LAYER}_lr{args.lr}_s{args.steps}_{args.tag}.json"
    RES.write_text(json.dumps(out, indent=2))
    print(f"[{args.tag}] BEST step {best['step']} val rel={best['val_rel']:.4f} "
          f"cos={best['val']['cos']:.3f}", flush=True)


if __name__ == "__main__":
    main()
