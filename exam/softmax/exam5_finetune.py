"""Finetune exam5 (dense no-topk + diff) layer39 params scale/scale1/diff with gt logits on all-replaced base."""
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
MODEL = DATA / "model/Qwen3.5-35B-A3B"
PREP = DATA / "softmax/exam5/prep4096.npz"
EX4 = DATA / "softmax/exam4_8x/layer_39"
EX5 = DATA / "softmax/exam5_8x/layer_39"
OUT = DATA / "softmax/exam5/finetune"
RES = ROOT / "exam/softmax/results/exam5_finetune.json"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
N_POS, N_TR = 4095, 3584


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def metrics_from_logits(logits, tgt):
    tl = logits.gather(1, tgt[:, None])
    ranks = (logits > tl).sum(1).cpu().numpy()
    soft = (tl.squeeze(1) - torch.logsumexp(logits, dim=-1)).cpu().numpy()
    return {"top1": float((ranks < 1).mean()), "top10": float((ranks < 10).mean()),
            "mean": float(ranks.mean()), "soft_mean": float(soft.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-scale1", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    d = np.load(PREP)
    tokens = d["tokens"]
    h_mid = torch.from_numpy(d["h39_mid"][:N_POS]).to("cuda", torch.float32)
    x39 = torch.from_numpy(d["x39"][:N_POS]).to("cuda", torch.float32)
    shared = torch.from_numpy(d["shared39"][:N_POS]).to("cuda", torch.float32)
    tgt = torch.from_numpy(tokens[1:N_POS + 1].astype(np.int64)).to("cuda")
    tr, va = slice(0, N_TR), slice(N_TR, N_POS)

    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    gu = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous().float()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu
    dw = get_tensor(idx, f"{key}.experts.down_proj").to("cuda", torch.bfloat16)
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().float()
    del dw
    gate_x = torch.empty(N_POS, NK, dtype=torch.float32, device="cuda")
    up_x = torch.empty(N_POS, NK, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        for st in range(0, N_POS, 256):
            en = min(st + 256, N_POS)
            xf = x39[st:en]
            gate_x[st:en] = F.linear(xf, G)
            up_x[st:en] = F.linear(xf.to(torch.bfloat16), U)
    del G, U
    torch.cuda.empty_cache()
    lm_head = get_tensor(idx, "lm_head.weight").to("cuda", torch.bfloat16)
    gamma = get_tensor(idx, "model.language_model.norm.weight").to("cuda", torch.float32) + 1.0

    meta4 = json.loads((EX4 / "meta.json").read_text())
    s_init = torch.from_numpy(np.load(EX4 / "s.npy")).to("cuda", torch.float32)
    scale1_init = float(meta4["scale1"])
    W_init = torch.from_numpy(np.load(EX5 / "diff_W.npy").astype(np.float32)).to("cuda")
    b_init = torch.from_numpy(np.load(EX5 / "diff_b.npy")).to("cuda")
    s = torch.nn.Parameter(s_init.clone())
    scale1 = torch.nn.Parameter(torch.tensor(scale1_init, device="cuda"))
    W = torch.nn.Parameter(W_init.clone())
    b = torch.nn.Parameter(b_init.clone())
    print(f"init: scale1={scale1_init:.3f}", flush=True)

    torch.set_grad_enabled(False)
    def eval_params(sv, s1, Wv, bv, sl, chunk=256):
        ranks = []
        soft = []
        for st in range(sl.start, sl.stop, chunk):
            en = min(st + chunk, sl.stop)
            w = torch.softmax(gate_x[st:en] * sv, dim=-1)
            pred = (w * s1 * up_x[st:en].float()) @ D + x39[st:en] @ Wv + bv
            hidden = h_mid[st:en] + shared[st:en] + pred
            hb = hidden.to(torch.bfloat16)
            hf = hb.float()
            hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
            logits = F.linear(hn, lm_head).float()
            t = tgt[st:en]
            tl = logits.gather(1, t[:, None])
            ranks.append((logits > tl).sum(1).cpu())
            soft.append((tl.squeeze(1) - torch.logsumexp(logits, -1)).cpu())
        r = torch.cat(ranks).numpy()
        ss = torch.cat(soft).numpy()
        return {"top1": float((r < 1).mean()), "top10": float((r < 10).mean()),
                "mean": float(r.mean()), "soft_mean": float(ss.mean())}

    before = {"train": eval_params(s, scale1, W, b, tr), "val": eval_params(s, scale1, W, b, va)}
    print("before:", before, flush=True)
    opt = torch.optim.AdamW([{"params": [s, W, b], "lr": args.lr},
                             {"params": [scale1], "lr": args.lr_scale1}], weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    history = []
    best_soft, best_state = before["val"]["soft_mean"], (s.detach().clone(), float(scale1.item()),
                                                         W.detach().clone(), b.detach().clone())
    t0 = time.time()
    for step in range(1, args.steps + 1):
        torch.set_grad_enabled(True)
        bi = torch.from_numpy(rng.integers(0, N_TR, size=args.batch)).to("cuda")
        w = torch.softmax(gate_x[bi] * s, dim=-1)
        pred = (w * scale1 * up_x[bi].float()) @ D + x39[bi] @ W + b
        hidden = h_mid[bi] + shared[bi] + pred
        hb = hidden.to(torch.bfloat16)
        hf = hb.float()
        hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
        logits = F.linear(hn, lm_head).float()
        loss = F.cross_entropy(logits, tgt[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        del w, pred, hidden, hb, hf, hn, logits, loss
        if step % args.eval_every == 0 or step == 1 or step == args.steps:
            torch.set_grad_enabled(False)
            ev = eval_params(s, scale1, W, b, va)
            row = {"step": step, "scale1": float(scale1.item()), "val": ev,
                   "time": round(time.time() - t0, 1)}
            history.append(row)
            print(f"step {step:3d} scale1={row['scale1']:.3f} val top1={ev['top1']:.4f} "
                  f"soft={ev['soft_mean']:.4f} t={time.time()-t0:.1f}s", flush=True)
            if ev["soft_mean"] > best_soft:
                best_soft = ev["soft_mean"]
                best_state = (s.detach().clone(), float(scale1.item()),
                              W.detach().clone(), b.detach().clone())
    bs, bs1, bW, bb = best_state
    torch.set_grad_enabled(False)
    res = {"args": vars(args), "init_scale1": scale1_init, "before": before,
           "best_val": eval_params(bs, bs1, bW, bb, va),
           "best_train": eval_params(bs, bs1, bW, bb, tr),
           "best_scale1": bs1, "history": history}
    print("best val:", res["best_val"], "best train:", res["best_train"], flush=True)
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(res, indent=2))
    if args.save:
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(OUT / "s.npy", bs.cpu().numpy())
        np.save(OUT / "diff_W.npy", bW.cpu().numpy().astype(np.float16))
        np.save(OUT / "diff_b.npy", bb.cpu().numpy().astype(np.float32))
        (OUT / "meta.json").write_text(json.dumps({"scale1": bs1, "args": vars(args)}, indent=2))


if __name__ == "__main__":
    main()
