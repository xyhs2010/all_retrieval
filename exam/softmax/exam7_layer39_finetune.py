"""exam7: finetune exam6 layer39 diff_weights (scale fixed) with gt logits on all-replaced base."""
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
PREP = DATA / "softmax/exam6/prep4096.npz"
EX6 = DATA / "softmax/exam6_8x/layer_39"
OUT = DATA / "softmax/exam7/layer_39"
RES = ROOT / "exam/softmax/results/exam7_layer39_finetune.json"
HIDDEN, NK = 2048, 256 * 512
N_POS, N_TR = 4095, 3584


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    d = np.load(PREP)
    tokens = d["tokens"]
    x39 = torch.from_numpy(d["x39"][:N_POS]).to("cuda", torch.float32)
    base_hidden = torch.from_numpy(
        d["h39_mid"][:N_POS] + d["shared39"][:N_POS] + d["sparse39"][:N_POS]).to("cuda", torch.float32)
    tgt = torch.from_numpy(tokens[1:N_POS + 1].astype(np.int64)).to("cuda")
    tr, va = slice(0, N_TR), slice(N_TR, N_POS)
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    lm_head = get_tensor(idx, "lm_head.weight").to("cuda", torch.bfloat16)
    gamma = get_tensor(idx, "model.language_model.norm.weight").to("cuda", torch.float32) + 1.0
    W = torch.nn.Parameter(torch.from_numpy(np.load(EX6 / "diff_W.npy").astype(np.float32)).to("cuda"))
    b = torch.nn.Parameter(torch.from_numpy(np.load(EX6 / "diff_b.npy")).to("cuda"))

    def eval_params(Wv, bv, sl, chunk=256):
        ranks, soft = [], []
        with torch.inference_mode():
            for st in range(sl.start, sl.stop, chunk):
                en = min(st + chunk, sl.stop)
                hidden = base_hidden[st:en] + x39[st:en] @ Wv + bv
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

    before = {"train": eval_params(W, b, tr), "val": eval_params(W, b, va)}
    print("before:", before, flush=True)
    opt = torch.optim.AdamW([W, b], lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    history = []
    best_soft, best_state = before["val"]["soft_mean"], (W.detach().clone(), b.detach().clone())
    t0 = time.time()
    for step in range(1, args.steps + 1):
        torch.set_grad_enabled(True)
        bi = torch.from_numpy(rng.integers(0, N_TR, size=args.batch)).to("cuda")
        hidden = base_hidden[bi] + x39[bi] @ W + b
        hb = hidden.to(torch.bfloat16)
        hf = hb.float()
        hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
        logits = F.linear(hn, lm_head).float()
        loss = F.cross_entropy(logits, tgt[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        del hidden, hb, hf, hn, logits, loss
        if step % args.eval_every == 0 or step == 1 or step == args.steps:
            torch.set_grad_enabled(False)
            ev = eval_params(W, b, va)
            row = {"step": step, "val": ev, "time": round(time.time() - t0, 1)}
            history.append(row)
            print(f"step {step:3d} val top1={ev['top1']:.4f} soft={ev['soft_mean']:.4f} "
                  f"t={time.time()-t0:.1f}s", flush=True)
            if ev["soft_mean"] > best_soft:
                best_soft = ev["soft_mean"]
                best_state = (W.detach().clone(), b.detach().clone())
    bW, bb = best_state
    res = {"args": vars(args), "before": before,
           "best_val": eval_params(bW, bb, va), "best_train": eval_params(bW, bb, tr),
           "history": history}
    print("best val:", res["best_val"], "best train:", res["best_train"], flush=True)
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(res, indent=2))
    if args.save:
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(OUT / "diff_W.npy", bW.cpu().numpy().astype(np.float16))
        np.save(OUT / "diff_b.npy", bb.cpu().numpy().astype(np.float32))


if __name__ == "__main__":
    main()
