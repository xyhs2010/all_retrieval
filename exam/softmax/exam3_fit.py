"""exam3 fit: all-layers-replaced base, layer39 per-neuron gate scale s + diff LS on 4096 tokens."""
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
PREP = DATA / "softmax/exam3/prep4096.npz"
SEL = DATA / "softmax/exam3/sel4096.npz"
W0 = DATA / "softmax/exam0/layer_39"
W2 = DATA / "softmax/exam2/layer_39"
OUT = DATA / "softmax/exam3/fit4096"
METRICS = ROOT / "exam/softmax/results/exam3_fit4096.json"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
SPARSE_K = int(round(NK * 0.01))
N_POS = 4095
N_TR = 3584


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def fit_ridge(x, y, lam_rel=0.3):
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    Cxx = (xc.T @ xc).double().cpu()
    Cxy = (xc.T @ yc).double().cpu()
    lam = lam_rel * float(torch.trace(Cxx) / Cxx.shape[0])
    W = torch.linalg.solve(Cxx + lam * torch.eye(Cxx.shape[0], dtype=torch.float64), Cxy)
    b = my.double().cpu() - mx.double().cpu() @ W
    return W.float(), b.float()


def metrics_from_logits(logits, tgt):
    tl = logits.gather(1, tgt[:, None])
    ranks = (logits > tl).sum(1).cpu().numpy()
    soft = (tl.squeeze(1) - torch.logsumexp(logits, dim=-1)).cpu().numpy()
    return {"top1": float((ranks < 1).mean()), "top10": float((ranks < 10).mean()),
            "mean_rank": float(ranks.mean()), "soft_mean": float(soft.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outer", type=int, default=3)
    ap.add_argument("--s-steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--lam-rel", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    d = np.load(PREP)
    tokens = d["tokens"]
    normal_z = torch.from_numpy(d["normal_z"][:N_POS]).to("cuda", torch.float32)
    h_mid = torch.from_numpy(d["h39_mid"][:N_POS]).to("cuda", torch.float32)
    x39 = torch.from_numpy(d["x39"][:N_POS]).to("cuda", torch.float32)
    shared = torch.from_numpy(d["shared39"][:N_POS]).to("cuda", torch.float32)
    G = torch.from_numpy(d["G"]).to("cuda", torch.float32)
    tgt = torch.from_numpy(tokens[1:N_POS + 1].astype(np.int64)).to("cuda")
    tr = slice(0, N_TR)
    va = slice(N_TR, N_POS)

    meta = json.loads((W0 / "meta.json").read_text())
    scale, scale1 = meta["scale"], meta["scale1"]
    if SEL.exists():
        sd = np.load(SEL)
        S_all = torch.from_numpy(sd["S"]).to("cuda")
        y_all = torch.from_numpy(sd["y"]).to("cuda")
        up_all = torch.from_numpy(sd["up"]).to("cuda")
    else:
        idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
        key = "model.language_model.layers.39.mlp"
        gate1 = torch.from_numpy(np.load(W0 / "gate1_proj.npy")).to("cuda", torch.float32)
        gu = get_tensor(idx_w, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
        U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
        S_l, y_l, up_l = [], [], []
        for st in range(0, N_POS, 256):
            en = min(st + 256, N_POS)
            xb = x39[st:en].to(torch.bfloat16)
            logits = F.linear(x39[st:en], gate1)
            vals, ii = torch.topk(logits, SPARSE_K, dim=-1, sorted=False)
            up = F.linear(xb, U).float()
            S_l.append(ii.to(torch.int32))
            y_l.append(vals)
            up_l.append(up.gather(1, ii))
        S_all = torch.cat(S_l).to("cuda")
        y_all = torch.cat(y_l).to("cuda")
        up_all = torch.cat(up_l).to("cuda")
        np.savez(SEL, S=S_all.cpu().numpy(), y=y_all.cpu().numpy(), up=up_all.cpu().numpy())
        del gate1, gu, U
        torch.cuda.empty_cache()

    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    dw = get_tensor(idx_w, f"{key}.experts.down_proj").to("cuda", torch.bfloat16)
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().float()
    del dw
    lm_head = get_tensor(idx_w, "lm_head.weight").to("cuda", torch.bfloat16)
    norm_w = get_tensor(idx_w, "model.language_model.norm.weight").to("cuda", torch.float32) + 1.0
    W0d = torch.from_numpy(np.load(W2 / "diff_W.npy").astype(np.float32)).to("cuda")
    b0d = torch.from_numpy(np.load(W2 / "diff_b.npy")).to("cuda")

    def hidden_base_plus_diff(s_t, sl, W, b, chunk=64):
        outs = []
        for st in range(sl.start, sl.stop, chunk):
            en = min(st + chunk, sl.stop)
            idx = S_all[st:en]
            p = torch.softmax(scale * s_t[idx] * y_all[st:en], dim=-1)
            c = p * up_all[st:en] * scale1
            ds = D[idx]
            sp = (c.unsqueeze(-1) * ds).sum(1)
            outs.append(h_mid[st:en] + shared[st:en] + sp + x39[st:en] @ W + b)
        return torch.cat(outs)

    def eval_logits(hidden):
        outs = []
        with torch.inference_mode():
            for st in range(0, len(hidden), 128):
                hb = hidden[st:st + 128].to(torch.bfloat16)
                hf = hb.float()
                hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * norm_w).to(torch.bfloat16)
                outs.append(F.linear(hn, lm_head).float())
        return torch.cat(outs)

    def eval_all(s_t, W, b, sl):
        with torch.inference_mode():
            hidden = hidden_base_plus_diff(s_t, sl, W, b, chunk=128)
            return metrics_from_logits(eval_logits(hidden), tgt[sl.start:sl.stop])

    torch.set_grad_enabled(False)
    normal_val = metrics_from_logits(eval_logits(normal_z[va]), tgt[va])
    normal_all = metrics_from_logits(eval_logits(normal_z), tgt)
    print("normal val:", normal_val, flush=True)
    print("normal all(4095):", normal_all, flush=True)

    s = torch.nn.Parameter(torch.ones(NK, device="cuda", dtype=torch.float32))
    W, b = W0d.clone(), b0d.clone()
    before = {"train": eval_all(s, W, b, tr), "val": eval_all(s, W, b, va),
              "all": eval_all(s, W, b, slice(0, N_POS))}
    print("before (s=1, exam2 diff39):", before, flush=True)

    # initial diff LS with s=1
    def fit_diff(s_t):
        with torch.inference_mode():
            sp = hidden_base_plus_diff(s_t, tr, torch.zeros_like(W0d), torch.zeros_like(b0d))
            sp = sp - h_mid[tr] - shared[tr]  # just sparse part
        Y = normal_z[tr] - h_mid[tr] - shared[tr] - sp
        Wn, bn = fit_ridge(x39[tr], Y, args.lam_rel)
        return Wn.to("cuda"), bn.to("cuda")

    W, b = fit_diff(s)
    after_init = {"train": eval_all(s, W, b, tr), "val": eval_all(s, W, b, va),
                  "all": eval_all(s, W, b, slice(0, N_POS))}
    print("after diff LS (s=1):", after_init, flush=True)

    tgt_norm2 = normal_z[tr].pow(2).sum()
    history = []
    best_val, best_state = after_init["val"]["rel_norm"] if "rel_norm" in after_init["val"] else 1e9, None
    best_val = after_init["val"]["soft_mean"]
    best_state = (s.clone(), W.clone(), b.clone())
    t0 = time.time()
    for outer in range(1, args.outer + 1):
        opt = torch.optim.Adam([s], lr=args.lr)
        for step in range(1, args.s_steps + 1):
            torch.set_grad_enabled(True)
            opt.zero_grad(set_to_none=True)
            for st in range(tr.start, tr.stop, 64):
                en = min(st + 64, tr.stop)
                idx = S_all[st:en]
                p = torch.softmax(scale * s[idx] * y_all[st:en], dim=-1)
                c = p * up_all[st:en] * scale1
                ds = D[idx]
                sp = (c.unsqueeze(-1) * ds).sum(1)
                hidden = h_mid[st:en] + shared[st:en] + sp + x39[st:en] @ W + b
                e = hidden - normal_z[st:en]
                loss = (e @ G * e).sum() / tgt_norm2
                loss.backward()
            opt.step()
            if step % args.eval_every == 0 or step == args.s_steps:
                torch.set_grad_enabled(False)
                ev = eval_all(s, W, b, va)
                ev_tr = eval_all(s, W, b, tr)
                row = {"outer": outer, "step": step, "loss": float(loss.item()),
                       "train": ev_tr, "val": ev, "s_dev": float((s - 1).abs().max().item()),
                       "time": round(time.time() - t0, 1)}
                history.append(row)
                print(f"outer {outer} step {step} loss={loss.item():.5f} "
                      f"train top1={ev_tr['top1']:.4f} soft={ev_tr['soft_mean']:.4f} | "
                      f"val top1={ev['top1']:.4f} soft={ev['soft_mean']:.4f} "
                      f"max|s-1|={row['s_dev']:.4f} t={time.time()-t0:.1f}s", flush=True)
                if ev["soft_mean"] > best_val:
                    best_val = ev["soft_mean"]
                    best_state = (s.clone(), W.clone(), b.clone())
        W, b = fit_diff(s)
        torch.set_grad_enabled(False)
        ev = eval_all(s, W, b, va)
        ev_tr = eval_all(s, W, b, tr)
        print(f"outer {outer} after diff LS: train top1={ev_tr['top1']:.4f} "
              f"soft={ev_tr['soft_mean']:.4f} | val top1={ev['top1']:.4f} "
              f"soft={ev['soft_mean']:.4f}", flush=True)
        history.append({"outer": outer, "step": "diff_ls", "train": ev_tr, "val": ev,
                        "s_dev": float((s - 1).abs().max().item())})
        if ev["soft_mean"] > best_val:
            best_val = ev["soft_mean"]
            best_state = (s.clone(), W.clone(), b.clone())

    bs, bW, bb = best_state
    torch.set_grad_enabled(False)
    res = {"args": vars(args), "normal_val": normal_val, "normal_all": normal_all,
           "before": before, "after_init": after_init,
           "best_train": eval_all(bs, bW, bb, tr),
           "best_val": eval_all(bs, bW, bb, va),
           "best_all": eval_all(bs, bW, bb, slice(0, N_POS)),
           "history": history}
    print("best val:", res["best_val"], "best all:", res["best_all"], flush=True)
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(res, indent=2))
    if args.save:
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(OUT / "s.npy", bs.cpu().numpy())
        np.save(OUT / "diff_W.npy", bW.cpu().numpy().astype(np.float16))
        np.save(OUT / "diff_b.npy", bb.cpu().numpy().astype(np.float32))


if __name__ == "__main__":
    main()
