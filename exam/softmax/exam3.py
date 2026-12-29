"""exam3: finetune last-layer gate1_proj + diff_weights with next-token logits loss."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import Qwen3_5MoeForConditionalGeneration

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
CACHE = ROOT / "exam/tune/cache_sample0_1024.npz"
W0 = DATA / "softmax/exam0/layer_39"
W2 = DATA / "softmax/exam2/layer_39"
OUT = DATA / "softmax/exam3/layer_39"
METRICS = ROOT / "exam/softmax/results/exam3.json"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
SPARSE_K = int(round(NK * 0.01))
N_TOK = 1023


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def metrics_from_logits(logits, targets):
    ranks = []
    soft = []
    for i in range(len(targets)):
        lg = logits[i]
        t = int(targets[i])
        tl = lg[t]
        ranks.append(int((lg > tl).sum()))
        soft.append(float(tl - torch.logsumexp(lg, -1)))
    r = np.array(ranks)
    s = np.array(soft)
    return {"top1": float((r < 1).mean()), "top10": float((r < 10).mean()),
            "mean_rank": float(r.mean()), "soft_mean": float(s.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-tokens", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    d = np.load(CACHE)
    tokens = d["tokens"]
    h_all = torch.from_numpy(d["h"][:N_TOK]).to("cuda", torch.float32)
    x_all = torch.from_numpy(d["x"][:N_TOK]).to("cuda", torch.float32)
    z_all = torch.from_numpy(d["z"][:N_TOK]).to("cuda", torch.bfloat16)

    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    meta = json.loads((W0 / "meta.json").read_text())
    scale, scale1 = meta["scale"], meta["scale1"]
    gate1_init = torch.from_numpy(np.load(W0 / "gate1_proj.npy")).to("cuda", torch.float32)
    W_init = torch.from_numpy(np.load(W2 / "diff_W.npy").astype(np.float32)).to("cuda")
    b_init = torch.from_numpy(np.load(W2 / "diff_b.npy")).to("cuda")

    gu = get_tensor(idx_w, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    U = gu[:, INTER:].reshape(NK, HIDDEN)
    dw = get_tensor(idx_w, f"{key}.experts.down_proj").to("cuda", torch.bfloat16)
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().float()
    with torch.no_grad():
        up_x = F.linear(x_all.bfloat16(), U).float()
        sg = get_tensor(idx_w, f"{key}.shared_expert.gate_proj.weight").to("cuda", torch.bfloat16)
        su = get_tensor(idx_w, f"{key}.shared_expert.up_proj.weight").to("cuda", torch.bfloat16)
        sd = get_tensor(idx_w, f"{key}.shared_expert.down_proj.weight").to("cuda", torch.bfloat16)
        sw = get_tensor(idx_w, f"{key}.shared_expert_gate.weight").to("cuda", torch.bfloat16)
        shared = torch.sigmoid(F.linear(x_all.bfloat16(), sw)) * F.linear(
            F.silu(F.linear(x_all.bfloat16(), sg)) * F.linear(x_all.bfloat16(), su), sd)
        shared = shared.float()
    del gu, U, dw, sg, su, sd, sw
    torch.cuda.empty_cache()

    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.eval()
    lm = model.model.language_model
    lm.norm.to("cuda")
    lm_head = model.lm_head
    lm_head.to("cuda")
    torch.set_grad_enabled(False)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(N_TOK)
    val_idx = np.sort(perm[:args.val_tokens])
    tr_idx = np.sort(perm[args.val_tokens:])
    tgt_all = torch.from_numpy(tokens[1:N_TOK + 1].astype(np.int64)).to("cuda")

    def hidden_from(z, idx):
        return z[idx]

    def eval_ffn(gate1, W, b, ids):
        with torch.inference_mode():
            xb = x_all[ids]
            lg_ = F.linear(xb, gate1)
            vals, ii = torch.topk(lg_, SPARSE_K, dim=-1, sorted=False)
            ws = torch.softmax(vals * scale, -1)
            coef = torch.zeros_like(lg_).scatter(1, ii, ws * scale1 * up_x[ids].gather(1, ii))
            pred = coef @ D + xb @ W + b
            hidden = h_all[ids] + shared[ids] + pred
            logits = lm_head(lm.norm(hidden.to(torch.bfloat16))).float()
        return metrics_from_logits(logits, tokens[ids.cpu().numpy() + 1])

    def eval_normal(ids):
        with torch.inference_mode():
            logits = lm_head(lm.norm(z_all[ids])).float()
        return metrics_from_logits(logits, tokens[ids.cpu().numpy() + 1])

    val_t = torch.from_numpy(val_idx).to("cuda")
    tr_t = torch.from_numpy(tr_idx).to("cuda")
    all_t = torch.arange(N_TOK, device="cuda")
    print("normal val:", eval_normal(val_t), "all:", eval_normal(all_t), flush=True)
    gate1 = torch.nn.Parameter(gate1_init)
    W = torch.nn.Parameter(W_init)
    b = torch.nn.Parameter(b_init)
    before = {"val": eval_ffn(gate1, W, b, val_t), "all": eval_ffn(gate1, W, b, all_t)}
    print("before:", before, flush=True)
    opt = torch.optim.AdamW([gate1, W, b], lr=args.lr, weight_decay=0.0)
    rng_tr = np.random.default_rng(args.seed + 1)
    tr_np = tr_idx
    t0 = time.time()
    history = []
    for step in range(1, args.steps + 1):
        torch.set_grad_enabled(True)
        bs = rng_tr.choice(tr_np, size=args.batch, replace=False)
        bi = torch.from_numpy(bs).to("cuda")
        xb = x_all[bi]
        lg_ = F.linear(xb, gate1)
        vals, ii = torch.topk(lg_, SPARSE_K, dim=-1, sorted=False)
        ws = torch.softmax(vals * scale, -1)
        coef = torch.zeros_like(lg_).scatter(1, ii, ws * scale1 * up_x[bi].gather(1, ii))
        pred = coef @ D + xb @ W + b
        hidden = h_all[bi] + shared[bi] + pred
        logits = lm_head(lm.norm(hidden.to(torch.bfloat16))).float()
        loss = F.cross_entropy(logits, tgt_all[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == 1 or step == args.steps:
            torch.set_grad_enabled(False)
            ev_v = eval_ffn(gate1, W, b, val_t)
            ev_a = eval_ffn(gate1, W, b, all_t)
            row = {"step": step, "loss": float(loss.item()), "val": ev_v, "all": ev_a,
                   "time": round(time.time() - t0, 1)}
            history.append(row)
            print(f"step {step} loss={loss.item():.4f} val top1={ev_v['top1']:.4f} "
                  f"soft={ev_v['soft_mean']:.4f} | all top1={ev_a['top1']:.4f} "
                  f"soft={ev_a['soft_mean']:.4f} t={time.time()-t0:.1f}s", flush=True)
            del ev_v, ev_a
        del lg_, vals, ii, ws, coef, pred, hidden, logits, loss
    res = {"args": vars(args), "scale": scale, "scale1": scale1,
           "normal": {"val": eval_normal(val_t), "all": eval_normal(all_t)},
           "before": before, "after": {"val": eval_ffn(gate1, W, b, val_t),
                                        "all": eval_ffn(gate1, W, b, all_t)},
           "history": history}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(res, indent=2))
    if args.save:
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(OUT / "gate1_proj.npy", gate1.detach().cpu().numpy().astype(np.float16))
        np.save(OUT / "diff_W.npy", W.detach().cpu().numpy().astype(np.float16))
        np.save(OUT / "diff_b.npy", b.detach().cpu().numpy().astype(np.float32))


if __name__ == "__main__":
    main()
