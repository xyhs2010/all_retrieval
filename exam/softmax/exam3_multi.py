"""exam3 multi-sample: finetune layer39 gate1_proj + diff_weights with next-token logits loss."""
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
CACHE = DATA / "tune/cache_multi_6samples.npz"
W0 = DATA / "softmax/exam0/layer_39"
W2 = DATA / "softmax/exam2/layer_39"
OUT = DATA / "softmax/exam3/layer_39"
METRICS = ROOT / "exam/softmax/results/exam3_multi.json"
HIDDEN, INTER, TOPK, NK = 2048, 512, 8, 256 * 512
SPARSE_K = int(round(NK * 0.01))
N_POS = 1023


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def metrics_from_logits(logits, targets):
    tl = logits.gather(1, targets[:, None])
    ranks = (logits > tl).sum(1).cpu().numpy()
    soft = (tl.squeeze(1) - torch.logsumexp(logits, dim=-1)).cpu().numpy()
    return {"top1": float((ranks < 1).mean()), "top10": float((ranks < 10).mean()),
            "mean_rank": float(ranks.mean()), "soft_mean": float(soft.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    d = np.load(CACHE)
    tokens = d["tokens"]  # (6,1024)
    S = tokens.shape[0]
    h_all = torch.from_numpy(d["h"][:, :N_POS].reshape(-1, HIDDEN)).to("cuda", torch.float32)
    x_all = torch.from_numpy(d["x"][:, :N_POS].reshape(-1, HIDDEN)).to("cuda", torch.float32)
    x_bf = x_all.bfloat16()
    targets_all = torch.from_numpy(tokens[:, 1:N_POS + 1].reshape(-1)).long().to("cuda")

    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    meta = json.loads((W0 / "meta.json").read_text())
    scale, scale1 = meta["scale"], meta["scale1"]
    gate1_init = torch.from_numpy(np.load(W0 / "gate1_proj.npy")).to("cuda", torch.float32)
    W_init = torch.from_numpy(np.load(W2 / "diff_W.npy").astype(np.float32)).to("cuda")
    b_init = torch.from_numpy(np.load(W2 / "diff_b.npy")).to("cuda")

    gu = get_tensor(idx_w, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    dw = get_tensor(idx_w, f"{key}.experts.down_proj").to("cuda", torch.bfloat16)
    D_bf = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    Wr = get_tensor(idx_w, f"{key}.gate.weight").to("cuda", torch.bfloat16)
    sg = get_tensor(idx_w, f"{key}.shared_expert.gate_proj.weight").to("cuda", torch.bfloat16)
    su = get_tensor(idx_w, f"{key}.shared_expert.up_proj.weight").to("cuda", torch.bfloat16)
    sd = get_tensor(idx_w, f"{key}.shared_expert.down_proj.weight").to("cuda", torch.bfloat16)
    sw = get_tensor(idx_w, f"{key}.shared_expert_gate.weight").to("cuda", torch.bfloat16)
    with torch.no_grad():
        shared = torch.sigmoid(F.linear(x_bf, sw)) * F.linear(
            F.silu(F.linear(x_bf, sg)) * F.linear(x_bf, su), sd)
        shared = shared.float()
    del sg, su, sd, sw
    # normal routed ffn for sample0 and val sample5
    normal = {}
    with torch.no_grad():
        for si in (0, S - 1):
            sl = slice(si * N_POS, (si + 1) * N_POS)
            out = []
            for st in range(sl.start, sl.stop, 128):
                en = min(st + 128, sl.stop)
                xb = x_bf[st:en]
                n = en - st
                gx = F.linear(xb, G)
                ux = F.linear(xb, U)
                act = F.silu(gx) * ux
                probs = torch.softmax(F.linear(xb, Wr).float(), -1)
                tw, ti = torch.topk(probs, TOPK, -1)
                tw = tw / tw.sum(-1, keepdim=True)
                wn = torch.zeros(n, 256, dtype=act.dtype, device="cuda")
                wn.scatter_(1, ti, tw.to(act.dtype))
                out.append(((act.view(n, 256, INTER) * wn[:, :, None]).reshape(n, NK) @ D_bf).float())
            normal[si] = h_all[sl] + shared[sl] + torch.cat(out)
    del G, Wr
    D = D_bf.float()
    del D_bf
    torch.cuda.empty_cache()
    norm_w = get_tensor(idx_w, "model.language_model.norm.weight").to("cuda", torch.float32)
    gamma = 1.0 + norm_w
    lm_head = get_tensor(idx_w, "lm_head.weight").to("cuda", torch.float32)
    model = None

    idx_w_s = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    del idx_w_s
    # use transformers norm/lm_head path to match eval convention
    from transformers import Qwen3_5MoeForConditionalGeneration
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.eval()
    lm = model.model.language_model
    lm.norm.to("cuda")
    lm_head_m = model.lm_head
    lm_head_m.to("cuda")
    del lm_head, gamma, norm_w
    print(f"loaded {S} samples", flush=True)

    def eval_hidden(hidden, si):
        with torch.inference_mode():
            outs = []
            for st in range(0, len(hidden), 128):
                hn = lm.norm(hidden[st:st + 128].to(torch.bfloat16))
                outs.append(lm_head_m(hn).float())
            logits = torch.cat(outs)
        tgt = targets_all[si * N_POS:(si + 1) * N_POS]
        return metrics_from_logits(logits, tgt)

    def eval_ffn(gate1, W, b, si):
        sl = slice(si * N_POS, (si + 1) * N_POS)
        with torch.inference_mode():
            xb = x_all[sl]
            lg_ = F.linear(xb, gate1)
            vals, ii = torch.topk(lg_, SPARSE_K, dim=-1, sorted=False)
            ws = torch.softmax(vals * scale, -1)
            up_xb = F.linear(xb.bfloat16(), U).float()
            coef = torch.zeros_like(lg_).scatter(1, ii, ws * scale1 * up_xb.gather(1, ii))
            pred = coef @ D + xb @ W + b
            hidden = h_all[sl] + shared[sl] + pred
            return eval_hidden(hidden, si)

    for si in (0, S - 1):
        print(f"sample{si} normal:", eval_hidden(normal[si], si), flush=True)
    torch.set_grad_enabled(False)
    before = {"s0": eval_ffn(gate1_init, W_init, b_init, 0),
              "val": eval_ffn(gate1_init, W_init, b_init, S - 1)}
    print("before:", before, flush=True)

    gate1 = torch.nn.Parameter(gate1_init)
    W = torch.nn.Parameter(W_init)
    b = torch.nn.Parameter(b_init)
    del gate1_init, W_init, b_init
    opt = torch.optim.AdamW([gate1, W, b], lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    n_train = (S - 1) * N_POS
    t0 = time.time()
    history = []
    for step in range(1, args.steps + 1):
        torch.set_grad_enabled(True)
        bi = torch.from_numpy(rng.integers(0, n_train, size=args.batch)).long().to("cuda")
        xb = x_all[bi]
        lg_ = F.linear(xb, gate1)
        vals, ii = torch.topk(lg_, SPARSE_K, dim=-1, sorted=False)
        ws = torch.softmax(vals * scale, -1)
        up_xb = F.linear(xb.bfloat16(), U).float()
        coef = torch.zeros_like(lg_).scatter(1, ii, ws * scale1 * up_xb.gather(1, ii))
        pred = coef @ D + xb @ W + b
        hidden = h_all[bi] + shared[bi] + pred
        logits = lm_head_m(lm.norm(hidden.to(torch.bfloat16))).float()
        loss = F.cross_entropy(logits, targets_all[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == 1 or step == args.steps:
            torch.set_grad_enabled(False)
            ev_v = eval_ffn(gate1, W, b, S - 1)
            ev_0 = eval_ffn(gate1, W, b, 0)
            row = {"step": step, "loss": float(loss.item()), "s0": ev_0, "val": ev_v,
                   "time": round(time.time() - t0, 1)}
            history.append(row)
            print(f"step {step} loss={loss.item():.4f} | s0 top1={ev_0['top1']:.4f} "
                  f"soft={ev_0['soft_mean']:.4f} | val top1={ev_v['top1']:.4f} "
                  f"soft={ev_v['soft_mean']:.4f} t={time.time()-t0:.1f}s", flush=True)
        del lg_, vals, ii, ws, up_xb, coef, pred, hidden, logits, loss
    res = {"args": vars(args), "scale": scale, "scale1": scale1,
           "normal": {"s0": eval_hidden(normal[0], 0), "val": eval_hidden(normal[S - 1], S - 1)},
           "before": before,
           "after": {"s0": eval_ffn(gate1, W, b, 0), "val": eval_ffn(gate1, W, b, S - 1)},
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
