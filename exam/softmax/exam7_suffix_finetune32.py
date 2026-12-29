"""exam7 8x data: finetune exam6 diff_weights for last k layers jointly (scale fixed), all-replaced base."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
EX4 = DATA / "softmax/exam4_8x"
EX6 = DATA / "softmax/exam6_8x"
EX7 = DATA / "softmax/exam7"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
SPARSE_K = int(round(NK * 0.01))
T, N_POS, N_TR, NS = 4096, 4095, 3584, 8
CHUNK = 256


class FixedKV:
    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        return self.k, self.v


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--loss-tokens", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--full-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--train-samples", type=int, default=32)
    ap.add_argument("--eval-samples", type=int, default=8)
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--load-dir", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    start = 40 - args.k
    NS_tot = args.n_samples
    NS_eval = args.eval_samples
    NS_train = args.train_samples

    tokens_all = np.load(DATA / "text/tokens.npy")[:NS_tot, :T]
    layer_inputs = np.load(EX7 / "exam6_layer_inputs32.npy", mmap_mode="r")
    tgt_all = [torch.from_numpy(tokens_all[s, 1:N_POS + 1].astype(np.int64)).to("cuda:0") for s in range(NS_tot)]
    h0_list = [torch.from_numpy(np.array(layer_inputs[start, s])).unsqueeze(0).to("cuda:0", torch.bfloat16)
               for s in range(NS_tot)]

    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lm = model.model.language_model
    lm_head = model.lm_head.weight.to("cuda:0")
    gamma = get_tensor(json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"],
                       "model.language_model.norm.weight").to("cuda:0", torch.float32) + 1.0
    layers = lm.layers

    dummy = torch.zeros(1, T, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
    full_pos = torch.arange(T, device="cuda:0").view(1, 1, -1).expand(4, 1, -1)
    text_pos = full_pos[0]
    pe = tuple(t.to("cuda:0") for t in lm.rotary_emb(dummy, full_pos[1:]))
    mask_kwargs = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
                   "cache": None, "position_ids": text_pos}
    m_full = create_causal_mask(**mask_kwargs)
    m_lin = create_recurrent_attention_mask(**mask_kwargs)
    if m_full is not None:
        m_full = m_full.to("cuda:0")
    if m_lin is not None:
        m_lin = m_lin.to("cuda:0")

    # load needed KV into GPU per sample
    kv_gpu = []
    for s in range(NS_tot):
        d = np.load(EX7 / f"kv32_s{s}.npz")
        kv_gpu.append({l: (torch.from_numpy(d[f"k{l}"]).to(torch.bfloat16).to("cuda:0"),
                           torch.from_numpy(d[f"v{l}"]).to(torch.bfloat16).to("cuda:0"))
                       for l in range(start, 40) if f"k{l}" in d.files})

    s_list, G_list, U_list, D_list, Wr_list = [], [], [], [], []
    for l in range(start, 40):
        layer = layers[l]
        layer.input_layernorm.to("cuda:0")
        layer.post_attention_layernorm.to("cuda:0")
        if layer.block_type == "full_attention":
            layer.self_attn.to("cuda:0")
        else:
            layer.linear_attn.to("cuda:0")
        layer.mlp.shared_expert.to("cuda:0")
        layer.mlp.shared_expert_gate.to("cuda:0")
        layer.mlp.gate.to("cuda:0")
        gu = layer.mlp.experts.gate_up_proj
        G_list.append(gu[:, :INTER].reshape(NK, HIDDEN).contiguous().to("cuda:0"))
        U_list.append(gu[:, INTER:].reshape(NK, HIDDEN).contiguous().to("cuda:0"))
        D_list.append(layer.mlp.experts.down_proj.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().to("cuda:0"))
        Wr_list.append(layer.mlp.gate.weight)
        s_list.append(torch.from_numpy(np.load(EX4 / f"layer_{l:02d}" / "s.npy")).to("cuda:0"))
    torch.cuda.empty_cache()

    W_list, b_list = [], []
    for l in range(start, 40):
        W_list.append(torch.nn.Parameter(
            torch.from_numpy(np.load(EX6 / f"layer_{l:02d}" / "diff_W.npy").astype(np.float32)).to("cuda:0")))
        b_list.append(torch.nn.Parameter(
            torch.from_numpy(np.load(EX6 / f"layer_{l:02d}" / "diff_b.npy")).to("cuda:0")))
    if args.load_dir:
        for i, l in enumerate(range(start, 40)):
            ld = Path(args.load_dir) / f"layer_{l:02d}"
            if (ld / "diff_W.npy").exists():
                W_list[i].data.copy_(torch.from_numpy(np.load(ld / "diff_W.npy").astype(np.float32)).to("cuda:0"))
                b_list[i].data.copy_(torch.from_numpy(np.load(ld / "diff_b.npy")).to("cuda:0"))
    chain = []
    for W, b in zip(W_list, b_list):
        chain.extend([W, b])
    print(f"mem preload {torch.cuda.memory_allocated()/2**30:.2f}G", flush=True)

    def make_fns(s):
        fns = []
        for i, l in enumerate(range(start, 40)):
            layer = layers[l]
            Gf, U, D, Wr, sv = G_list[i], U_list[i], D_list[i], Wr_list[i], s_list[i]

            def fn(h, W_l, b_l, l=l, layer=layer, Gf=Gf, U=U, D=D, Wr=Wr, sv=sv):
                mlp = layer.mlp
                xin = layer.input_layernorm(h)
                if layer.block_type == "full_attention":
                    a_out, _ = layer.self_attn(hidden_states=xin, position_embeddings=pe,
                                               attention_mask=m_full, position_ids=text_pos,
                                               cache=FixedKV(*kv_gpu[s][l]))
                else:
                    a_out = layer.linear_attn(hidden_states=xin, cache=None, attention_mask=m_lin)
                hmid = h + a_out
                x2 = layer.post_attention_layernorm(hmid)
                x2d = x2.reshape(-1, HIDDEN)
                shared = torch.sigmoid(mlp.shared_expert_gate(x2d)) * mlp.shared_expert(x2d)
                out = torch.empty(T, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
                for st in range(0, T, CHUNK):
                    en = min(st + CHUNK, T)
                    xb = x2d[st:en]
                    xf = xb.float()
                    g = F.linear(xb, Gf).float()
                    _, ii = torch.topk(g * sv, SPARSE_K, dim=-1, sorted=False)
                    up_sel = F.linear(xb, U).float().gather(1, ii)
                    rw = torch.softmax(F.linear(xb, Wr).float() * 2.0, dim=-1)
                    coef = torch.zeros_like(g).scatter(
                        1, ii, rw.gather(1, ii // INTER) * g.gather(1, ii) * up_sel)
                    pred = (coef.bfloat16() @ D).float() + xf @ W_l + b_l
                    out[st:en] = shared[st:en] + pred.to(torch.bfloat16)
                return hmid + out.reshape(hmid.shape)
            fns.append(fn)
        return fns

    fns_all = [make_fns(s) for s in range(NS_tot)]

    def forward_hidden(s, grad):
        h = h0_list[s]
        if grad:
            torch.set_grad_enabled(True)
            for i in range(args.k):
                h = checkpoint(fns_all[s][i], h, W_list[i], b_list[i], use_reentrant=True)
        else:
            torch.set_grad_enabled(False)
            for i in range(args.k):
                h = fns_all[s][i](h, W_list[i], b_list[i])
        return h[0]

    @torch.inference_mode()
    def eval_slice(s, sl, chunk=256):
        h = forward_hidden(s, False)
        ranks, soft = [], []
        for st in range(sl.start, sl.stop, chunk):
            en = min(st + chunk, sl.stop)
            hb = h[st:en].to(torch.bfloat16)
            hf = hb.float()
            hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
            logits = F.linear(hn, lm_head).float()
            t = tgt_all[s][st:en]
            tl = logits.gather(1, t[:, None])
            ranks.append((logits > tl).sum(1).cpu())
            soft.append((tl.squeeze(1) - torch.logsumexp(logits, -1)).cpu())
        r = torch.cat(ranks).numpy()
        ss = torch.cat(soft).numpy()
        return r, ss

    def eval_all(n_s=None):
        ranks, soft = [], []
        ns = NS_eval if n_s is None else n_s
        for s in range(ns):
            r, ss = eval_slice(s, slice(N_TR, N_POS))
            ranks.append(r); soft.append(ss)
        r = np.concatenate(ranks); ss = np.concatenate(soft)
        out = {"top1": float((r < 1).mean()), "top10": float((r < 10).mean()),
               "mean": float(r.mean()), "soft_mean": float(ss.mean())}
        tr, ts = eval_slice(0, slice(0, N_TR))
        out["train_s0"] = {"top1": float((tr < 1).mean()), "soft_mean": float(ts.mean())}
        return out

    t0 = time.time()
    before = eval_all()
    print(f"k={args.k} 8x before ({time.time()-t0:.1f}s):", before, flush=True)
    opt = torch.optim.AdamW([{"params": chain, "lr": args.lr}], weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    history = []
    best_soft, best_state = before["soft_mean"], None
    for step in range(1, args.steps + 1):
        torch.set_grad_enabled(True)
        ts = time.time()
        s = int(rng.integers(0, NS_train))
        h = forward_hidden(s, True)
        sel = torch.from_numpy(rng.choice(N_TR, size=args.loss_tokens, replace=False)).to("cuda:0")
        hb = h[sel].to(torch.bfloat16)
        hf = hb.float()
        hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
        logits = F.linear(hn, lm_head).float()
        loss = F.cross_entropy(logits, tgt_all[s][sel])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tstep = time.time() - ts
        del h, hb, hf, hn, logits, loss
        torch.cuda.empty_cache()
        if step == 1:
            print(f"mem after step1 peak {torch.cuda.max_memory_allocated()/2**30:.2f}G", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ev = eval_all()
            row = {"step": step, "val": ev, "train_seconds": round(tstep, 1),
                   "total": round(time.time() - t0, 1)}
            history.append(row)
            ts0 = ev["train_s0"]
            print(f"k={args.k} step {step}: val top1={ev['top1']:.4f} soft={ev['soft_mean']:.4f} | "
                  f"train_s0 top1={ts0['top1']:.4f} soft={ts0['soft_mean']:.4f} "
                  f"step_t={tstep:.1f}s total={time.time()-t0:.1f}s", flush=True)
            if ev["soft_mean"] > best_soft:
                best_soft = ev["soft_mean"]
                best_state = [p.detach().clone() for p in chain]
                if args.save_dir:
                    for i, l in enumerate(range(start, 40)):
                        od = Path(args.save_dir) / f"layer_{l:02d}"
                        od.mkdir(parents=True, exist_ok=True)
                        np.save(od / "diff_W.npy", best_state[2 * i].cpu().numpy().astype(np.float16))
                        np.save(od / "diff_b.npy", best_state[2 * i + 1].cpu().numpy().astype(np.float32))
            if args.full_every and (step % args.full_every == 0) and NS_tot != NS_eval:
                fv = eval_all(NS_tot)
                row["full_val"] = fv
                print(f"k={args.k} step {step} FULL32: top1={fv['top1']:.4f} soft={fv['soft_mean']:.4f}", flush=True)
                history[-1] = row
    full = eval_all(NS_tot) if NS_tot != NS_eval else None
    res = {"args": vars(args), "before": before, "history": history,
           "best_val_soft": best_soft, "full_val": full}
    RES = ROOT / f"exam/softmax/results/exam7_32x_k{args.k}_tr{NS_train}.json"
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(res, indent=2))
    print("FULL_VAL", full, flush=True)
    if args.save_dir and best_state is not None:
        for i, l in enumerate(range(start, 40)):
            od = Path(args.save_dir) / f"layer_{l:02d}"
            od.mkdir(parents=True, exist_ok=True)
            np.save(od / "diff_W.npy", best_state[2 * i].cpu().numpy().astype(np.float16))
            np.save(od / "diff_b.npy", best_state[2 * i + 1].cpu().numpy().astype(np.float32))


if __name__ == "__main__":
    main()
