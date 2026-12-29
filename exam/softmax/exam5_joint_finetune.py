"""Joint 40-layer exam5 dense+diff finetune with gt logits on sample0 4096 (train 3584 / val 511)."""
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
EX5 = DATA / "softmax/exam5_8x"
OUT = DATA / "softmax/exam5/joint_finetune"
RES = ROOT / "exam/softmax/results/exam5_joint_finetune.json"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
T, N_POS, N_TR = 4096, 4095, 3584
CHUNK = 256


class FixedKV:
    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        return self.k, self.v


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
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--loss-tokens", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lr-scale1", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)

    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lm = model.model.language_model
    lm.embed_tokens.to("cuda:0")
    lm_head = model.lm_head.weight.to("cuda:0")
    gamma = get_tensor(json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"],
                       "model.language_model.norm.weight").to("cuda:0", torch.float32) + 1.0
    layers = lm.layers
    for l in range(40):
        layer = layers[l]
        layer.input_layernorm.to("cuda:0")
        layer.post_attention_layernorm.to("cuda:0")
        if layer.block_type == "full_attention":
            layer.self_attn.to("cuda:0")
        else:
            layer.linear_attn.to("cuda:0")
        layer.mlp.shared_expert.to("cuda:0")
        layer.mlp.shared_expert_gate.to("cuda:0")
    torch.cuda.empty_cache()

    d = np.load(DATA / "softmax/exam4/normal4096.npz")
    tokens_np = d["tokens"]
    kv = {l: (torch.from_numpy(d[f"k{l}"]).to(torch.bfloat16).to("cuda:0"),
              torch.from_numpy(d[f"v{l}"]).to(torch.bfloat16).to("cuda:0"))
          for l in range(40) if f"k{l}" in d.files}
    ids = torch.from_numpy(tokens_np.astype(np.int64)).unsqueeze(0).to("cuda:0")
    tgt_all = torch.from_numpy(tokens_np[1:N_POS + 1].astype(np.int64)).to("cuda:0")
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

    s_list, s1_list, W_list, b_list, chain = [], [], [], [], []
    for l in range(40):
        meta4 = json.loads((EX4 / f"layer_{l:02d}" / "meta.json").read_text())
        s = torch.nn.Parameter(torch.from_numpy(np.load(EX4 / f"layer_{l:02d}" / "s.npy")).to("cuda", torch.float32))
        s1 = torch.nn.Parameter(torch.tensor(float(meta4["scale1"]), device="cuda"))
        W = torch.nn.Parameter(torch.from_numpy(np.load(EX5 / f"layer_{l:02d}" / "diff_W.npy").astype(np.float32)).to("cuda"))
        b = torch.nn.Parameter(torch.from_numpy(np.load(EX5 / f"layer_{l:02d}" / "diff_b.npy")).to("cuda"))
        s_list.append(s); s1_list.append(s1); W_list.append(W); b_list.append(b)
        chain.extend([s, W, b])
    print("params ready", flush=True)

    def make_fn(l):
        def chunk_fn(xb, s_l, s1_l, W_l, b_l, Gf, U, D, shared_c):
            xf = xb.float()
            up_x = F.linear(xb, U).float()
            logits = F.linear(xf, Gf) * s_l
            w = torch.softmax(logits, dim=-1)
            pred = (w * s1_l * up_x) @ D + xf @ W_l + b_l
            return (shared_c + pred.to(torch.bfloat16))

        def fn(h, s_l, s1_l, W_l, b_l):
            layer = layers[l]
            mlp = layer.mlp
            xin = layer.input_layernorm(h)
            if layer.block_type == "full_attention":
                a_out, _ = layer.self_attn(hidden_states=xin, position_embeddings=pe,
                                           attention_mask=m_full, position_ids=text_pos,
                                           cache=FixedKV(*kv[l]))
            else:
                a_out = layer.linear_attn(hidden_states=xin, cache=None, attention_mask=m_lin)
            hmid = h + a_out
            x2 = layer.post_attention_layernorm(hmid)
            x2d = x2.reshape(-1, HIDDEN)
            gu = mlp.experts.gate_up_proj
            Gf = gu[:, :INTER].reshape(NK, HIDDEN).to("cuda:0", torch.float32)
            U = gu[:, INTER:].reshape(NK, HIDDEN).to("cuda:0", torch.bfloat16)
            D = mlp.experts.down_proj.permute(0, 2, 1).reshape(NK, HIDDEN).to("cuda:0", torch.float32)
            shared = torch.sigmoid(mlp.shared_expert_gate(x2d)) * mlp.shared_expert(x2d)
            outs = []
            for st in range(0, T, CHUNK):
                en = min(st + CHUNK, T)
                outs.append(chunk_fn(x2d[st:en], s_l, s1_l, W_l, b_l, Gf, U, D, shared[st:en]))
            out = torch.cat(outs, 0)
            res = hmid + out.reshape(hmid.shape)
            return res
        return fn

    fns = [make_fn(l) for l in range(40)]

    def forward_hidden(grad=True):
        if grad:
            torch.set_grad_enabled(True)
        else:
            torch.set_grad_enabled(False)
        hidden = lm.embed_tokens(ids)
        for l in range(40):
            if grad:
                hidden = checkpoint(fns[l], hidden, s_list[l], s1_list[l], W_list[l], b_list[l],
                                    use_reentrant=True)
            else:
                hidden = fns[l](hidden, s_list[l], s1_list[l], W_list[l], b_list[l])
        return hidden[0]

    def eval_both(chunk=256):
        torch.set_grad_enabled(False)
        h = forward_hidden(False)
        out = {}
        for name, sl in (("train", slice(0, N_TR)), ("val", slice(N_TR, N_POS))):
            ranks, soft = [], []
            for st in range(sl.start, sl.stop, chunk):
                en = min(st + chunk, sl.stop)
                hb = h[st:en].to(torch.bfloat16)
                hf = hb.float()
                hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
                logits = F.linear(hn, lm_head).float()
                t = tgt_all[st:en]
                tl = logits.gather(1, t[:, None])
                ranks.append((logits > tl).sum(1).cpu())
                soft.append((tl.squeeze(1) - torch.logsumexp(logits, -1)).cpu())
            r = torch.cat(ranks).numpy()
            ss = torch.cat(soft).numpy()
            out[name] = {"top1": float((r < 1).mean()), "top10": float((r < 10).mean()),
                         "mean": float(r.mean()), "soft_mean": float(ss.mean())}
        return out

    t0 = time.time()
    before = eval_both()
    print(f"before ({time.time()-t0:.1f}s):", before, flush=True)
    opt = torch.optim.AdamW([{"params": chain, "lr": args.lr},
                             {"params": s1_list, "lr": args.lr_scale1}], weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    history = []
    best_soft, best_state = before["val"]["soft_mean"], None
    for step in range(1, args.steps + 1):
        torch.set_grad_enabled(True)
        ts = time.time()
        h = forward_hidden(True)
        print(f"after fwd mem={torch.cuda.memory_allocated()/2**30:.2f}G", flush=True)
        sel = torch.from_numpy(rng.choice(N_TR, size=args.loss_tokens, replace=False)).to("cuda")
        hsel = h[sel].to(torch.bfloat16)
        hf = hsel.float()
        hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
        logits = F.linear(hn, lm_head).float()
        loss = F.cross_entropy(logits, tgt_all[sel])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tstep = time.time() - ts
        del h, hsel, hf, hn, logits, loss
        torch.cuda.empty_cache()
        if step % args.eval_every == 0 or step == args.steps:
            evb = eval_both()
            ev, ev_tr = evb["val"], evb["train"]
            row = {"step": step, "train": ev_tr, "val": ev, "train_seconds": round(tstep, 1),
                   "total": round(time.time() - t0, 1)}
            history.append(row)
            print(f"step {step}: train top1={ev_tr['top1']:.4f} soft={ev_tr['soft_mean']:.4f} | "
                  f"val top1={ev['top1']:.4f} soft={ev['soft_mean']:.4f} "
                  f"step_t={tstep:.1f}s total={time.time()-t0:.1f}s", flush=True)
            if ev["soft_mean"] > best_soft:
                best_soft = ev["soft_mean"]
                best_state = ([p.detach().clone() for p in chain],
                              [p.detach().clone() for p in s1_list])
    res = {"args": vars(args), "before": before, "history": history,
           "best_val_soft": best_soft}
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(res, indent=2))
    if args.save and best_state is not None:
        OUT.mkdir(parents=True, exist_ok=True)
        params, s1s = best_state
        for l in range(40):
            od = OUT / f"layer_{l:02d}"
            od.mkdir(parents=True, exist_ok=True)
            np.save(od / "s.npy", params[3 * l].cpu().numpy())
            np.save(od / "diff_W.npy", params[3 * l + 1].cpu().numpy().astype(np.float16))
            np.save(od / "diff_b.npy", params[3 * l + 2].cpu().numpy().astype(np.float32))
            meta = json.loads((EX4 / f"layer_{l:02d}" / "meta.json").read_text())
            meta["scale1"] = float(s1s[l].item())
            (od / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
