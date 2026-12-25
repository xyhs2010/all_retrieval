"""exam5 last-2-layer finetune: layer38+39 gate1_w + diff linear terms, fixed normal layer39 KV."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
CACHE = DATA / "tune/cache_last2_6samples.npz"
GATE1 = DATA / "tune/exam3"
OUT = DATA / "tune/exam5"
METRICS = ROOT / "exam/tune/results/exam5_last2_metrics.json"

HIDDEN, INTER, NK = 2048, 512, 256 * 512
SEQ = 511  # hidden positions 0..510, predict tokens 1..511 == 511 targets
CTX = 512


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
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--freeze-gate1", action="store_true")
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--val-samples", type=int, default=1)
    ap.add_argument("--wd", type=float, default=0.0)
    args = ap.parse_args()

    d = np.load(args.cache)
    tokens = d["tokens"]  # (6, 1024)
    S = tokens.shape[0]
    x38_all = torch.from_numpy(d["x38"][:, :SEQ]).to("cuda", torch.float32)
    h38_all = torch.from_numpy(d["h38"][:, :SEQ]).to("cuda", torch.float32)
    targets_all = torch.from_numpy(tokens[:, 1:CTX]).long().to("cuda")  # (S, 511)
    kv39 = [(torch.from_numpy(d["k39"][si, :, :, :SEQ]).to("cuda", torch.bfloat16),
             torch.from_numpy(d["v39"][si, :, :, :SEQ]).to("cuda", torch.bfloat16))
            for si in range(S)]
    print(f"loaded {S} samples", flush=True)

    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    pre38 = "model.language_model.layers.38.mlp"
    pre39 = "model.language_model.layers.39.mlp"
    gu38 = get_tensor(idx_w, f"{pre38}.experts.gate_up_proj")
    U38 = gu38[:, INTER:].reshape(NK, HIDDEN).to("cuda", torch.float32)
    del gu38
    dw38 = get_tensor(idx_w, f"{pre38}.experts.down_proj")
    D38 = dw38.permute(0, 2, 1).reshape(NK, HIDDEN).to("cuda", torch.float32)
    del dw38
    sg38 = get_tensor(idx_w, f"{pre38}.shared_expert.gate_proj.weight").to("cuda", torch.float32)
    su38 = get_tensor(idx_w, f"{pre38}.shared_expert.up_proj.weight").to("cuda", torch.float32)
    sd38 = get_tensor(idx_w, f"{pre38}.shared_expert.down_proj.weight").to("cuda", torch.float32)
    sw38 = get_tensor(idx_w, f"{pre38}.shared_expert_gate.weight").to("cuda", torch.float32)
    with torch.no_grad():
        shared38 = torch.sigmoid(F.linear(x38_all, sw38)) * F.linear(
            F.silu(F.linear(x38_all, sg38)) * F.linear(x38_all, su38), sd38)
        del sg38, su38, sd38, sw38
        torch.cuda.empty_cache()

    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.eval()
    lm = model.model.language_model
    layer39 = lm.layers[39]
    layer39.to("cuda:0")
    gu39 = layer39.mlp.experts.gate_up_proj.detach()
    U39 = gu39[:, INTER:].reshape(NK, HIDDEN).to(torch.float32)
    del gu39
    dw39 = layer39.mlp.experts.down_proj.detach()
    D39 = dw39.permute(0, 2, 1).reshape(NK, HIDDEN).to(torch.float32)
    del dw39
    layer39.mlp.experts = None
    torch.cuda.empty_cache()

    gamma = 1.0 + get_tensor(idx_w, "model.language_model.norm.weight").to("cuda", torch.float32)
    lm_head = get_tensor(idx_w, "lm_head.weight").to("cuda", torch.float32)

    dummy = torch.zeros(1, SEQ, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
    full_pos = torch.arange(SEQ, device="cuda:0").view(1, 1, -1).expand(4, 1, -1)
    text_pos = full_pos[0]
    pe = tuple(t.to("cuda:0") for t in lm.rotary_emb(dummy, full_pos[1:]))
    mask_kwargs = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
                   "cache": None, "position_ids": text_pos}
    m_full = create_causal_mask(**mask_kwargs)
    if m_full is not None:
        m_full = m_full.to("cuda:0")

    W1_38 = torch.nn.Parameter(torch.from_numpy(np.load(GATE1 / "layer_38_both_W.npy").astype(np.float32)).to("cuda"))
    W1_39 = torch.nn.Parameter(torch.from_numpy(np.load(GATE1 / "layer_39_both_W.npy").astype(np.float32)).to("cuda"))
    Wd38 = torch.nn.Parameter(torch.zeros(HIDDEN, HIDDEN, device="cuda"))
    bd38 = torch.nn.Parameter(torch.zeros(HIDDEN, device="cuda"))
    Wd39 = torch.nn.Parameter(torch.zeros(HIDDEN, HIDDEN, device="cuda"))
    bd39 = torch.nn.Parameter(torch.zeros(HIDDEN, device="cuda"))

    def forward_sample(si):
        xb = x38_all[si]
        t38 = F.linear(xb, W1_38)
        u38 = F.linear(xb, U38)
        f38 = (t38 * u38) @ D38 + xb @ Wd38 + bd38
        h39 = h38_all[si] + shared38[si] + f38
        h39_bf = h39.to(torch.bfloat16)
        xin = layer39.input_layernorm(h39_bf).unsqueeze(0)
        a_out, _ = layer39.self_attn(hidden_states=xin, position_embeddings=pe,
                                     attention_mask=m_full, position_ids=text_pos,
                                     cache=FixedKV(*kv39[si]))
        h_mid = h39 + a_out.squeeze(0).float()
        x39_bf = layer39.post_attention_layernorm(h_mid.to(torch.bfloat16))
        x39 = x39_bf.float()
        sh39 = torch.sigmoid(layer39.mlp.shared_expert_gate(x39_bf)) * layer39.mlp.shared_expert(x39_bf)
        t39 = F.linear(x39, W1_39)
        u39 = F.linear(x39, U39)
        f39 = (t39 * u39) @ D39 + x39 @ Wd39 + bd39
        return h_mid + sh39.float() + f39

    val_ids = list(range(S - args.val_samples, S))
    train_ids = list(range(0, S - args.val_samples))

    def eval_sample(si):
        out_r, out_s = [], []
        with torch.inference_mode():
            hidden = forward_sample(si)
            hn = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma
            logits = hn @ lm_head.T
            tgt = targets_all[si]
            tl = logits.gather(1, tgt[:, None])
            out_r.append((logits > tl).sum(1).cpu().numpy())
            out_s.append((tl.squeeze(1) - torch.logsumexp(logits, dim=-1)).cpu().numpy())
        return np.concatenate(out_r), np.concatenate(out_s)

    def eval_all():
        rs, ss = [], []
        for si in val_ids:
            r, s = eval_sample(si)
            rs.append(r); ss.append(s)
        r = np.concatenate(rs); s = np.concatenate(ss)
        return {"top1": float((r < 1).mean()), "mean_rank": float(r.mean()),
                "median_rank": float(np.median(r)), "soft_mean": float(s.mean()),
                "top128": float((r < 128).mean())}

    before = eval_all()
    print("before:", before, flush=True)

    params = [Wd38, bd38, Wd39, bd39]
    if not args.freeze_gate1:
        params = [W1_38, W1_39] + params
    else:
        W1_38.requires_grad_(False)
        W1_39.requires_grad_(False)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        si = int(train_ids[int(rng.integers(0, len(train_ids)))])
        hidden = forward_sample(si)
        hn = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma
        logits = hn @ lm_head.T
        loss = F.cross_entropy(logits, targets_all[si])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == 1:
            print(f"step {step} loss={loss.item():.4f} ({time.time() - t0:.1f}s)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            vm = eval_all()
            print(f"  val@{step}: top1={vm['top1']:.4f} soft={vm['soft_mean']:.4f} "
                  f"mean={vm['mean_rank']:.1f}", flush=True)
        del hidden, hn, logits, loss
        torch.cuda.empty_cache()
    after = eval_all()
    print("after:", after, flush=True)
    row = {"steps": args.steps, "lr": args.lr, "before": before, "after": after,
           "train_seconds": time.time() - t0}
    metrics = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    metrics[f"lr{args.lr}_steps{args.steps}"] = row
    METRICS.write_text(json.dumps(metrics, indent=2))
    if args.save:
        OUT.mkdir(parents=True, exist_ok=True)
        for tag, t in (("38", W1_38), ("39", W1_39)):
            np.save(OUT / f"last2_lr{args.lr}_steps{args.steps}_W{tag}.npy", t.detach().half().cpu().numpy())
        np.save(OUT / f"last2_lr{args.lr}_steps{args.steps}_Wd38.npy", Wd38.detach().cpu().numpy())
        np.save(OUT / f"last2_lr{args.lr}_steps{args.steps}_bd38.npy", bd38.detach().cpu().numpy())
        np.save(OUT / f"last2_lr{args.lr}_steps{args.steps}_Wd39.npy", Wd39.detach().cpu().numpy())
        np.save(OUT / f"last2_lr{args.lr}_steps{args.steps}_bd39.npy", bd39.detach().cpu().numpy())


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    main()
