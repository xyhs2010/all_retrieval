"""exam3 last2: finetune layer38+39 gate1_proj + diff_weights with next-token logits loss."""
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
METRICS = ROOT / "exam/softmax/results/exam3_last2.json"
OUT = DATA / "softmax/exam3/last2"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
SPARSE_K = int(round(NK * 0.01))
SEQ = 1024
N_POS = 1023


class FixedKV:
    def __init__(self, k, v):
        self.k, self.v = k, v

    def update(self, key_states, value_states, layer_idx, kwargs=None):
        return self.k, self.v


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def gate1_dir(l):
    base = Path("/root/softmax_weights/exam0") if l < 20 else DATA / "softmax/exam0"
    return base / f"layer_{l:02d}"


def sparse_ffn(x, gate1, scale, scale1, up_x, D):
    lg = F.linear(x, gate1)
    vals, ii = torch.topk(lg, SPARSE_K, dim=-1, sorted=False)
    ws = torch.softmax(vals * scale, -1)
    coef = torch.zeros_like(lg).scatter(1, ii, ws * scale1 * up_x.gather(1, ii))
    return coef @ D


def metrics_from_logits(logits, tgt):
    tl = logits.gather(1, tgt[:, None])
    ranks = (logits > tl).sum(1).cpu().numpy()
    soft = (tl.squeeze(1) - torch.logsumexp(logits, dim=-1)).cpu().numpy()
    return {"top1": float((ranks < 1).mean()), "top10": float((ranks < 10).mean()),
            "mean_rank": float(ranks.mean()), "soft_mean": float(soft.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    d = np.load(CACHE)
    tokens = d["tokens"]  # (6,1024)
    S = tokens.shape[0]
    h38 = torch.from_numpy(d["h38"][:, :SEQ]).to("cuda", torch.float32)
    x38 = torch.from_numpy(d["x38"][:, :SEQ]).to("cuda", torch.float32)
    x38_bf = x38.bfloat16()
    targets = torch.from_numpy(tokens[:, 1:N_POS + 1]).long().to("cuda")
    kv39 = [(torch.from_numpy(d["k39"][si, :, :, :SEQ]).to("cuda", torch.bfloat16),
             torch.from_numpy(d["v39"][si, :, :, :SEQ]).to("cuda", torch.bfloat16))
            for si in range(S)]
    print(f"loaded {S} samples", flush=True)

    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    pre38 = "model.language_model.layers.38.mlp"
    pre39 = "model.language_model.layers.39.mlp"
    gu38 = get_tensor(idx_w, f"{pre38}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    U38 = gu38[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu38
    dw38 = get_tensor(idx_w, f"{pre38}.experts.down_proj").to("cuda", torch.bfloat16)
    D38 = dw38.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().float()
    del dw38
    sg38 = get_tensor(idx_w, f"{pre38}.shared_expert.gate_proj.weight").to("cuda", torch.bfloat16)
    su38 = get_tensor(idx_w, f"{pre38}.shared_expert.up_proj.weight").to("cuda", torch.bfloat16)
    sd38 = get_tensor(idx_w, f"{pre38}.shared_expert.down_proj.weight").to("cuda", torch.bfloat16)
    sw38 = get_tensor(idx_w, f"{pre38}.shared_expert_gate.weight").to("cuda", torch.bfloat16)
    with torch.no_grad():
        shared38 = torch.sigmoid(F.linear(x38_bf, sw38)) * F.linear(
            F.silu(F.linear(x38_bf, sg38)) * F.linear(x38_bf, su38), sd38)
        shared38 = shared38.float()
    del sg38, su38, sd38, sw38

    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    lm = model.model.language_model
    lm_head = model.lm_head
    layer39 = lm.layers[39]
    layer39.to("cuda:0")
    gu39 = layer39.mlp.experts.gate_up_proj.detach()
    U39 = gu39[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu39
    dw39 = layer39.mlp.experts.down_proj.detach()
    D39 = dw39.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().float()
    del dw39
    layer39.mlp.experts = None
    lm.norm.to("cuda:0")
    lm_head.to("cuda:0")
    torch.cuda.empty_cache()

    dummy = torch.zeros(1, SEQ, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
    full_pos = torch.arange(SEQ, device="cuda:0").view(1, 1, -1).expand(4, 1, -1)
    text_pos = full_pos[0]
    pe = tuple(t.to("cuda:0") for t in lm.rotary_emb(dummy, full_pos[1:]))
    mask_kwargs = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
                   "cache": None, "position_ids": text_pos}
    m_full = create_causal_mask(**mask_kwargs)
    if m_full is not None:
        m_full = m_full.to("cuda:0")

    m38 = json.loads((gate1_dir(38) / "meta.json").read_text())
    m39 = json.loads((gate1_dir(39) / "meta.json").read_text())
    w38 = DATA / "softmax/exam2/layer_38"
    w39 = DATA / "softmax/exam2/layer_39"
    g38_i = torch.from_numpy(np.load(gate1_dir(38) / "gate1_proj.npy")).to("cuda", torch.float32)
    g39_i = torch.from_numpy(np.load(gate1_dir(39) / "gate1_proj.npy")).to("cuda", torch.float32)
    Wd38_i = torch.from_numpy(np.load(w38 / "diff_W.npy").astype(np.float32)).to("cuda")
    bd38_i = torch.from_numpy(np.load(w38 / "diff_b.npy")).to("cuda")
    Wd39_i = torch.from_numpy(np.load(w39 / "diff_W.npy").astype(np.float32)).to("cuda")
    bd39_i = torch.from_numpy(np.load(w39 / "diff_b.npy")).to("cuda")
    del model

    def forward_sample(si, g38, Wd38, bd38, g39, Wd39, bd39):
        xb = x38[si]
        u38 = F.linear(x38_bf[si], U38).float()
        f38 = sparse_ffn(xb, g38, m38["scale"], m38["scale1"], u38, D38) + xb @ Wd38 + bd38
        h39 = h38[si] + shared38[si] + f38
        h39_bf = h39.to(torch.bfloat16)
        xin = layer39.input_layernorm(h39_bf).unsqueeze(0)
        a_out, _ = layer39.self_attn(hidden_states=xin, position_embeddings=pe,
                                     attention_mask=m_full, position_ids=text_pos,
                                     cache=FixedKV(*kv39[si]))
        h_mid = h39 + a_out.squeeze(0).float()
        x39_bf = layer39.post_attention_layernorm(h_mid.to(torch.bfloat16))
        x39 = x39_bf.float()
        sh39 = (torch.sigmoid(layer39.mlp.shared_expert_gate(x39_bf)) *
                layer39.mlp.shared_expert(x39_bf)).float()
        u39 = F.linear(x39_bf, U39).float()
        f39 = sparse_ffn(x39, g39, m39["scale"], m39["scale1"], u39, D39) + x39 @ Wd39 + bd39
        return h_mid + sh39 + f39

    torch.set_grad_enabled(False)
    def eval_ffn(g38, Wd38, bd38, g39, Wd39, bd39, si):
        with torch.inference_mode():
            hidden = forward_sample(si, g38, Wd38, bd38, g39, Wd39, bd39)
            outs = []
            hidden = hidden[:N_POS]
            for st in range(0, N_POS, 128):
                hn = lm.norm(hidden[st:st + 128].to(torch.bfloat16))
                outs.append(lm_head(hn).float())
            logits = torch.cat(outs)
        return metrics_from_logits(logits, targets[si])

    before = eval_ffn(g38_i, Wd38_i, bd38_i, g39_i, Wd39_i, bd39_i, S - 1)
    print("before val:", before, flush=True)

    g38 = torch.nn.Parameter(g38_i)
    Wd38 = torch.nn.Parameter(Wd38_i)
    bd38 = torch.nn.Parameter(bd38_i)
    g39 = torch.nn.Parameter(g39_i)
    Wd39 = torch.nn.Parameter(Wd39_i)
    bd39 = torch.nn.Parameter(bd39_i)
    del g38_i, g39_i, Wd38_i, bd38_i, Wd39_i, bd39_i
    opt = torch.optim.AdamW([g38, Wd38, bd38, g39, Wd39, bd39], lr=args.lr, weight_decay=0.0)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    history = []
    for step in range(1, args.steps + 1):
        torch.set_grad_enabled(True)
        si = int(rng.integers(0, S - 1))
        hidden = forward_sample(si, g38, Wd38, bd38, g39, Wd39, bd39)
        logits = lm_head(lm.norm(hidden[:N_POS].to(torch.bfloat16))).float()
        loss = F.cross_entropy(logits, targets[si])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == 1 or step == args.steps:
            torch.set_grad_enabled(False)
            ev = eval_ffn(g38, Wd38, bd38, g39, Wd39, bd39, S - 1)
            history.append({"step": step, "loss": float(loss.item()), "val": ev,
                            "time": round(time.time() - t0, 1)})
            print(f"step {step} loss={loss.item():.4f} val top1={ev['top1']:.4f} "
                  f"soft={ev['soft_mean']:.4f} t={time.time()-t0:.1f}s", flush=True)
        del hidden, logits, loss
    res = {"args": vars(args), "before": before,
           "after": eval_ffn(g38, Wd38, bd38, g39, Wd39, bd39, S - 1),
           "history": history}
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(res, indent=2))
    if args.save:
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(OUT / "gate1_38.npy", g38.detach().cpu().numpy().astype(np.float16))
        np.save(OUT / "diff_38_W.npy", Wd38.detach().cpu().numpy().astype(np.float16))
        np.save(OUT / "diff_38_b.npy", bd38.detach().cpu().numpy().astype(np.float32))
        np.save(OUT / "gate1_39.npy", g39.detach().cpu().numpy().astype(np.float16))
        np.save(OUT / "diff_39_W.npy", Wd39.detach().cpu().numpy().astype(np.float16))
        np.save(OUT / "diff_39_b.npy", bd39.detach().cpu().numpy().astype(np.float32))


if __name__ == "__main__":
    main()
