"""Evaluate an exam2 checkpoint on a sample across scale values."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
D, INTER, NE = 2048, 512, 256
NK = NE * INTER
K = int(round(NK * 0.01))
N_POS = 4095


def get(k, idx):
    with safe_open(str(MODEL / idx[k]), framework="pt", device="cpu") as f:
        return f.get_tensor(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--sample", type=int, default=7)
    ap.add_argument("--scales", type=float, nargs="+", default=[12, 15.23, 18, 22, 26, 30, 35, 40])
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    gu = get(f"{key}.experts.gate_up_proj", idx).to("cuda", torch.bfloat16)
    U = gu[:, INTER:].reshape(NK, D).contiguous()
    del gu
    dw = get(f"{key}.experts.down_proj", idx).to("cuda", torch.bfloat16)
    Df = dw.permute(0, 2, 1).reshape(NK, D).contiguous().float()
    del dw
    Wr = get(f"{key}.gate.weight", idx).to("cuda", torch.float32)
    shg = get(f"{key}.shared_expert.gate_proj.weight", idx).to("cuda", torch.bfloat16)
    shu = get(f"{key}.shared_expert.up_proj.weight", idx).to("cuda", torch.bfloat16)
    shd = get(f"{key}.shared_expert.down_proj.weight", idx).to("cuda", torch.bfloat16)
    shg2 = get(f"{key}.shared_expert_gate.weight", idx).to("cuda", torch.bfloat16)
    lm_head = get("lm_head.weight", idx).to("cuda", torch.bfloat16)
    gamma = get("model.language_model.norm.weight", idx).to("cuda", torch.float32) + 1.0
    gate1 = torch.from_numpy(np.load(DATA / "fitlog/exam0_all/gate1_proj.npy")).to("cuda")
    sg = torch.from_numpy(np.load(args.ckpt / "s_gate.npy")).to("cuda")
    sr = torch.from_numpy(np.load(args.ckpt / "s_router.npy")).to("cuda")
    bb = torch.from_numpy(np.load(args.ckpt / "bias.npy")).to("cuda")
    x8 = np.load(DATA / "moe_as_ivf/layers/layer_39.npy", mmap_mode="r")
    xex = np.load(DATA / "fitlog/exam0/x_layer39_extra.npy", mmap_mode="r")
    h32 = np.load(DATA / "fitlog/exam2/h39_mid32.npy", mmap_mode="r")
    s = args.sample
    x = torch.from_numpy(np.array(x8[s] if s < 8 else xex[s - 8])[:N_POS]).cuda().float()
    h = torch.from_numpy(np.array(h32[s])[:N_POS]).cuda().float()
    tokens = np.load(DATA / "text/tokens.npy")[s]
    tgt = torch.from_numpy(tokens[1:N_POS + 1].astype(np.int64)).cuda()
    SR = sr.view(NE, INTER)

    @torch.no_grad()
    def eval_scale(sc, chunk=256):
        ranks, soft = [], []
        for st in range(0, N_POS, chunk):
            en = min(st + chunk, N_POS)
            xb_f = x[st:en]
            xb_bf = xb_f.to(torch.bfloat16)
            gx = xb_f @ gate1.T
            r = xb_f @ Wr.T
            logits = sg.unsqueeze(0) * gx + (r.unsqueeze(2) * SR.unsqueeze(0)).reshape(-1, NK) + bb
            vals, top = torch.topk(logits, K, dim=-1, sorted=False)
            w = torch.exp(vals)
            up_x = F.linear(xb_bf, U).float()
            coef = torch.zeros_like(logits).scatter(1, top, w * up_x.gather(1, top))
            ffn = sc * (coef @ Df)
            sh = F.linear(F.silu(F.linear(xb_bf, shg)) * F.linear(xb_bf, shu), shd)
            hidden = h[st:en] + (sh * torch.sigmoid(F.linear(xb_bf, shg2))).float() + ffn
            hb = hidden.to(torch.bfloat16)
            hf = hb.float()
            hn = (hf * torch.rsqrt(hf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma).to(torch.bfloat16)
            lg = F.linear(hn, lm_head).float()
            t = tgt[st:en]
            tl = lg.gather(1, t[:, None])
            ranks.append((lg > tl).sum(1).cpu())
            soft.append((tl.squeeze(1) - torch.logsumexp(lg, -1)).cpu())
        rk = torch.cat(ranks).numpy()
        ss = torch.cat(soft).numpy()
        return {"top1": float((rk < 1).mean()), "top10": float((rk < 10).mean()),
                "mean": float(rk.mean()), "soft_mean": float(ss.mean())}

    for sc in args.scales:
        print(sc, eval_scale(sc), flush=True)


if __name__ == "__main__":
    main()
