"""Evaluate exam2 checkpoints (and normal FFN) on sample7 + 8 extra validation samples."""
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
D, INTER, NE, TOPK = 2048, 512, 256, 8
NK = NE * INTER
K = int(round(NK * 0.01))
N_POS = 4095


def get(k, idx):
    with safe_open(str(MODEL / idx[k]), framework="pt", device="cpu") as f:
        return f.get_tensor(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, action="append", default=[])
    ap.add_argument("--normal", action="store_true")
    ap.add_argument("--val8", action="store_true")
    ap.add_argument("--sample7", action="store_true")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    gu = get(f"{key}.experts.gate_up_proj", idx).to("cuda", torch.bfloat16)
    G = gu[:, :INTER].reshape(NK, D).contiguous() if args.normal else None
    U = gu[:, INTER:].reshape(NK, D).contiguous()
    del gu
    dw = get(f"{key}.experts.down_proj", idx).to("cuda", torch.bfloat16)
    Db = dw.permute(0, 2, 1).reshape(NK, D).contiguous()
    Df = Db.float()
    del dw
    Wr = get(f"{key}.gate.weight", idx).to("cuda", torch.float32)
    Wr_bf = Wr.to(torch.bfloat16)
    shg = get(f"{key}.shared_expert.gate_proj.weight", idx).to("cuda", torch.bfloat16)
    shu = get(f"{key}.shared_expert.up_proj.weight", idx).to("cuda", torch.bfloat16)
    shd = get(f"{key}.shared_expert.down_proj.weight", idx).to("cuda", torch.bfloat16)
    shg2 = get(f"{key}.shared_expert_gate.weight", idx).to("cuda", torch.bfloat16)
    lm_head = get("lm_head.weight", idx).to("cuda", torch.bfloat16)
    gamma = get("model.language_model.norm.weight", idx).to("cuda", torch.float32) + 1.0
    gate1 = torch.from_numpy(np.load(DATA / "fitlog/exam0_all/gate1_proj.npy")).to("cuda")
    x8 = np.load(DATA / "moe_as_ivf/layers/layer_39.npy", mmap_mode="r")
    xex = np.load(DATA / "fitlog/exam0/x_layer39_extra.npy", mmap_mode="r")
    h32 = np.load(DATA / "fitlog/exam2/h39_mid32.npy", mmap_mode="r")
    tokens32 = np.load(DATA / "text/tokens.npy")

    samples = []
    if args.sample7:
        samples.append((torch.from_numpy(np.array(x8[7])[:N_POS]).cuda().float(),
                        torch.from_numpy(np.array(h32[7])[:N_POS]).cuda().float(),
                        torch.from_numpy(tokens32[7, 1:N_POS + 1].astype(np.int64)).cuda()))
    if args.val8:
        xv = np.load(DATA / "fitlog/exam0/x_layer39_val8.npy", mmap_mode="r")
        hv = np.load(DATA / "fitlog/exam2/h39_mid_val8.npy", mmap_mode="r")
        tv = np.load(DATA / "text/tokens_val8.npy")
        for s in range(len(xv)):
            samples.append((torch.from_numpy(np.array(xv[s])[:N_POS]).cuda().float(),
                            torch.from_numpy(np.array(hv[s])[:N_POS]).cuda().float(),
                            torch.from_numpy(tv[s, 1:N_POS + 1].astype(np.int64)).cuda()))

    @torch.no_grad()
    def eval_one(x, h, tgt, mode, ckpt=None, chunk=256):
        if mode == "sparse":
            sg = torch.from_numpy(np.load(ckpt / "s_gate.npy")).to("cuda")
            sr = torch.from_numpy(np.load(ckpt / "s_router.npy")).to("cuda")
            bb = torch.from_numpy(np.load(ckpt / "bias.npy")).to("cuda")
            sc = float(np.load(ckpt / "scale.npy")[0])
            SR = sr.view(NE, INTER)
            corr_mode = (ckpt / "up_c.npy").exists()
            if corr_mode:
                up_c = torch.from_numpy(np.load(ckpt / "up_c.npy")).to("cuda")
                down_c = torch.from_numpy(np.load(ckpt / "down_c.npy")).to("cuda")
        ranks, soft = [], []
        for st in range(0, N_POS, chunk):
            en = min(st + chunk, N_POS)
            xb_f = x[st:en]
            xb_bf = xb_f.to(torch.bfloat16)
            sh = (F.linear(F.silu(F.linear(xb_bf, shg)) * F.linear(xb_bf, shu), shd)
                  * torch.sigmoid(F.linear(xb_bf, shg2))).float()
            if mode == "normal":
                gx = F.silu(F.linear(xb_bf, G)) * F.linear(xb_bf, U)
                probs = torch.softmax(F.linear(xb_bf, Wr_bf).float(), dim=-1)
                tw, ti = torch.topk(probs, TOPK, dim=-1)
                tw = tw / tw.sum(-1, keepdim=True)
                wn = torch.zeros(en - st, NE, dtype=gx.dtype, device="cuda")
                wn.scatter_(1, ti, tw.to(gx.dtype))
                ffn = ((gx.view(-1, NE, INTER) * wn[:, :, None]).reshape(-1, NK) @ Db).float()
            else:
                gx = xb_f @ gate1.T
                r = xb_f @ Wr.T
                logits = sg.unsqueeze(0) * gx + (r.unsqueeze(2) * SR.unsqueeze(0)).reshape(-1, NK) + bb
                vals, top = torch.topk(logits, K, dim=-1, sorted=False)
                w = torch.exp(vals)
                up_x = F.linear(xb_bf, U).float()
                coef = torch.zeros_like(logits).scatter(1, top, w * up_x.gather(1, top))
                ffn = sc * (coef @ Df)
                if corr_mode:
                    probs_r = torch.softmax(F.linear(xb_bf, Wr_bf).float(), dim=-1)
                    tw_r, ti_r = torch.topk(probs_r, TOPK, dim=-1)
                    tw_r = tw_r / tw_r.sum(-1, keepdim=True)
                    u_sel = up_c[ti_r]
                    dot = (u_sel * xb_f.unsqueeze(1)).sum(-1)
                    d_sel = down_c[ti_r]
                    corr = ((tw_r * dot).unsqueeze(-1) * d_sel).sum(1)
                    ffn = ffn + corr
            hidden = h[st:en] + sh + ffn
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
        return float((rk < 1).mean()), float(rk.mean()), float(ss.mean())

    modes = []
    if args.normal:
        modes.append(("normal", None))
    for ck in args.ckpt:
        modes.append((f"sparse:{ck.name}", ck))
    for name, ck in modes:
        mode = "normal" if ck is None else "sparse"
        all_top, all_mean, all_soft = [], [], []
        for s_i, (x, h, tgt) in enumerate(samples):
            t1, mn, sf = eval_one(x, h, tgt, mode, ck)
            all_top.append(t1); all_mean.append(mn); all_soft.append(sf)
            print(f"{name:28s} sample[{s_i:2d}] top1={t1:.4f} mean={mn:6.2f} soft={sf:.4f}", flush=True)
        print(f"== {name:28s} AVG top1={np.mean(all_top):.4f} mean={np.mean(all_mean):.2f} "
              f"soft={np.mean(all_soft):.4f}", flush=True)


if __name__ == "__main__":
    main()
