"""exam8: statistics of silu(gate_proj x) for normal-selected router experts."""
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
HIDDEN, INTER, NK = 2048, 512, 256 * 512
TOP8 = 8
T, NS = 4096, 8
THRESH = [0.0, 0.5, 0.8]


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def dist_stats(a):
    a = np.asarray(a, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std()),
            "min": float(a.min()), "p25": float(np.percentile(a, 25)),
            "median": float(np.median(a)), "p75": float(np.percentile(a, 75)),
            "max": float(a.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=39)
    ap.add_argument("--samples", type=int, default=NS)
    ap.add_argument("--chunk", type=int, default=256)
    args = ap.parse_args()
    l = args.layer
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = f"model.language_model.layers.{l}.mlp"
    gu = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    del gu
    Wr = get_tensor(idx, f"{key}.gate.weight").to("cuda", torch.bfloat16)
    X = np.load(DATA / f"moe_as_ivf/layers/layer_{l:02d}.npy", mmap_mode="r")
    n_tok = args.samples * T

    expert_sel = torch.zeros(256, dtype=torch.float64, device="cuda")
    gt_cnt = [torch.zeros(256, dtype=torch.float64, device="cuda") for _ in THRESH]
    cond_sum = [torch.zeros(256, dtype=torch.float64, device="cuda") for _ in THRESH]
    cond_cnt = [torch.zeros(256, dtype=torch.float64, device="cuda") for _ in THRESH]
    pair_e = []
    pair_frac = [[] for _ in THRESH]
    pair_mc = [[] for _ in THRESH]

    with torch.inference_mode():
        for st in range(0, n_tok, args.chunk):
            en = min(st + args.chunk, n_tok)
            flat = X.reshape(n_tok, HIDDEN)
            xb = torch.from_numpy(np.array(flat[st:en])).to("cuda", torch.bfloat16)
            B = xb.shape[0]
            gate_x = F.linear(xb, G).float().view(B, 256, INTER)
            rlog = F.linear(xb, Wr).float()
            e = torch.topk(rlog, TOP8, dim=-1).indices  # (B,8)
            idx_exp = e[:, :, None].expand(B, TOP8, INTER)
            sel = gate_x.gather(1, idx_exp)  # (B,8,512)
            y = F.silu(sel)
            ef = e.reshape(-1)
            yf = y.reshape(-1, INTER)
            expert_sel.scatter_add_(0, ef, torch.full_like(ef, INTER, dtype=torch.float64))
            pair_e.append(ef.cpu().numpy())
            for ti, th in enumerate(THRESH):
                mask_gt = (yf > th)
                gt_pair = mask_gt.sum(-1, dtype=torch.float64)
                gt_cnt[ti].scatter_add_(0, ef, (yf > th).sum(-1).reshape(-1).double())
                # scatter counts per pair
                # recompute per-pair counts from yf
                mask = (yf < th)
                csum = (yf * mask).sum(-1, dtype=torch.float64)
                ccnt = mask.sum(-1, dtype=torch.float64)
                # scatter_add by ef for pair metrics
                u_ef = ef.long()
                # accumulate using scatter_add on pair-level tensors
                # need temp zeros 256; scatter_add supports dim0
                tmp = torch.zeros(256, dtype=torch.float64, device="cuda")
                tmp.scatter_add_(0, u_ef, csum)
                cond_sum[ti] += tmp
                tmp2 = torch.zeros(256, dtype=torch.float64, device="cuda")
                tmp2.scatter_add_(0, u_ef, ccnt)
                cond_cnt[ti] += tmp2
                pair_frac[ti].append((gt_pair / INTER).cpu().numpy())
                mc = torch.where(ccnt > 0, csum / ccnt.clamp_min(1e-30), torch.zeros_like(csum))
                pair_mc[ti].append(mc.cpu().numpy())
    pair_e = np.concatenate(pair_e)
    res = {"layer": l, "samples": args.samples, "n_tokens": n_tok, "thresholds": THRESH}
    overall = {}
    for ti, th in enumerate(THRESH):
        overall[str(th)] = {
            "frac_gt": float((gt_cnt[ti].sum() / expert_sel.sum()).item()),
            "mean_y_lt": float((cond_sum[ti].sum() / cond_cnt[ti].clamp_min(1).sum()).item()),
            "cnt_lt_frac": float((cond_cnt[ti].sum() / expert_sel.sum()).item()),
        }
    res["overall"] = overall
    # per router
    per_router = {}
    for ti, th in enumerate(THRESH):
        valid = expert_sel.cpu().numpy() > 0
        frac_e = (gt_cnt[ti].cpu().numpy() / np.maximum(expert_sel.cpu().numpy(), 1))
        m_e = cond_sum[ti].cpu().numpy() / np.maximum(cond_cnt[ti].cpu().numpy(), 1)
        per_router[str(th)] = {
            "frac_gt_across_routers": dist_stats(frac_e[valid]),
            "mean_y_lt_across_routers": dist_stats(m_e[valid]),
        }
        # same router across x (pair-level)
        pf = np.concatenate(pair_frac[ti])
        pm = np.concatenate(pair_mc[ti])
        # per-router std across tokens
        stds_f, stds_m, means_f = [], [], []
        for ei in range(256):
            v = pf[pair_e == ei]
            w = pm[pair_e == ei]
            if len(v) > 1:
                stds_f.append(float(v.std()))
                stds_m.append(float(w.std()))
                means_f.append(float(v.mean()))
        per_router[str(th)]["pair_frac_dist"] = dist_stats(pf)
        per_router[str(th)]["pair_mean_y_lt_dist"] = dist_stats(pm)
        per_router[str(th)]["within_router_token_std_frac_gt"] = dist_stats(stds_f)
        per_router[str(th)]["within_router_token_std_mean_y_lt"] = dist_stats(stds_m)
    res["per_router"] = per_router
    out = ROOT / f"exam/softmax/results/exam8_layer{l:02d}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
