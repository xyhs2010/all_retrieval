"""grad exam0: gt-logit gradient wrt layer39 FFN output, dot with normalized down_proj vectors."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
OUT = ROOT / "exam/grad/results_exam0.json"
HIDDEN, INTER, NK = 2048, 512, 256 * 512
TOPK_EXPERT = 8
K1PCT = int(round(NK * 0.01))
N_SAMPLES, T = 8, 4096
N_POS = T - 1


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def dist_stats(a):
    a = np.asarray(a, dtype=np.float64)
    return {"mean": float(a.mean()), "std": float(a.std()), "min": float(a.min()),
            "p1": float(np.percentile(a, 1)), "p25": float(np.percentile(a, 25)),
            "median": float(np.median(a)), "p75": float(np.percentile(a, 75)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    dw = get_tensor(idx, f"{key}.experts.down_proj").to("cuda", torch.bfloat16)
    down = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous().float()
    del dw
    down_norm = down / down.norm(dim=1, keepdim=True).clamp_min(1e-12)
    Wr = get_tensor(idx, f"{key}.gate.weight").to("cuda", torch.bfloat16)
    lm_head = get_tensor(idx, "lm_head.weight").to("cuda", torch.float32)
    gamma = get_tensor(idx, "model.language_model.norm.weight").to("cuda", torch.float32) + 1.0

    X = np.load(DATA / "moe_as_ivf/layers/layer_39.npy", mmap_mode="r")
    Z = np.load(DATA / "softmax/exam7/normal_z8.npy", mmap_mode="r")
    tokens = np.load(DATA / "text/tokens.npy")[:N_SAMPLES, :T]

    scores_sample = []
    per_tok_in = []
    total_in = 0
    total_in_neg = 0
    total_cnt = 0
    score_means_in = []
    score_means_in_neg = []
    score_means_out = []
    chunk = 64
    for s in range(N_SAMPLES):
        for st in range(0, N_POS, chunk):
            en = min(st + chunk, N_POS)
            B = en - st
            z = torch.from_numpy(np.array(Z[s, st:en])).to("cuda", torch.float32)
            xb = torch.from_numpy(np.array(X[s, st:en])).to("cuda", torch.bfloat16)
            tgt = torch.from_numpy(tokens[s, st + 1:en + 1].astype(np.int64)).to("cuda")
            zf = z
            inv_rms = torch.rsqrt(zf.pow(2).mean(-1, keepdim=True) + 1e-6)
            xhat = zf * inv_rms
            y = (xhat * gamma).to(torch.bfloat16).float()
            logits = y @ lm_head.T
            probs = torch.softmax(logits, dim=-1)
            g_logits = probs.clone()
            g_logits[torch.arange(B, device="cuda"), tgt] -= 1.0
            g_y = g_logits @ lm_head
            g_xhat = g_y * gamma
            g_z = inv_rms * (g_xhat - xhat * (g_xhat * xhat).mean(-1, keepdim=True))
            scores = g_z @ down_norm.T  # (B, NK)
            scores_sample.append(scores.flatten()[::2048].cpu().numpy())
            # top1% neurons and expert selection
            rlog = F.linear(xb, Wr).float()
            sel_experts = torch.topk(rlog, TOPK_EXPERT, dim=-1).indices  # (B,8)
            vals, top_idx = torch.topk(scores, K1PCT, dim=-1)
            exp_id = top_idx // INTER  # (B,K)
            in_sel = (exp_id.unsqueeze(-1) == sel_experts.unsqueeze(1)).any(-1)
            per_tok_in.append(in_sel.float().mean(1).cpu().numpy())
            total_in += int(in_sel.sum().item())
            total_cnt += B * K1PCT
            score_means_in.append(float(vals.mean().item()))
            neg_vals, neg_idx = torch.topk(-scores, K1PCT, dim=-1)
            exp_id_n = neg_idx // INTER
            in_sel_n = (exp_id_n.unsqueeze(-1) == sel_experts.unsqueeze(1)).any(-1)
            total_in_neg += int(in_sel_n.sum().item())
            score_means_in_neg.append(float((-neg_vals).mean().item()))
            mask_in = (scores.view(B, 256, INTER)
                       .gather(1, sel_experts.unsqueeze(-1).expand(B, TOPK_EXPERT, INTER))
                       .reshape(B, -1))
            score_means_out.append(float(mask_in.mean().item()))
    scores_s = np.concatenate(scores_sample)
    per_tok = np.concatenate(per_tok_in)
    res = {
        "layer": 39, "samples": N_SAMPLES, "tokens": N_SAMPLES * N_POS,
        "k1pct": K1PCT,
        "score_dist_sampled": dist_stats(scores_s),
        "top1pct_in_selected_experts_total_frac": total_in / total_cnt,
        "top1pct_not_in_selected_experts_total_frac": 1.0 - total_in / total_cnt,
        "top1pct_in_selected_experts_per_token": dist_stats(per_tok),
        "baseline_expert_coverage": TOPK_EXPERT / 256,
        "top1pct_score_mean": float(np.mean(score_means_in)),
        "top1pct_neg_grad_in_selected_experts_total_frac": total_in_neg / total_cnt,
        "top1pct_neg_grad_not_in_selected_experts_total_frac": 1.0 - total_in_neg / total_cnt,
        "top1pct_neg_grad_mean_score": float(np.mean(score_means_in_neg)),
        "selected_experts_score_mean": float(np.mean(score_means_out)),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
