"""Evaluate exam6 gate1_w variants on sample0 last-layer logits."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/root/all_retrieval")
sys.path.insert(0, str(ROOT / "exam/ivf_inference"))
import run as R

HIDDEN, INTER, NK = 2048, 512, 256 * 512
SPARSE_K = int(round(NK * 0.01))
N_TOK = 1023
EXAM6 = ROOT / "data/tune/exam6"
EXAM1 = ROOT / "data/tune/exam1/weights"
CACHE = ROOT / "exam/tune/cache_sample0_1024.npz"


def eval_hidden(h, tokens, lm, lm_head):
    with torch.inference_mode():
        hn = lm.norm(h.to("cuda").to(torch.bfloat16))
        ranks = np.empty(N_TOK, dtype=np.int32)
        soft = np.empty(N_TOK, dtype=np.float32)
        for st in range(0, N_TOK, 128):
            en = min(st + 128, N_TOK)
            logits = lm_head(hn[st:en]).float()
            tgt = torch.from_numpy(tokens[st + 1:en + 1]).to("cuda").long()
            tl = logits.gather(1, tgt[:, None])
            ranks[st:en] = (logits > tl).sum(1).cpu().numpy()
            soft[st:en] = (tl.squeeze(1) - torch.logsumexp(logits, dim=-1)).cpu().numpy()
    return {"top1": float((ranks < 1).mean()), "mean": float(ranks.mean()),
            "median": float(np.median(ranks)), "top128": float((ranks < 128).mean()),
            "soft": float(soft.mean())}


def main():
    d = np.load(CACHE)
    tokens = d["tokens"]
    h = torch.from_numpy(d["h"][:N_TOK]).to("cuda", torch.float32)
    x = torch.from_numpy(d["x"][:N_TOK]).to("cuda", torch.float32)
    z = torch.from_numpy(d["z"][:N_TOK]).to("cuda", torch.bfloat16)

    from transformers import Qwen3_5MoeForConditionalGeneration
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(R.MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    torch.inference_mode().__enter__()
    lm = model.model.language_model
    lm_head = model.lm_head
    lm.norm.to("cuda")
    lm_head.to("cuda")
    layer = lm.layers[39]
    layer.to("cuda")
    mlp = layer.mlp
    with torch.inference_mode():
        shared = (torch.sigmoid(mlp.shared_expert_gate(x.to(torch.bfloat16)))
                  * mlp.shared_expert(x.to(torch.bfloat16))).float()
    gu = mlp.experts.gate_up_proj.detach()
    U = gu[:, INTER:].reshape(NK, HIDDEN).to(torch.float32).contiguous()
    del gu
    dw = mlp.experts.down_proj.detach()
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).to(torch.float32).contiguous()
    del dw
    layer.mlp.experts = None
    torch.cuda.empty_cache()

    def dist_ffn(W):
        W = torch.from_numpy(np.load(W).astype(np.float32)).to("cuda")
        out = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
        for st in range(0, N_TOK, 128):
            en = min(st + 128, N_TOK)
            xb = x[st:en]
            t = F.linear(xb, W)
            vals, sel = torch.topk(t, SPARSE_K, dim=1, largest=True, sorted=False)
            u = F.linear(xb, U)
            coeff = torch.zeros_like(t).scatter_(1, sel, vals * u.gather(1, sel))
            out[st:en] = coeff @ D
        del W
        torch.cuda.empty_cache()
        return out

    def fullsoft_ffn(Wpath, bpath, apath):
        Wf = torch.from_numpy(np.load(Wpath).astype(np.float32)).to("cuda")
        beta = float(np.load(bpath))
        alpha = float(np.load(apath))
        out = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
        for st in range(0, N_TOK, 128):
            en = min(st + 128, N_TOK)
            xb = x[st:en]
            t = F.linear(xb, Wf)
            w = F.softmax(t * beta, dim=1) * alpha
            u = F.linear(xb, U)
            out[st:en] = (w * u) @ D
        return out, beta, alpha

    base = h + shared
    Wd = torch.from_numpy(np.load(EXAM1 / "layer_39_all_W.npy").astype(np.float32)).to("cuda")
    bd = torch.from_numpy(np.load(EXAM1 / "layer_39_all_b.npy").astype(np.float32)).to("cuda")
    diff_hat = x @ Wd + bd
    results = {}
    results["normal"] = eval_hidden(z, tokens, lm, lm_head)
    p_fs = EXAM6 / "layer_39_normal_fullsoft_W.npy"
    if p_fs.exists():
        f_fs, b_fs, a_fs = fullsoft_ffn(p_fs, EXAM6 / "layer_39_normal_fullsoft_beta.npy",
                                        EXAM6 / "layer_39_normal_fullsoft_alpha.npy")
        print(f"fullsoft beta={b_fs:.4g} alpha={a_fs:.4g}", flush=True)
        results["gate1_fullsoft"] = eval_hidden((base + f_fs).to(torch.bfloat16), tokens, lm, lm_head)
        results["gate1_fullsoft+exam1diff"] = eval_hidden(
            (base + f_fs + diff_hat).to(torch.bfloat16), tokens, lm, lm_head)
    f_norm = dist_ffn(EXAM6 / "layer_39_W.npy")
    results["gate1_normal_nodiff"] = eval_hidden((base + f_norm).to(torch.bfloat16), tokens, lm, lm_head)
    f_sparse = dist_ffn(EXAM6 / "layer_39_sparse_W.npy")
    results["gate1_sparse_nodiff"] = eval_hidden((base + f_sparse).to(torch.bfloat16), tokens, lm, lm_head)

    results["gate1_sparse+exam1diff"] = eval_hidden((base + f_sparse + diff_hat).to(torch.bfloat16), tokens, lm, lm_head)
    results["gate1_normal+exam1diff"] = eval_hidden((base + f_norm + diff_hat).to(torch.bfloat16), tokens, lm, lm_head)
    p_pure = EXAM6 / "layer_39_normal_pure_W.npy"
    if p_pure.exists():
        f_pure = dist_ffn(p_pure)
        results["gate1_normal_pure"] = eval_hidden((base + f_pure).to(torch.bfloat16), tokens, lm, lm_head)
        results["gate1_normal_pure+exam1diff"] = eval_hidden(
            (base + f_pure + diff_hat).to(torch.bfloat16), tokens, lm, lm_head)
    p_joint = EXAM6 / "layer_39_normal_joint_diff_pure_W.npy"
    if p_joint.exists():
        f_joint = dist_ffn(p_joint)
        wd2 = torch.from_numpy(np.load(EXAM6 / "layer_39_normal_joint_diff_pure_Wdiff.npy").astype(np.float32)).to("cuda")
        bd2 = torch.from_numpy(np.load(EXAM6 / "layer_39_normal_joint_diff_pure_bdiff.npy").astype(np.float32)).to("cuda")
        results["gate1_jointdiff_pure"] = eval_hidden(
            (base + f_joint + x @ wd2 + bd2).to(torch.bfloat16), tokens, lm, lm_head)
    p_nmd = EXAM6 / "layer_39_normal_minus_diff_W.npy"
    if p_nmd.exists():
        f_nmd = dist_ffn(p_nmd)
        results["gate1_nmd+exam1diff"] = eval_hidden((base + f_nmd + diff_hat).to(torch.bfloat16), tokens, lm, lm_head)
        results["gate1_nmd_nodiff"] = eval_hidden((base + f_nmd).to(torch.bfloat16), tokens, lm, lm_head)
    for k, v in results.items():
        print(f"{k:26s}: top1={v['top1']:.4f} mean={v['mean']:8.1f} "
              f"top128={v['top128']:.4f} soft={v['soft']:.4f}", flush=True)
    (ROOT / "exam/tune/results/exam6_layer39_logits.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
