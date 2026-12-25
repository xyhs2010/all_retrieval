"""exam10 layer39 logits: use exp(log_w + 2*router) as FFN weights with two normalizations."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
LAYERS = DATA / "moe_as_ivf/layers"
EX10 = DATA / "tune/exam10"
CACHE = ROOT / "exam/tune/cache_sample0_1024.npz"
RES = ROOT / "exam/tune/results/exam10_layer39_logits.json"

HIDDEN, INTER, NK = 2048, 512, 256 * 512
N_TOK = 1023
N_ALL = 32 * 4096


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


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

    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = "model.language_model.layers.39.mlp"
    gu = get_tensor(idx_w, f"{key}.experts.gate_up_proj").to("cuda", torch.float32)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu
    dw = get_tensor(idx_w, f"{key}.experts.down_proj").to("cuda", torch.float32)
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    del dw
    Wr = get_tensor(idx_w, f"{key}.gate.weight").to("cuda", torch.float32)
    sg = get_tensor(idx_w, f"{key}.shared_expert.gate_proj.weight").to("cuda", torch.float32)
    su = get_tensor(idx_w, f"{key}.shared_expert.up_proj.weight").to("cuda", torch.float32)
    sd = get_tensor(idx_w, f"{key}.shared_expert.down_proj.weight").to("cuda", torch.float32)
    sw = get_tensor(idx_w, f"{key}.shared_expert_gate.weight").to("cuda", torch.float32)
    a = torch.from_numpy(np.load(EX10 / "layer_39_a.npy")).to("cuda", torch.float32)
    b = torch.from_numpy(np.load(EX10 / "layer_39_b.npy")).to("cuda", torch.float32)
    e_of_k = torch.arange(NK, device="cuda") // INTER
    with torch.inference_mode():
        shared = torch.sigmoid(F.linear(x, sw)) * F.linear(
            F.silu(F.linear(x, sg)) * F.linear(x, su), sd)
        del sg, su, sd, sw
        torch.cuda.empty_cache()

    # calibration tokens (not sample0) for B scalar
    xf = np.load(LAYERS / "layer_39.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
    rng = np.random.default_rng(123)
    cal_tok = rng.permutation(N_ALL)[:256]
    Xcal = np.ascontiguousarray(xf[cal_tok])

    def compute_parts(xb, need_norm=False):
        y = F.linear(xb, G)
        r = F.linear(xb, Wr)
        r_exp = r[:, e_of_k]
        logw = a[None, :] * y + b[None, :] + 2.0 * r_exp
        expw = torch.exp(logw.clamp(max=50.0))
        upx = F.linear(xb, U)
        # A: divide by sum exp(2r)
        Z2 = torch.exp(2.0 * r).sum(dim=1, keepdim=True)
        outA = ((expw / Z2) * upx) @ D
        # B: normalize over all neurons then scalar C later
        wB = expw / expw.sum(dim=1, keepdim=True)
        outB = (wB * upx) @ D
        if not need_norm:
            return outA, outB
        return outA, outB, y, r

    outA = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
    outB = torch.empty_like(outA)
    with torch.inference_mode():
        for st in range(0, N_TOK, 128):
            en = min(st + 128, N_TOK)
            oa, ob = compute_parts(x[st:en])
            outA[st:en] = oa
            outB[st:en] = ob
        # calibration C and normal target on cal tokens
        xc = torch.from_numpy(Xcal).to("cuda", torch.float32)
        oa_c, ob_c = compute_parts(xc)
        gate_x = F.linear(xc, G)
        up_x = F.linear(xc, U)
        act = F.silu(gate_x) * up_x
        probs = torch.softmax(F.linear(xc, Wr), dim=-1)
        tw, ti = torch.topk(probs, 8, dim=-1)
        tw = tw / tw.sum(-1, keepdim=True)
        wnorm = torch.zeros(xc.shape[0], 256, dtype=torch.float32, device="cuda")
        wnorm.scatter_(1, ti, tw)
        target = ((act.view(xc.shape[0], 256, INTER) * wnorm[:, :, None]).reshape(xc.shape[0], NK) @ D)
        C = float((ob_c * target).sum() / (ob_c * ob_c).sum().clamp_min(1e-12))
        mseA = float(((oa_c - target) ** 2).mean())
        mseB = float((((C * ob_c) - target) ** 2).mean())
        cosA = float(F.cosine_similarity(oa_c, target, dim=-1).mean())
        cosB = float(F.cosine_similarity(C * ob_c, target, dim=-1).mean())
    print(f"calibration C={C:.4g} ffn mse A/B={mseA:.4g}/{mseB:.4g} cos A/B={cosA:.4f}/{cosB:.4f}", flush=True)

    from transformers import Qwen3_5MoeForConditionalGeneration
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.eval()
    torch.inference_mode().__enter__()
    lm = model.model.language_model
    lm_head = model.lm_head
    lm.norm.to("cuda")
    lm_head.to("cuda")

    Wd = torch.from_numpy(np.load(DATA / "tune/exam1/weights/layer_39_all_W.npy").astype(np.float32)).to("cuda")
    bd = torch.from_numpy(np.load(DATA / "tune/exam1/weights/layer_39_all_b.npy").astype(np.float32)).to("cuda")
    with torch.inference_mode():
        diff_hat = x @ Wd + bd
    results = {}
    results["normal"] = eval_hidden(z, tokens, lm, lm_head)
    results["exam10_A"] = eval_hidden((h + shared + outA).to(torch.bfloat16), tokens, lm, lm_head)
    results["exam10_B_scaled"] = eval_hidden((h + shared + C * outB).to(torch.bfloat16), tokens, lm, lm_head)
    results["exam10_B_unscaled"] = eval_hidden((h + shared + outB).to(torch.bfloat16), tokens, lm, lm_head)
    results["exam10_A+exam1diff"] = eval_hidden((h + shared + outA + diff_hat).to(torch.bfloat16), tokens, lm, lm_head)
    results["exam10_B_scaled+exam1diff"] = eval_hidden((h + shared + C * outB + diff_hat).to(torch.bfloat16), tokens, lm, lm_head)
    for k, v in results.items():
        print(f"{k:20s}: top1={v['top1']:.4f} mean={v['mean']:8.1f} "
              f"top128={v['top128']:.4f} soft={v['soft']:.4f}", flush=True)
    RES.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
