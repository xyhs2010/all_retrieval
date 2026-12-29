"""log exam1: sparse FFN from exam0 gate1, top1% topk, eval sample0 logits + ridge diff."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
X8 = DATA / "moe_as_ivf/layers/layer_39.npy"
XEX = DATA / "log/exam0/x_layer39_extra.npy"
GATE1 = DATA / "log/exam0_all/gate1_proj.npy"
BIAS = DATA / "log/exam0_all/bias.npy"
OUT = DATA / "log/exam1"
RES = ROOT / "exam/fitlog/results_exam1.json"
CACHE = ROOT / "exam/tune/cache_sample0_1024.npz"
HIDDEN, INTER, N_EXPERTS, TOPK = 2048, 512, 256, 8
NK = N_EXPERTS * INTER
SPARSE_K = int(round(NK * 0.01))
VAL_S = 7
LAMBDA_REL = 0.3
CHUNK = 1024
N_TOK = 1023

sys.path.insert(0, str(ROOT / "exam/softmax"))
from exam0_eval import eval_hidden


def sparse_ffn(xb, U, Df, Wplus, bias):
    xf = xb.float()
    up_x = F.linear(xb, U).float()
    logits = F.linear(xf, Wplus) + bias
    vals, idx = torch.topk(logits, SPARSE_K, dim=-1, sorted=False)
    w = torch.exp(vals)
    coef = torch.zeros_like(logits)
    coef.scatter_(1, idx, w * up_x.gather(1, idx))
    return coef @ Df


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False,
    )
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    lm = model.model.language_model
    lm_head = model.lm_head
    lm.norm.to("cuda")
    lm_head.to("cuda")
    layer = lm.layers[-1]
    layer.to("cuda")
    mlp = layer.mlp
    gu = mlp.experts.gate_up_proj.detach()
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    D = mlp.experts.down_proj.detach().permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    Df = D.float()
    Wr = mlp.gate.weight.detach()
    print(f"model loaded/weights ready {time.time()-t0:.1f}s", flush=True)

    gate1 = torch.from_numpy(np.load(GATE1)).to("cuda", torch.float32)
    bias = torch.from_numpy(np.load(BIAS)).to("cuda", torch.float32)
    Wplus = gate1.add_(2.0 * Wr.float().repeat_interleave(INTER, dim=0))
    del gate1
    torch.cuda.empty_cache()

    # ridge diff fit on 31 training samples; fit scalar scale minimizing ||n - s*p||^2
    Sxx = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device="cuda")
    Sxn = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device="cuda")
    Sxp = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device="cuda")
    sx = torch.zeros(HIDDEN, dtype=torch.float32, device="cuda")
    sn = torch.zeros(HIDDEN, dtype=torch.float32, device="cuda")
    sp_ = torch.zeros(HIDDEN, dtype=torch.float32, device="cuda")
    s_num = torch.zeros((), dtype=torch.float64, device="cuda")
    s_den = torch.zeros((), dtype=torch.float64, device="cuda")
    n_tot = 0
    x8 = np.load(X8, mmap_mode="r")
    xex = np.load(XEX, mmap_mode="r")
    samples = [np.array(x8[s]) for s in range(len(x8)) if s != VAL_S]
    samples += [np.array(xex[s]) for s in range(len(xex))]
    with torch.no_grad():
        for si, arr in enumerate(samples):
            for st in range(0, len(arr), CHUNK):
                xb_f = torch.from_numpy(arr[st:st + CHUNK]).to("cuda", torch.float32)
                xb = xb_f.to(torch.bfloat16)
                n = xb.shape[0]
                gx = F.linear(xb, G)
                ux = F.linear(xb, U)
                act = F.silu(gx) * ux
                probs = torch.softmax(F.linear(xb, Wr).float(), dim=-1)
                tw, ti = torch.topk(probs, TOPK, dim=-1)
                tw = tw / tw.sum(-1, keepdim=True)
                wn = torch.zeros(n, N_EXPERTS, dtype=act.dtype, device="cuda")
                wn.scatter_(1, ti, tw.to(act.dtype))
                normal = ((act.view(n, N_EXPERTS, INTER) * wn[:, :, None]).reshape(n, NK) @ D).float()
                del gx, act, probs, tw, ti, wn
                sparse = sparse_ffn(xb, U, Df, Wplus, bias)
                s_num += (normal.double() * sparse.double()).sum()
                s_den += sparse.double().pow(2).sum()
                Sxx += xb_f.T @ xb_f
                Sxn += xb_f.T @ normal
                Sxp += xb_f.T @ sparse
                sx += xb_f.sum(0)
                sn += normal.sum(0)
                sp_ += sparse.sum(0)
                n_tot += n
            if si % 5 == 0 or si == len(samples) - 1:
                print(f"diff fit sample {si+1}/{len(samples)} elapsed={time.time()-t0:.1f}s",
                      flush=True)
    scale = float(s_num / s_den)
    print(f"fitted sparse scale = {scale:.6g}", flush=True)
    xbar = sx.double().cpu() / n_tot
    dbar = (sn.double().cpu() - scale * sp_.double().cpu()) / n_tot
    Cxx = Sxx.double().cpu() - n_tot * torch.outer(xbar, xbar)
    Sxd = (Sxn - scale * Sxp).double().cpu()
    Cxy = Sxd - n_tot * torch.outer(xbar, dbar)
    lam = LAMBDA_REL * float(Cxx.trace() / HIDDEN)
    Wdiff = torch.linalg.solve(Cxx + lam * torch.eye(HIDDEN, dtype=torch.float64), Cxy)
    bdiff = dbar - xbar @ Wdiff
    Wf, bf = Wdiff.float().to("cuda"), bdiff.float().to("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "diff_W.npy", Wdiff.float().numpy())
    np.save(OUT / "diff_b.npy", bdiff.float().numpy())
    print(f"diff fit done {time.time()-t0:.1f}s (n={n_tot})", flush=True)

    # eval on sample0 1023 tokens
    d = np.load(CACHE)
    tokens = d["tokens"]
    h = torch.from_numpy(d["h"][:N_TOK]).to("cuda", torch.bfloat16)
    x = torch.from_numpy(d["x"][:N_TOK]).to("cuda", torch.bfloat16)
    z = torch.from_numpy(d["z"][:N_TOK]).to("cuda", torch.bfloat16)
    with torch.no_grad():
        shared = torch.sigmoid(mlp.shared_expert_gate(x)) * mlp.shared_expert(x)
        sparse = scale * sparse_ffn(x, U, Df, Wplus, bias)
        diff_hat = x.float() @ Wf + bf
    variants = {
        "normal_z": z,
        "shared_only": h + shared,
        "sparse": h + shared + sparse.to(torch.bfloat16),
        "combine": h + shared + (sparse + diff_hat).to(torch.bfloat16),
    }
    results = {}
    for name, hidden in variants.items():
        m = eval_hidden(hidden, tokens, lm, lm_head)
        results[name] = m
        print(f"{name:12s}: top1={m['top1']:.4f} top10={m['top10']:.4f} "
              f"mean={m['mean']:8.1f} soft={m['soft_mean']:.4f}", flush=True)
    RES.write_text(json.dumps({"scale": scale, "metrics": results}, indent=2))


if __name__ == "__main__":
    main()
