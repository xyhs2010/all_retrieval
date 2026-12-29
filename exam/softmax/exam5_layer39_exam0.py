"""exam5 layer39: dense softmax over all gate1_proj (no topk), with/without diff, FFN fit + sample0 logits."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
sys.path.insert(0, str(ROOT / "exam/ivf_inference"))
sys.path.insert(0, str(ROOT / "exam/softmax"))
import run as R
from exam4_8x_sweep import eval_hidden_split, FixedKV, HIDDEN, INTER, NK, T

LAYERS = DATA / "moe_as_ivf/layers"
W4 = DATA / "softmax/exam0_8x/layer_39"
L = 39
N_TR_S, TOK_S, N_S = 3584, 4096, 8
LAMBDA_REL = 0.3


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def out_metrics(pred, target):
    return {"rel_norm": (pred - target).pow(2).sum().item() / target.pow(2).sum().item(),
            "norm_ratio": (pred.pow(2).sum().item() / target.pow(2).sum().item()) ** 0.5,
            "cos": F.cosine_similarity(pred, target, dim=-1).mean().item()}


def fit_ridge(x, y, lam_rel):
    if not torch.is_tensor(x):
        x = torch.from_numpy(x).to("cuda", torch.float32)
    if not torch.is_tensor(y):
        y = torch.from_numpy(y).to("cuda", torch.float32)
    mx, my = x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    Cxx = (xc.T @ xc).double().cpu()
    Cxy = (xc.T @ yc).double().cpu()
    lam = lam_rel * float(torch.trace(Cxx) / Cxx.shape[0])
    W = torch.linalg.solve(Cxx + lam * torch.eye(Cxx.shape[0], dtype=torch.float64), Cxy)
    b = my.double().cpu() - mx.double().cpu() @ W
    return W.float(), b.float()


@torch.no_grad()
def dense_pred(X, U, D, gate1, scale, scale1, chunk=128):
    out = torch.empty(len(X), HIDDEN, dtype=torch.float32, device="cuda")
    for st in range(0, len(X), chunk):
        en = min(st + chunk, len(X))
        xb = X[st:en]
        up_x = F.linear(xb.to(torch.bfloat16), U).float()
        logits = F.linear(xb, gate1) * scale
        w = torch.softmax(logits, dim=-1)
        out[st:en] = (w * scale1 * up_x) @ D
    return out


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    mm = np.load(LAYERS / f"layer_{L:02d}.npy", mmap_mode="r")
    X_tr_np = np.stack([mm[s, :N_TR_S] for s in range(N_S)]).reshape(-1, HIDDEN).astype(np.float32)
    X_va_np = np.stack([mm[s, N_TR_S:TOK_S] for s in range(N_S)]).reshape(-1, HIDDEN).astype(np.float32)
    X_all = torch.from_numpy(np.concatenate([X_tr_np, X_va_np])).to("cuda", torch.float32)
    n_tr = len(X_tr_np)
    del X_tr_np, X_va_np
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = f"model.language_model.layers.{L}.mlp"
    gu = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu
    dw = get_tensor(idx, f"{key}.experts.down_proj").to("cuda", torch.bfloat16)
    D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    del dw
    Wr = get_tensor(idx, f"{key}.gate.weight").to("cuda", torch.bfloat16)
    target = torch.empty(len(X_all), HIDDEN, dtype=torch.float32, device="cuda")
    for st in range(0, len(X_all), 256):
        en = min(st + 256, len(X_all))
        xb = X_all[st:en].to(torch.bfloat16)
        n = en - st
        gx = F.linear(xb, G)
        ux = F.linear(xb, U)
        act = F.silu(gx) * ux
        probs = torch.softmax(F.linear(xb, Wr).float(), dim=-1)
        tw, ti = torch.topk(probs, 8, dim=-1)
        tw = tw / tw.sum(-1, keepdim=True)
        wn = torch.zeros(n, 256, dtype=act.dtype, device="cuda")
        wn.scatter_(1, ti, tw.to(act.dtype))
        target[st:en] = ((act.view(n, 256, INTER) * wn[:, :, None]).reshape(n, NK) @ D).float()
    del Wr, G
    D = D.float()
    Gf = None
    gu = get_tensor(idx, f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    Gf = gu[:, :INTER].reshape(NK, HIDDEN).contiguous().float()
    del gu
    X_tr, X_va = X_all[:n_tr], X_all[n_tr:]
    T_tr, T_va = target[:n_tr], target[n_tr:]
    gate1 = torch.from_numpy(np.load(W4 / "gate1_proj.npy")).to("cuda")
    if gate1.dtype == torch.float16:
        gate1 = gate1.float()
    meta = json.loads((W4 / "meta.json").read_text())
    scale, scale1 = float(meta["scale"]), float(meta["scale1"])
    sp_tr = dense_pred(X_tr, U, D, gate1, scale, scale1)
    sp_va = dense_pred(X_va, U, D, gate1, scale, scale1)
    W, b = fit_ridge(X_tr, (T_tr - sp_tr).cpu().numpy(), LAMBDA_REL)
    Wg, bg = W.to("cuda"), b.to("cuda")
    comb_tr = sp_tr + X_tr @ Wg + bg
    comb_va = sp_va + X_va @ Wg + bg
    res = {"scale1": scale1,
           "dense_no_diff": {"train": out_metrics(sp_tr, T_tr), "val": out_metrics(sp_va, T_va)},
           "dense_plus_diff": {"train": out_metrics(comb_tr, T_tr), "val": out_metrics(comb_va, T_va)}}
    print("layer39 FFN dense: no_diff val", res["dense_no_diff"]["val"],
          "plus_diff val", res["dense_plus_diff"]["val"], flush=True)

    # logits eval on sample0 4096 train/val (single layer replacement)
    d = np.load(DATA / "softmax/exam4/normal4096.npz")
    tokens = d["tokens"]
    layer_inputs = torch.from_numpy(d["layer_inputs"]).to(torch.bfloat16)
    kv = {l: (torch.from_numpy(d[f"k{l}"]).to(torch.bfloat16).to("cuda:0"),
              torch.from_numpy(d[f"v{l}"]).to(torch.bfloat16).to("cuda:0"))
          for l in range(40) if f"k{l}" in d.files}
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    lm = model.model.language_model
    lm_head = model.lm_head
    lm.norm.to("cuda:0"); lm_head.to("cuda:0")
    layer = lm.layers[L]
    layer.to("cuda:0")
    dummy = torch.zeros(1, T, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
    full_pos = torch.arange(T, device="cuda:0").view(1, 1, -1).expand(4, 1, -1)
    text_pos = full_pos[0]
    pe = tuple(t.to("cuda:0") for t in lm.rotary_emb(dummy, full_pos[1:]))
    mask_kwargs = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
                   "cache": None, "position_ids": text_pos}
    m_full = create_causal_mask(**mask_kwargs)
    if m_full is not None:
        m_full = m_full.to("cuda:0")
    hs = layer_inputs[L].unsqueeze(0).to("cuda:0")
    xin = layer.input_layernorm(hs)
    a_out, _ = layer.self_attn(hidden_states=xin, position_embeddings=pe, attention_mask=m_full,
                               position_ids=text_pos, cache=FixedKV(*kv[L]))
    hs = hs + a_out
    residual = hs
    x2 = layer.post_attention_layernorm(hs)
    x2d = x2.reshape(-1, HIDDEN)
    shared = (torch.sigmoid(layer.mlp.shared_expert_gate(x2d)) * layer.mlp.shared_expert(x2d)).float()
    out = torch.empty(T, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
    out_diff = torch.empty(T, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
    for st in range(0, T, 256):
        en = min(st + 256, T)
        xb = x2d[st:en].float()
        up_x = F.linear(xb.to(torch.bfloat16), U).float()
        logits = F.linear(xb, gate1) * scale
        w = torch.softmax(logits, dim=-1)
        pred = (w * scale1 * up_x) @ D
        out[st:en] = (shared[st:en] + pred.to(torch.bfloat16))
        out_diff[st:en] = (shared[st:en] + (pred + xb @ Wg + bg).to(torch.bfloat16))
    for name, ffn_out in (("dense_no_diff", out), ("dense_plus_diff", out_diff)):
        hidden = residual + ffn_out.reshape(hs.shape)
        m = eval_hidden_split(hidden[0], tokens, lm, lm_head)
        res[name + "_logits"] = m
        print(name, "logits train:", m["train"], "val:", m["val"], flush=True)
    (ROOT / "exam/softmax/results/exam5_layer39_exam0.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
