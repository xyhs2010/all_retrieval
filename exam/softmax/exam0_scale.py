"""exam0 (softmax): sweep scale with gate1=gate_proj fixed, no training."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
LAYERS = DATA / "moe_as_ivf/layers"
MODEL = DATA / "model/Qwen3.5-35B-A3B"

N_EXPERTS, INTER, HIDDEN, TOPK = 256, 512, 2048, 8
NK = N_EXPERTS * INTER
LAYER = 39
SCALES = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0, 5.0]
N_TOK = 4096
N_VAL = 512


def load_layer_weights(l):
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    key = f"model.language_model.layers.{l}.mlp"

    def get(name):
        with safe_open(str(MODEL / idx[name]), framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    gu = get(f"{key}.experts.gate_up_proj").to("cuda", torch.bfloat16)
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    del gu
    D = get(f"{key}.experts.down_proj").to("cuda", torch.bfloat16).permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    Wr = get(f"{key}.gate.weight").to("cuda", torch.bfloat16)
    return G, U, D, Wr


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    X = np.load(LAYERS / f"layer_{LAYER:02d}.npy")[0].astype(np.float32)  # sample0, 4096 tokens
    assert len(X) == N_TOK
    G, U, D, Wr = load_layer_weights(LAYER)
    x_all = torch.from_numpy(X).to("cuda", torch.bfloat16)
    CH = 256

    target = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
    gate_x = torch.empty(N_TOK, NK, dtype=torch.float32, device="cuda")
    up_x = torch.empty(N_TOK, NK, dtype=torch.bfloat16, device="cuda")
    with torch.inference_mode():
        for st in range(0, N_TOK, CH):
            en = min(st + CH, N_TOK)
            x = x_all[st:en]
            n = x.shape[0]
            gx = F.linear(x, G)
            ux = F.linear(x, U)
            gate_x[st:en] = gx.float()
            up_x[st:en] = ux
            act = F.silu(gx) * ux
            probs = torch.softmax(F.linear(x, Wr).float(), dim=-1)
            tw, ti = torch.topk(probs, TOPK, dim=-1)
            tw = tw / tw.sum(-1, keepdim=True)
            wn = torch.zeros(n, N_EXPERTS, dtype=act.dtype, device="cuda")
            wn.scatter_(1, ti, tw.to(act.dtype))
            target[st:en] = ((act.view(n, N_EXPERTS, INTER) * wn[:, :, None]).reshape(n, NK) @ D).float()
    tr, va = slice(0, N_TOK - N_VAL), slice(N_TOK - N_VAL, N_TOK)

    results = {}
    with torch.inference_mode():
        for s in SCALES:
            pred = torch.empty(N_TOK, HIDDEN, dtype=torch.float32, device="cuda")
            eff, r_med, r_1311 = [], [], []
            for st in range(0, N_TOK, CH):
                en = min(st + CH, N_TOK)
                n = en - st
                w = torch.softmax(gate_x[st:en] * s, dim=-1)
                pred[st:en] = (w * up_x[st:en].float()) @ D.float()
                if st < 1024:
                    a = torch.sort(w, dim=-1, descending=True).values
                    eff.append((1.0 / w.pow(2).sum(-1)).mean().item())
                    r_med.append((a[:, 0] / a[:, NK // 2]).mean().item())
                    r_1311.append((a[:, 0] / a[:, 1311]).mean().item())

            def stats(sl):
                p, t = pred[sl], target[sl]
                mse = (p - t).pow(2).mean().item()
                rel = p.norm(dim=-1).div(t.norm(dim=-1).clamp_min(1e-12))
                cos = F.cosine_similarity(p, t, dim=-1)
                return {"rel_norm": mse / t.pow(2).mean().item(), "rel": rel.mean().item(),
                        "cos": cos.mean().item()}

            row = {"scale": s, "effN": float(np.mean(eff)), "wmax_wmed": float(np.mean(r_med)),
                   "wmax_w1311": float(np.mean(r_1311)),
                   "train": stats(tr), "val": stats(va)}
            results[str(s)] = row
            print(f"s={s:<4} effN={row['effN']:8.1f} wmax/wmed={row['wmax_wmed']:9.1f} "
                  f"wmax/w1311={row['wmax_w1311']:8.1f} | val rel={row['val']['rel']:.4f} "
                  f"cos={row['val']['cos']:.4f}", flush=True)
            del pred
    out = ROOT / "exam/softmax/results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "exam0_scale.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
