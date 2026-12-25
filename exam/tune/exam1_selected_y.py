"""Distribution of linear(gate_w, x) for entries selected by exam1 topk importance."""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
LAYERS = DATA / "moe_as_ivf/layers"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
OUT = ROOT / "exam/tune/results/exam1_selected_y.json"

HIDDEN, INTER, E = 2048, 512, 256
NK = E * INTER
SPARSE_K = int(round(NK * 0.01))
N_ALL = 32 * 4096
N_TOK = 2048
CHUNK = 256


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def stats(vals):
    v = vals.astype(np.float64)
    qs = np.percentile(v, [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100])
    return {
        "mean": float(v.mean()), "std": float(v.std()),
        "q0": float(qs[0]), "q1": float(qs[1]), "q5": float(qs[2]),
        "q10": float(qs[3]), "q25": float(qs[4]), "q50": float(qs[5]),
        "q75": float(qs[6]), "q90": float(qs[7]), "q95": float(qs[8]),
        "q99": float(qs[9]), "q100": float(qs[10]),
        "frac_gt_0": float((v > 0).mean()),
        "frac_gt_0.5": float((v > 0.5).mean()),
        "frac_gt_1": float((v > 1).mean()),
        "frac_gt_2": float((v > 2).mean()),
        "frac_lt_0": float((v < 0).mean()),
    }


def main():
    idx = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    rng = np.random.default_rng(0)
    tok_idx = rng.permutation(N_ALL)[:N_TOK]
    e_of_k = torch.arange(NK, device="cuda") // INTER
    rows = []
    all_vals = []
    for l in range(40):
        t0 = time.time()
        key = f"model.language_model.layers.{l}.mlp"
        gu = get_tensor(idx, f"{key}.experts.gate_up_proj")
        G = gu[:, :INTER].reshape(NK, HIDDEN).to("cuda", torch.bfloat16).contiguous()
        del gu
        Wr = get_tensor(idx, f"{key}.gate.weight").to("cuda", torch.bfloat16)
        Xmm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
        vals_l = []
        with torch.inference_mode():
            for st in range(0, N_TOK, CHUNK):
                en = min(st + CHUNK, N_TOK)
                ids = tok_idx[st:en]
                x = torch.from_numpy(np.ascontiguousarray(Xmm[ids])).to("cuda", torch.bfloat16)
                gx = F.linear(x, G).float()
                p = torch.softmax(F.linear(x, Wr).float(), dim=-1)
                p2 = p.pow(2)
                p2 = p2 / p2.sum(-1, keepdim=True)
                imp = p2[:, e_of_k] * gx
                sel = torch.topk(imp, SPARSE_K, dim=-1, largest=True, sorted=False).indices
                vals = gx.gather(1, sel).cpu().numpy()
                vals_l.append(vals.ravel())
        v = np.concatenate(vals_l)
        all_vals.append(v.astype(np.float16))
        s = stats(v.astype(np.float32))
        s["layer"] = l
        rows.append(s)
        print(f"layer {l:02d} ({time.time()-t0:.1f}s): mean={s['mean']:.3f} std={s['std']:.3f} "
              f"q50={s['q50']:.3f} q5={s['q5']:.3f} q95={s['q95']:.3f} "
              f">0.5={s['frac_gt_0.5']:.3f} <0={s['frac_lt_0']:.3f}", flush=True)
        del G, Wr
        torch.cuda.empty_cache()
    pooled = np.concatenate(all_vals).astype(np.float32)
    overall = stats(pooled)
    overall["layer"] = "all"
    print("OVERALL:", json.dumps(overall, indent=2), flush=True)
    # histogram for convenience
    hist, edges = np.histogram(pooled, bins=100, range=(-2, 4))
    res = {"per_layer": rows, "overall": overall,
           "hist": {"counts": hist.tolist(), "edges": edges.tolist()}}
    OUT.write_text(json.dumps(res, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
