"""exam11/12 sweep: exam11 ffn_log (scale=1, piecewise f, selfnorm+C) + old exam1 diff, last k layers."""
import argparse, json, math, sys, time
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
LAYERS = DATA / "moe_as_ivf/layers"
CACHE = DATA / "tune/cache_sample0_1024.npz"
DIFF_W = DATA / "tune/exam1/weights"
OUT = ROOT / "exam/tune/results"
HIDDEN, INTER, E, NK = 2048, 512, 256, 256 * 512
N_TOK, SEQ, N_ALL = 1023, 1024, 32 * 4096
E2 = math.exp(2.0)
SCALE = 1.0
KEEP = 3
KS = (1, 10, 128, 1000)


class FixedKV:
    def __init__(self, k, v):
        self.k, self.v = k, v
    def update(self, key_states, value_states, layer_idx, kwargs=None):
        return self.k, self.v


def get_tensor(idx, key):
    with safe_open(str(MODEL / idx[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def f_piece(u):
    return torch.where(u <= 2.0, torch.exp(u.clamp(max=2.0)), E2 * (u - 1.0))


def summaries(r, soft):
    out = {"mean": float(r.mean()), "median": float(np.median(r)),
           "top1": float((r < 1).mean()), "soft_mean": float(soft.mean())}
    for k in KS:
        out[f"top{k}"] = float((r < k).mean())
    return out


def eval_hidden(h2d, tokens, lm, lm_head):
    with torch.inference_mode():
        hn = lm.norm(h2d.to("cuda:0"))
        ranks = np.empty(N_TOK, dtype=np.int32); soft = np.empty(N_TOK, dtype=np.float32)
        for st in range(0, N_TOK, 128):
            en = min(st + 128, N_TOK)
            logits = lm_head(hn[st:en]).float()
            tgt = torch.from_numpy(tokens[st + 1:en + 1]).to("cuda:0").long()
            tl = logits.gather(1, tgt[:, None])
            ranks[st:en] = (logits > tl).sum(1).cpu().numpy()
            soft[st:en] = (tl.squeeze(1) - torch.logsumexp(logits, dim=-1)).cpu().numpy()
    return ranks, soft


def ffn_log_chunk(x2, G, U, D, Wr, e_of_k, C, chunk=128):
    outs = []
    for st in range(0, x2.shape[0], chunk):
        en = min(st + chunk, x2.shape[0])
        xx = x2[st:en].float()
        y = F.linear(xx, G)
        r = F.linear(xx, Wr)
        re = r[:, e_of_k]
        upx = F.linear(xx, U)
        fw = f_piece(SCALE * y + 2.0 * re)
        w = fw / fw.sum(dim=1, keepdim=True)
        outs.append(C * ((w * upx) @ D))
    return torch.cat(outs, 0)


def fit_ridge(x_np, d_np, lam_rel=0.3):
    x = torch.from_numpy(x_np).to("cuda", torch.float32)
    d = torch.from_numpy(d_np).to("cuda", torch.float32)
    mx, md = x.mean(0), d.mean(0)
    xc, dc = x - mx, d - md
    Cxx = (xc.T @ xc).double().cpu()
    Cxy = (xc.T @ dc).double().cpu()
    del x, d, xc, dc
    torch.cuda.empty_cache()
    lam = lam_rel * float(torch.trace(Cxx) / Cxx.shape[0])
    W = torch.linalg.solve(Cxx + lam * torch.eye(Cxx.shape[0], dtype=torch.float64), Cxy)
    b = md.double().cpu() - mx.double().cpu() @ W
    return W.float(), b.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-start", type=int, default=1)
    ap.add_argument("--max-k", type=int, default=40)
    ap.add_argument("--diff-dir", default=str(DIFF_W))
    ap.add_argument("--out-prefix", default="exam11")
    ap.add_argument("--compute-diff", action="store_true")
    ap.add_argument("--diff-tokens", type=int, default=32768)
    args = ap.parse_args()
    idx_w = json.load(open(MODEL / "model.safetensors.index.json"))["weight_map"]
    e_of_k = torch.arange(NK, device="cuda:0") // INTER

    # calibration constant C_l for every layer
    cal_path = DATA / "tune/exam11_cals.json"
    if cal_path.exists():
        cals = json.loads(cal_path.read_text())
    else:
        cals = {}
    for l in range(40):
        if str(l) in cals:
            continue
        key = f"model.language_model.layers.{l}.mlp"
        gu = get_tensor(idx_w, f"{key}.experts.gate_up_proj").to("cuda", torch.float32)
        G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
        U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous(); del gu
        dw = get_tensor(idx_w, f"{key}.experts.down_proj").to("cuda", torch.float32)
        D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous(); del dw
        Wr = get_tensor(idx_w, f"{key}.gate.weight").to("cuda", torch.float32)
        Xmm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
        rng = np.random.default_rng(123)
        Xcal = np.ascontiguousarray(Xmm[rng.permutation(N_ALL)[:256]])
        with torch.inference_mode():
            xc = torch.from_numpy(Xcal).to("cuda", torch.float32)
            lo = ffn_log_chunk(xc, G, U, D, Wr, e_of_k, 1.0)
            y = F.linear(xc, G); upx = F.linear(xc, U); r = F.linear(xc, Wr)
            probs = torch.softmax(r, dim=-1)
            tw, ti = torch.topk(probs, 8, dim=-1); tw = tw / tw.sum(-1, keepdim=True)
            wn = torch.zeros(xc.shape[0], E, dtype=torch.float32, device="cuda")
            wn.scatter_(1, ti, tw)
            act = F.silu(y) * upx
            no = ((act.view(xc.shape[0], E, INTER) * wn[:, :, None]).reshape(xc.shape[0], NK) @ D)
            C = float((lo * no).sum() / (lo * lo).sum().clamp_min(1e-12))
        cals[str(l)] = C
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        cal_path.write_text(json.dumps(cals, indent=2))
        print(f"cal L{l}: C={C:.4g}", flush=True)
        del G, U, D, Wr
        torch.cuda.empty_cache()

    d = np.load(CACHE); tokens = d["tokens"]
    layer_inputs = torch.from_numpy(d["layer_inputs"]).to(torch.bfloat16)
    normal_z = torch.from_numpy(d["z"]).to(torch.bfloat16)
    kv = {l: (torch.from_numpy(d[f"k{l}"]).to(torch.bfloat16).to("cuda:0"),
              torch.from_numpy(d[f"v{l}"]).to(torch.bfloat16).to("cuda:0"))
          for l in range(40) if f"k{l}" in d.files}
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval(); _inf = torch.inference_mode(); _inf.__enter__()
    lm = model.model.language_model; lm_head = model.lm_head; layers = lm.layers
    lm.norm.to("cuda:0"); lm_head.to("cuda:0")
    dummy = torch.zeros(1, SEQ, HIDDEN, dtype=torch.bfloat16, device="cuda:0")
    full_pos = torch.arange(SEQ, device="cuda:0").view(1, 1, -1).expand(4, 1, -1)
    text_pos = full_pos[0]
    pe = tuple(t.to("cuda:0") for t in lm.rotary_emb(dummy, full_pos[1:]))
    mk = {"config": lm.config, "inputs_embeds": dummy, "attention_mask": None,
          "cache": None, "position_ids": text_pos}
    m_full = create_causal_mask(**mk); m_lin = create_recurrent_attention_mask(**mk)
    if m_full is not None: m_full = m_full.to("cuda:0")
    if m_lin is not None: m_lin = m_lin.to("cuda:0")
    OUT.mkdir(parents=True, exist_ok=True)
    ranks_path = OUT / f"{args.out_prefix}_ranks.npz"; soft_path = OUT / f"{args.out_prefix}_soft.npz"
    metrics_path = OUT / f"{args.out_prefix}_metrics.json"
    ranks_store = {}; soft_store = {}; metrics = {}
    if ranks_path.exists():
        z = np.load(ranks_path); ranks_store.update({k: z[k] for k in z.files})
    if soft_path.exists():
        z = np.load(soft_path); soft_store.update({k: z[k] for k in z.files})
    if metrics_path.exists(): metrics = json.loads(metrics_path.read_text())
    if "normal" not in ranks_store:
        r, s = eval_hidden(normal_z[:N_TOK], tokens, lm, lm_head)
        ranks_store["normal"], soft_store["normal"] = r, s
        metrics["normal"] = summaries(r, s)
        np.savez(ranks_path, **ranks_store); np.savez(soft_path, **soft_store)
        metrics_path.write_text(json.dumps(metrics, indent=2))
    print("normal top1=", metrics["normal"]["top1"], flush=True)
    diff_dir = Path(args.diff_dir)
    diff_dir.mkdir(parents=True, exist_ok=True)
    rng_diff = np.random.default_rng(12)
    diff_tok = rng_diff.permutation(np.arange(4096, N_ALL))[:args.diff_tokens]

    def ensure_diff(l):
        wp = diff_dir / f"layer_{l:02d}_all_W.npy"
        bp = diff_dir / f"layer_{l:02d}_all_b.npy"
        if wp.exists() and bp.exists():
            return
        t0 = time.time()
        key = f"model.language_model.layers.{l}.mlp"
        gu = get_tensor(idx_w, f"{key}.experts.gate_up_proj").to("cuda", torch.float32)
        G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
        U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous(); del gu
        dw = get_tensor(idx_w, f"{key}.experts.down_proj").to("cuda", torch.float32)
        D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous(); del dw
        Wr = get_tensor(idx_w, f"{key}.gate.weight").to("cuda", torch.float32)
        Xmm = np.load(LAYERS / f"layer_{l:02d}.npy", mmap_mode="r").reshape(N_ALL, HIDDEN)
        Xtr = np.ascontiguousarray(Xmm[diff_tok]).astype(np.float32)
        C = float(cals[str(l)])
        n = len(Xtr)
        dnp = np.empty((n, HIDDEN), dtype=np.float32)
        with torch.inference_mode():
            for st in range(0, n, 128):
                en = min(st + 128, n)
                xb = torch.from_numpy(Xtr[st:en]).to("cuda", torch.float32)
                lo = ffn_log_chunk(xb, G, U, D, Wr, e_of_k, C)
                y = F.linear(xb, G); r = F.linear(xb, Wr); upx = F.linear(xb, U)
                probs = torch.softmax(r, dim=-1)
                tw, ti = torch.topk(probs, 8, dim=-1); tw = tw / tw.sum(-1, keepdim=True)
                wn = torch.zeros(xb.shape[0], E, dtype=torch.float32, device="cuda")
                wn.scatter_(1, ti, tw)
                act = F.silu(y) * upx
                no = ((act.view(xb.shape[0], E, INTER) * wn[:, :, None]).reshape(xb.shape[0], NK) @ D)
                dnp[st:en] = (no - lo).cpu().numpy()
        W, b = fit_ridge(Xtr, dnp, 0.3)
        np.save(wp, W.half().numpy())
        np.save(bp, b.numpy())
        del G, U, D, Wr, Xtr, dnp
        torch.cuda.empty_cache()
        print(f"new diff L{l:02d} done {time.time()-t0:.1f}s C={C:.2f}", flush=True)

    loaded = set()
    for l in range(40 - KEEP, 40):
        layers[l].to("cuda:0"); loaded.add(l)
    for k in range(args.k_start, args.max_k + 1):
        t_k = time.time(); start = 40 - k
        if args.compute_diff:
            ensure_diff(start)
        h = layer_inputs[start].unsqueeze(0).to("cuda:0")
        for l in range(start, 40):
            t_l = time.time()
            layer = layers[l]; evict = False
            if l not in loaded:
                layer.to("cuda:0"); loaded.add(l); evict = l < 40 - KEEP
            mlp = layer.mlp
            gu = mlp.experts.gate_up_proj.detach()
            G = gu[:, :INTER].reshape(NK, HIDDEN).to(torch.float32).contiguous()
            U = gu[:, INTER:].reshape(NK, HIDDEN).to(torch.float32).contiguous()
            del gu
            dw = mlp.experts.down_proj.detach()
            D = dw.permute(0, 2, 1).reshape(NK, HIDDEN).to(torch.float32).contiguous()
            del dw
            Wr = mlp.gate.weight.detach().to(torch.float32)
            is_full = layer.block_type == "full_attention"
            fkv = FixedKV(*kv[l]) if is_full else None
            residual = h
            xin = layer.input_layernorm(h)
            if is_full:
                a_out, _ = layer.self_attn(hidden_states=xin, position_embeddings=pe,
                                           attention_mask=m_full, position_ids=text_pos, cache=fkv)
            else:
                a_out = layer.linear_attn(hidden_states=xin, cache=None, attention_mask=m_lin)
            h = residual + a_out; residual = h
            x = layer.post_attention_layernorm(h); x2 = x.reshape(-1, HIDDEN)
            shared = torch.sigmoid(mlp.shared_expert_gate(x2)) * mlp.shared_expert(x2)
            flog = ffn_log_chunk(x2, G, U, D, Wr, e_of_k, cals[str(l)])
            Wd = torch.from_numpy(np.load(Path(args.diff_dir) / f"layer_{l:02d}_all_W.npy").astype(np.float32)).to("cuda:0")
            bd = torch.from_numpy(np.load(Path(args.diff_dir) / f"layer_{l:02d}_all_b.npy").astype(np.float32)).to("cuda:0")
            diff = x2.float() @ Wd + bd
            m = shared.float() + flog + diff
            h = residual + m.to(torch.bfloat16).reshape(x.shape)
            del G, U, D, Wr, Wd, bd, flog, diff
            if evict:
                layer.to("cpu"); loaded.remove(l)
            torch.cuda.empty_cache()
            if l in (start, 39):
                print(f"  k={k} l={l} {time.time()-t_l:.1f}s", flush=True)
        key = f"k{k}_exam11_diff"
        r, s = eval_hidden(h[0, :N_TOK], tokens, lm, lm_head)
        ranks_store[key], soft_store[key] = r, s
        metrics[key] = summaries(r, s)
        print(f"k={k:02d} exam11+diff: top1={metrics[key]['top1']:.4f} "
              f"mean={r.mean():8.1f} top128={metrics[key]['top128']:.4f} "
              f"soft={s.mean():.3f} ({time.time()-t_k:.1f}s)", flush=True)
        np.savez(ranks_path, **ranks_store); np.savez(soft_path, **soft_store)
        metrics_path.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
