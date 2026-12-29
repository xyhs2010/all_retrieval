"""Pretrain layer38 sparse FFN params to match normal layer38 routed FFN (relative MSE) on 199 samples."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_recurrent_attention_mask

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
MODEL = DATA / "model/Qwen3.5-35B-A3B"
CACHE = DATA / "fitlog/exam4/cache"
L38 = DATA / "fitlog/exam4/layer_38"
OUT = DATA / "fitlog/exam4/pretrain38"
RES = ROOT / "exam/fitlog/results_exam4_pretrain38.json"
HIDDEN, INTER, NE, TOPK = 2048, 512, 256, 8
NK = NE * INTER
K = int(round(NK * 0.01))
T, N_POS, VAL_S = 4096, 4095, 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-scale", type=float, default=1e-2)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nsamples", type=int, default=199)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--loss-mode", choices=["relmse","mse","cos"], default="relmse")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(MODEL), dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False)
    del model.model.visual
    model.config._experts_implementation = "eager"
    model.config.text_config._experts_implementation = "eager"
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lm = model.model.language_model
    l38 = lm.layers[38]
    l38.to("cuda")
    dummy = torch.zeros(1, T, HIDDEN, dtype=torch.bfloat16, device="cuda")
    m_lin = create_recurrent_attention_mask(
        config=lm.config, inputs_embeds=dummy, attention_mask=None, cache=None,
        position_ids=torch.arange(T, device="cuda").view(1, 1, -1)[0, 0:1].expand(1, T))
    if m_lin is not None:
        m_lin = m_lin.to("cuda")
    gu = l38.mlp.experts.gate_up_proj.detach()
    G = gu[:, :INTER].reshape(NK, HIDDEN).contiguous()
    U = gu[:, INTER:].reshape(NK, HIDDEN).contiguous()
    dw = l38.mlp.experts.down_proj.detach()
    Db = dw.permute(0, 2, 1).reshape(NK, HIDDEN).contiguous()
    Df = Db.float()
    Wr_bf = l38.mlp.gate.weight.detach().to(torch.bfloat16)
    Wr_f = Wr_bf.float()
    g1 = torch.from_numpy(np.load(L38 / "gate1_proj.npy")).to("cuda", torch.float32)
    b_init = torch.from_numpy(np.load(L38 / "bias.npy")).to("cuda", torch.float32)
    print(f"weights loaded {time.time()-t0:.1f}s", flush=True)

    h_main = np.load(CACHE / "h_in38_main.npy", mmap_mode="r")
    h_extra = np.load(CACHE / "h_in38_extra167.npy", mmap_mode="r")
    h_val = np.load(CACHE / "h_in38_val8.npy", mmap_mode="r")

    def x38_for(h_np):
        with torch.no_grad():
            h = torch.from_numpy(np.array(h_np)).to("cuda", torch.bfloat16).unsqueeze(0)
            xin = l38.input_layernorm(h)
            a = l38.linear_attn(hidden_states=xin, cache=None, attention_mask=m_lin)
            hmid = h + a
            x2 = l38.post_attention_layernorm(hmid)
        return x2.squeeze(0).contiguous().cpu()

    x_train, x_tr_sample = [], []
    for s in range(args.nsamples):
        hnp = np.array(h_main[s]) if s < 32 else np.array(h_extra[s - 32])
        x = x38_for(hnp)
        if s != VAL_S:
            x_tr_sample.append(x)
    x_val7 = x38_for(h_main[VAL_S])
    x_val8 = [x38_for(h_val[s]) for s in range(len(h_val))]
    print(f"x38 ready {time.time()-t0:.1f}s", flush=True)

    sg = torch.nn.Parameter(torch.ones(NK, device="cuda", dtype=torch.float32))
    sr = torch.nn.Parameter(torch.full((NK,), 2.0, device="cuda", dtype=torch.float32))
    bias = torch.nn.Parameter(b_init.clone())
    scale = torch.nn.Parameter(torch.tensor(58.3004, device="cuda", dtype=torch.float32))
    SR = sr.view(NE, INTER)
    eye_nk = None

    def forward_all(x2d, sg_, sr_, b_, sc_):
        n = x2d.shape[0]
        out = torch.empty(n, HIDDEN, device="cuda", dtype=torch.float32)
        SR_ = sr_.view(NE, INTER)
        for st in range(0, n, 512):
            en = min(st + 512, n)
            xb_bf = x2d[st:en]
            xb = xb_bf.float()
            gx = xb @ g1.T
            r = xb @ Wr_f.T
            logits = sg_.unsqueeze(0) * gx + (r.unsqueeze(2) * SR_.unsqueeze(0)).reshape(-1, NK) + b_
            vals, top = torch.topk(logits, K, dim=-1, sorted=False)
            w = torch.exp(vals)
            up_x = F.linear(xb_bf, U).float()
            coef = torch.zeros_like(logits).scatter(1, top, w * up_x.gather(1, top))
            out[st:en] = sc_ * (coef @ Df)
        return out

    @torch.no_grad()
    def normal_all(x2d):
        out = torch.empty(x2d.shape[0], HIDDEN, device="cuda", dtype=torch.float32)
        for st in range(0, x2d.shape[0], 512):
            en = min(st + 512, x2d.shape[0])
            xb = x2d[st:en]
            gx = F.linear(xb, G)
            ux = F.linear(xb, U)
            act = F.silu(gx) * ux
            probs = torch.softmax(F.linear(xb, Wr_bf).float(), dim=-1)
            tw, ti = torch.topk(probs, TOPK, dim=-1)
            tw = tw / tw.sum(-1, keepdim=True)
            wn = torch.zeros(en - st, NE, dtype=act.dtype, device="cuda")
            wn.scatter_(1, ti, tw.to(act.dtype))
            out[st:en] = ((act.view(-1, NE, INTER) * wn[:, :, None]).reshape(-1, NK) @ Db).float()
        return out

    def relmse(pred, tgt):
        if args.loss_mode == "mse":
            return (pred - tgt).pow(2).mean()
        if args.loss_mode == "cos":
            return (1.0 - F.cosine_similarity(pred, tgt, dim=-1)).mean()
        return ((pred - tgt).pow(2).sum(-1) / tgt.pow(2).sum(-1).clamp_min(1e-8)).mean()

    @torch.no_grad()
    def eval_val():
        errs = []
        for j, x in enumerate([x_val7] + x_val8):
            n = normal_all(x[:N_POS].cuda())
            p = forward_all(x[:N_POS].cuda(), sg, sr, bias, scale)
            errs.append(float(relmse(p, n)))
        return float(np.mean(errs))

    opt = torch.optim.AdamW([{"params": [sg, sr, bias], "lr": args.lr},
                             {"params": [scale], "lr": args.lr_scale}], weight_decay=0.0)
    hist = []
    v0 = eval_val()
    best_val = v0
    best_state = (sg.detach().clone(), sr.detach().clone(), bias.detach().clone(),
                  float(scale.item()))
    print(f"initial val_relmse={v0:.4f} t={time.time()-t0:.1f}s", flush=True)
    for step in range(1, args.steps + 1):
        s = int(rng.integers(0, len(x_tr_sample)))
        sel = torch.from_numpy(rng.choice(N_POS, size=args.batch, replace=False))
        xb = x_tr_sample[s][sel].to("cuda", torch.bfloat16)
        with torch.no_grad():
            target = normal_all(xb)
        pred = forward_all(xb, sg, sr, bias, scale)
        loss = relmse(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == 1 or step == args.steps:
            ve = eval_val()
            hist.append({"step": step, "loss": float(loss.item()), "val_relmse": ve,
                         "scale": float(scale.item()), "time": round(time.time() - t0, 1)})
            print(f"step {step:4d} loss={loss.item():.4f} val_relmse={ve:.4f} "
                  f"scale={scale.item():.3f} t={time.time()-t0:.1f}s", flush=True)
            if ve < best_val:
                best_val = ve
                best_state = (sg.detach().clone(), sr.detach().clone(), bias.detach().clone(),
                              float(scale.item()))
        del xb, target, pred, loss
    args.out.mkdir(parents=True, exist_ok=True)
    bs, br, bb, bsc = best_state
    np.save(args.out / "s_gate.npy", bs.cpu().numpy())
    np.save(args.out / "s_router.npy", br.cpu().numpy())
    np.save(args.out / "bias.npy", bb.cpu().numpy())
    np.save(args.out / "scale.npy", np.array([bsc], dtype=np.float32))
    RES.write_text(json.dumps({"args": {k: (str(v) if isinstance(v, Path) else v)
                                        for k, v in vars(args).items()},
                               "initial_val_relmse": v0, "best_val_relmse": best_val,
                               "history": hist}, indent=2))
    print(f"saved {args.out} best_val_relmse={best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
