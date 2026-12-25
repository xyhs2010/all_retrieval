"""exam14 + shared scalar b0: fit log_w = g - s*x_mean, exp(linear + b0) ~= y."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT=Path("/root/all_retrieval"); DATA=ROOT/"data"; MODEL=DATA/"model/Qwen3.5-35B-A3B"; LAYERS=DATA/"moe_as_ivf/layers"
HIDDEN,INTER,E,NK=2048,512,256,256*512; N_ALL=32*4096
def get_tensor(idx,k):
    with safe_open(str(MODEL/idx[k]),framework="pt",device="cpu") as f: return f.get_tensor(k)
def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--layers",type=int,nargs="*",default=[0,20,39])
    ap.add_argument("--neurons",type=int,default=100); ap.add_argument("--tokens",type=int,default=4096)
    ap.add_argument("--K",type=int,default=64); ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--iters",type=int,default=4); ap.add_argument("--smax",type=float,default=0.05)
    args=ap.parse_args()
    idx=json.load(open(MODEL/"model.safetensors.index.json"))["weight_map"]; rng=np.random.default_rng(args.seed)
    s_grid=torch.linspace(0,args.smax,1001,device="cuda")
    for l in args.layers:
        key=f"model.language_model.layers.{l}.mlp"
        G=get_tensor(idx,f"{key}.experts.gate_up_proj")[:,:INTER].reshape(NK,HIDDEN).to("cuda",torch.float32)
        alive=(G.norm(dim=1)>0.1).nonzero().flatten()
        pick=alive[torch.randperm(len(alive),device="cuda",generator=torch.Generator(device="cuda").manual_seed(args.seed))[:args.neurons]]
        Gs=G[pick].contiguous()
        Xmm=np.load(LAYERS/f"layer_{l:02d}.npy",mmap_mode="r").reshape(N_ALL,HIDDEN)
        tok=rng.permutation(N_ALL)[:args.tokens]
        X=torch.from_numpy(np.ascontiguousarray(Xmm[tok])).to("cuda",torch.float32)
        data=[]; b0=0.0
        with torch.inference_mode():
            Y=F.linear(X,Gs)
            for j in range(args.neurons):
                y=Y[:,j]; vals,ii=torch.topk(y,args.K,largest=True,sorted=False)
                w=torch.softmax(vals,dim=0); xm=(w[:,None]*X[ii]).sum(0); z=X@xm
                mask=y>0.5
                if int(mask.sum())<10: continue
                data.append((y[mask], z[mask]))
        for it in range(args.iters):
            num=0.0; den=0.0; s_list=[]; ss_val=0.0; cnt=0
            with torch.inference_mode():
                for ym,zm in data:
                    r=ym[:,None]-zm[:,None]*s_grid[None,:]
                    pred=torch.exp((b0+r).clamp(-30,30))
                    loss=((ym[:,None]-pred)**2).sum(0)
                    si=int(loss.argmin().item()); s=float(s_grid[si].item()); s_list.append(s)
                    raw=torch.exp((ym-s*zm).clamp(-30,30))
                    num+=float((ym*raw).sum()); den+=float((raw*raw).sum())
                c=num/den
            b0=float(np.log(max(c,1e-30)))
            # final metrics
            rels=[]; cors=[]; ratio_num=0.0; ratio_cnt=0; y_sq=0.0
            with torch.inference_mode():
                for (ym,zm),s in zip(data,s_list):
                    yh=torch.exp((b0+ym-s*zm).clamp(-30,30))
                    rels.append(float((yh-ym).norm()/ym.norm().clamp_min(1e-12)))
                    cors.append(float(F.cosine_similarity(yh,ym,dim=0)))
                    ratio_num+=float((yh/ym).sum()); ratio_cnt+=ym.numel(); y_sq+=float((yh-ym).pow(2).sum())
            print(f"L{l:02d} it{it}: b0={b0:.4f} mean_ratio={ratio_num/max(ratio_cnt,1):.3f} "
                  f"rel_med={np.median(rels):.4f} cos_med={np.median(cors):.4f} "
                  f"s_med={np.median(s_list):.4g}", flush=True)
        del G,Gs,X,Y; torch.cuda.empty_cache()
if __name__=="__main__": main()
