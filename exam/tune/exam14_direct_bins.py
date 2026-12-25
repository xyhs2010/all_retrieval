"""exam14 direct-loss fit: error by actual y=g.x bins."""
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
    ap=argparse.ArgumentParser()
    ap.add_argument("--layers",type=int,nargs="*",default=[0,20,39]); ap.add_argument("--neurons",type=int,default=100)
    ap.add_argument("--tokens",type=int,default=4096); ap.add_argument("--K",type=int,default=64); ap.add_argument("--seed",type=int,default=0)
    args=ap.parse_args()
    idx=json.load(open(MODEL/"model.safetensors.index.json"))["weight_map"]; rng=np.random.default_rng(args.seed)
    s_grid=torch.linspace(0,0.05,1001,device="cuda")
    B0={0:-1.0404,20:-1.0318,39:-0.6330}
    edges=[0.5,0.75,1.0,1.25,1.5,2.0,3.0,5.0,1e9]
    names=["0.5-0.75","0.75-1","1-1.25","1.25-1.5","1.5-2","2-3","3-5",">5"]
    for l in args.layers:
        key=f"model.language_model.layers.{l}.mlp"
        G=get_tensor(idx,f"{key}.experts.gate_up_proj")[:,:INTER].reshape(NK,HIDDEN).to("cuda",torch.float32)
        alive=(G.norm(dim=1)>0.1).nonzero().flatten()
        pick=alive[torch.randperm(len(alive),device="cuda",generator=torch.Generator(device="cuda").manual_seed(args.seed))[:args.neurons]]
        Gs=G[pick].contiguous()
        Xmm=np.load(LAYERS/f"layer_{l:02d}.npy",mmap_mode="r").reshape(N_ALL,HIDDEN)
        tok=rng.permutation(N_ALL)[:args.tokens]
        X=torch.from_numpy(np.ascontiguousarray(Xmm[tok])).to("cuda",torch.float32)
        cnt=np.zeros(len(names)); se=np.zeros(len(names)); sy2=np.zeros(len(names)); sum_ratio=np.zeros(len(names)); n_over=np.zeros(len(names)); n_under=np.zeros(len(names))
        with torch.inference_mode():
            Y=F.linear(X,Gs)
            for j in range(args.neurons):
                y=Y[:,j]; vals,ii=torch.topk(y,args.K,largest=True,sorted=False)
                w=torch.softmax(vals,dim=0); xmean=(w[:,None]*X[ii]).sum(0); z=X@xmean
                mask=y>0.5
                if int(mask.sum())<10: continue
                ym=y[mask]; zm=z[mask]
                b0=B0.get(l,0.0)
                r=b0+ym[:,None]-zm[:,None]*s_grid[None,:]
                loss=((ym[:,None]-torch.exp(r.clamp(-30,30)))**2).sum(0)
                s_best=float(s_grid[loss.argmin()].item())
                yhat=torch.exp((b0+ym-s_best*zm).clamp(-30,30))
                yv=ym.cpu().numpy(); ph=yhat.cpu().numpy()
                for bi in range(len(names)):
                    m=(yv>=edges[bi])&(yv<edges[bi+1])
                    cnt[bi]+=m.sum(); se[bi]+=((ph[m]-yv[m])**2).sum(); sy2[bi]+=(yv[m]**2).sum()
                    sum_ratio[bi]+=(ph[m]/yv[m]).sum()
                    n_over[bi]+=(ph[m]>yv[m]).sum(); n_under[bi]+=(ph[m]<yv[m]).sum()
        print(f"=== layer {l} K={args.K} ===")
        for bi,nm in enumerate(names):
            if cnt[bi]==0: print(f"{nm:10s} count=0"); continue
            rel=(se[bi]/sy2[bi])**0.5; ratio=sum_ratio[bi]/cnt[bi]
            print(f"{nm:10s} frac={cnt[bi]/cnt.sum():.3f} rel_err={rel:.3f} mean(yhat/y)={ratio:.3f} "
                  f"over={n_over[bi]/cnt[bi]:.3f} under={n_under[bi]/cnt[bi]:.3f}")
        del G,Gs,X,Y; torch.cuda.empty_cache()
if __name__=="__main__": main()
