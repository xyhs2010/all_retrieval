"""Test fast Gauss-Newton fit of s vs grid for exam14 with fixed b0."""
import json, time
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
    l=39; M=100; N=4096; K=64; b0=-0.6330
    idx=json.load(open(MODEL/"model.safetensors.index.json"))["weight_map"]; rng=np.random.default_rng(0)
    G=get_tensor(idx,f"model.language_model.layers.{l}.mlp.experts.gate_up_proj")[:,:INTER].reshape(NK,HIDDEN).to("cuda",torch.float32)
    alive=(G.norm(dim=1)>0.1).nonzero().flatten()
    pick=alive[torch.randperm(len(alive),device="cuda",generator=torch.Generator(device="cuda").manual_seed(0))[:M]]
    Gs=G[pick].contiguous()
    Xmm=np.load(LAYERS/f"layer_{l:02d}.npy",mmap_mode="r").reshape(N_ALL,HIDDEN)
    tok=rng.permutation(N_ALL)[:N]
    X=torch.from_numpy(np.ascontiguousarray(Xmm[tok])).to("cuda",torch.float32)
    grid=torch.linspace(0,0.05,1001,device="cuda")
    with torch.inference_mode():
        Y=F.linear(X,Gs)
        maxerr=0; relg=[]; reln=[]; sdiff=[]
        t0=time.time()
        for j in range(M):
            y=Y[:,j]; vals,ii=torch.topk(y,K,largest=True,sorted=False)
            w=torch.softmax(vals,dim=0); xm=(w[:,None]*X[ii]).sum(0); z=X@xm
            mask=y>0.5; ym=y[mask]; zm=z[mask]; lm=torch.log(ym.clamp_min(1e-12))
            # grid ref
            r=b0+ym[:,None]-zm[:,None]*grid[None,:]
            pred=torch.exp(r.clamp(-30,30))
            s_grid=float(grid[((ym[:,None]-pred)**2).sum(0).argmin()].item())
            # GN init from log-space with b0
            s=float((zm*(ym+b0-lm)).sum()/zm.pow(2).sum().clamp_min(1e-12))
            s=max(min(s,0.05),-0.01)
            for it in range(8):
                rr=b0+ym-s*zm
                e=torch.exp(rr.clamp(-30,30))
                res=ym-e
                J=zm*e
                den=(J*J).sum().clamp_min(1e-20)
                ds=-(J*res).sum()/den
                s2=s+float(ds.item())
                if not np.isfinite(s2) or s2< -0.1 or s2>0.2: break
                s=s2
                if abs(float(ds.item()))<1e-10: break
            yh=torch.exp((b0+ym-s*zm).clamp(-30,30))
            yhg=torch.exp((b0+ym-s_grid*zm).clamp(-30,30))
            reln.append(float((yh-ym).norm()/ym.norm()))
            relg.append(float((yhg-ym).norm()/ym.norm()))
            sdiff.append(s-s_grid)
        print("time",time.time()-t0,"sdiff max/med",np.max(np.abs(sdiff)),np.median(np.abs(sdiff)))
        print("rel_gn median",np.median(reln),"rel_grid",np.median(relg),
              "gn-mean",np.mean(reln),"grid",np.mean(relg))
if __name__=="__main__": main()
