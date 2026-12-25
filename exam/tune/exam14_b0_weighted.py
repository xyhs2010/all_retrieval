"""exam14 + shared b0, fit s/b0 with sample weights y."""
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
    ap.add_argument("--iters",type=int,default=200); ap.add_argument("--smax",type=float,default=0.05)
    args=ap.parse_args()
    idx=json.load(open(MODEL/"model.safetensors.index.json"))["weight_map"]; rng=np.random.default_rng(args.seed)
    s_grid=torch.linspace(0,args.smax,1001,device="cuda")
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
        data=[]; b0=0.0
        with torch.inference_mode():
            Y=F.linear(X,Gs)
            for j in range(args.neurons):
                y=Y[:,j]; vals,ii=torch.topk(y,args.K,largest=True,sorted=False)
                w=torch.softmax(vals,dim=0); xm=(w[:,None]*X[ii]).sum(0); z=X@xm
                mask=y>0.5
                if int(mask.sum())<10: continue
                data.append((y[mask], z[mask], y[mask]))  # weight y
        s_list=[]; prev_b0=b0; stable=0
        for it in range(args.iters):
            num=0.0; den=0.0; s_list=[]
            with torch.inference_mode():
                for ym,zm,sw in data:
                    r=ym[:,None]-zm[:,None]*s_grid[None,:]
                    pred=torch.exp((b0+r).clamp(-30,30))
                    loss=(sw[:,None]*((ym[:,None]-pred)**2)).sum(0)
                    s=float(s_grid[loss.argmin()].item()); s_list.append(s)
                    raw=torch.exp((ym-s*zm).clamp(-30,30))
                    num+=float((sw*ym*raw).sum()); den+=float((sw*raw*raw).sum())
                c=num/den; b0=float(np.log(max(c,1e-30)))
            if abs(b0-prev_b0)<1e-4:
                stable+=1
                if stable>=3: break
            else:
                stable=0
            prev_b0=b0
        cnt=np.zeros(len(names)); se=np.zeros(len(names)); sy2=np.zeros(len(names)); nover=np.zeros(len(names)); nunder=np.zeros(len(names)); rels=[]; cors=[]
        with torch.inference_mode():
            for (ym,zm,sw),s in zip(data,s_list):
                yh=torch.exp((b0+ym-s*zm).clamp(-30,30))
                rels.append(float((yh-ym).norm()/ym.norm().clamp_min(1e-12)))
                cors.append(float(F.cosine_similarity(yh,ym,dim=0)))
                yv=ym.cpu().numpy(); ph=yh.cpu().numpy()
                for bi in range(len(names)):
                    m=(yv>=edges[bi])&(yv<edges[bi+1])
                    cnt[bi]+=m.sum(); se[bi]+=((ph[m]-yv[m])**2).sum(); sy2[bi]+=(yv[m]**2).sum()
                    nover[bi]+=(ph[m]>yv[m]).sum(); nunder[bi]+=(ph[m]<yv[m]).sum()
        sa=np.array(s_list)
        print(f"=== L{l:02d} iters={it+1} b0={b0:.4f} s_med={np.median(sa):.4g} "
              f"rel_med={np.median(rels):.4f} cos_med={np.median(cors):.4f} ===", flush=True)
        print("  s quantiles [0,5,25,50,75,95,100]%:", [round(float(x),6) for x in
              np.percentile(sa,[0,5,25,50,75,95,100])], "mean/std", round(float(sa.mean()),6), round(float(sa.std()),6), flush=True)
        for bi,nm in enumerate(names):
            if cnt[bi]==0: print(f"{nm:10s} count=0"); continue
            print(f"{nm:10s} frac={cnt[bi]/cnt.sum():.3f} rel={(se[bi]/sy2[bi])**0.5:.3f} "
                  f"over={nover[bi]/cnt[bi]:.3f} under={nunder[bi]/cnt[bi]:.3f}")
        del G,Gs,X,Y; torch.cuda.empty_cache()
if __name__=="__main__": main()
