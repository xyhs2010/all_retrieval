"""exam15 layer39: log_w = g - s*x_mean + b0 (shared vector), per-neuron bias b_k fitted; topk overlap."""
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT=Path("/root/all_retrieval"); DATA=ROOT/"data"; MODEL=DATA/"model/Qwen3.5-35B-A3B"; LAYERS=DATA/"moe_as_ivf/layers"
OUT=ROOT/"exam/tune/results/exam15_layer39.json"
HIDDEN,INTER,E,NK=2048,512,256,256*512
SPARSE_K=int(round(NK*0.01))
RATES=[0.1,0.01,0.03]
KTOP=64; CHUNK=2048; N_ALL=32*4096; N_EVAL=1023

def get_tensor(idx,k):
    with safe_open(str(MODEL/idx[k]),framework="pt",device="cpu") as f: return f.get_tensor(k)

def main():
    t0=time.time()
    idx=json.load(open(MODEL/"model.safetensors.index.json"))["weight_map"]
    key="model.language_model.layers.39.mlp"
    gu=get_tensor(idx,f"{key}.experts.gate_up_proj")
    G=gu[:,:INTER].reshape(NK,HIDDEN).cuda().float().contiguous(); del gu
    Wr=get_tensor(idx,f"{key}.gate.weight").cuda().float()
    X=np.load(DATA/"tune/exam14/x.npy")  # 8192 x
    Xt=torch.from_numpy(X).cuda().float()
    N=Xt.shape[0]
    Xmm=np.load(LAYERS/"layer_39.npy",mmap_mode="r").reshape(N_ALL,HIDDEN)
    Xe=torch.from_numpy(np.ascontiguousarray(Xmm[:N_EVAL])).cuda().float()
    e_of_k=torch.arange(NK,device="cuda")//INTER

    xmean_all=torch.empty(NK,HIDDEN,device="cuda",dtype=torch.float32)
    sumx_all=torch.empty(NK,HIDDEN,device="cuda",dtype=torch.float32)
    n_arr=torch.zeros(NK,device="cuda")
    sum_z=torch.zeros(NK,device="cuda")
    sum_lm=torch.zeros(NK,device="cuda")
    gnorm=torch.zeros(NK,device="cuda")
    A=torch.zeros(HIDDEN,HIDDEN,device="cuda")
    B=torch.zeros(HIDDEN,HIDDEN,device="cuda")
    r1={r:torch.zeros(HIDDEN,device="cuda") for r in RATES}
    s_all={r:torch.empty(NK,device="cuda") for r in RATES}
    with torch.inference_mode():
        for st in range(0,NK,CHUNK):
            en=min(st+CHUNK,NK)
            Gc=G[st:en]
            Y=F.linear(Xt,Gc)  # N x Kc
            vals,ii=torch.topk(Y,KTOP,dim=0,largest=True,sorted=False)
            w=torch.softmax(vals,dim=0)
            xm=torch.zeros(Gc.shape[0],HIDDEN,device="cuda")
            for rr in range(KTOP):
                xm.add_(w[rr][:,None]*Xt[ii[rr]])
            xmean_all[st:en]=xm
            Z=F.linear(Xt,xm)  # N x Kc
            gnc=Gc.norm(dim=1); xnc=xm.norm(dim=1).clamp_min(1e-12); gnorm[st:en]=gnc
            for r in RATES:
                s=r*gnc/xnc; s_all[r][st:en]=s
            mask=Y>0.5; nk=mask.sum(0).float(); n_arr[st:en]=nk
            logY=torch.log(Y.clamp_min(1e-12))
            lm=(mask*(logY-Y)).sum(0); sum_lm[st:en]=lm
            sz=(mask*Z).sum(0); sum_z[st:en]=sz
            mf=mask.float()
            sx=mf.T@Xt; sumx_all[st:en]=sx
            c=mf.sum(1)
            A.add_((Xt*c[:,None]).T@Xt)
            invsqrt=torch.where(nk>0,nk.rsqrt(),torch.zeros_like(nk))
            M=sx*invsqrt[:,None]
            B.add_(M.T@M)
            for r in RATES:
                s=s_all[r][st:en]
                tgt=mask*(logY-Y+s[None,:]*Z)
                vec=tgt.sum(1)
                r1[r].add_(Xt.T@vec)
            del Gc,Y,vals,ii,w,xm,Z,mask,mf,logY,lm,sz,sx,c,M,gnc,xnc
            if st % (CHUNK*16)==0:
                print(f"chunk {st}/{NK} {time.time()-t0:.1f}s",flush=True)
    print(f"stats done {time.time()-t0:.1f}s",flush=True)
    # solve b0 vector and b_k for each rate
    solutions={}
    for r in RATES:
        s=s_all[r]
        sum_target=sum_lm + s*sum_z
        coef=torch.where(n_arr>0,sum_target/n_arr,torch.zeros_like(sum_target))
        r2=coef@sumx_all
        A_mat=(A-B).double().cpu()
        tr=float(torch.trace(A_mat)); d=A_mat.shape[0]
        A_mat=A_mat + (1e-6*tr/d)*torch.eye(d,dtype=torch.float64)
        rhs=(r1[r]-r2).double().cpu()
        b0=torch.linalg.solve(A_mat,rhs).float()
        b0c=b0.cuda()
        bk=torch.where(n_arr>0,(sum_target - sumx_all@b0c)/n_arr,torch.zeros_like(n_arr))
        solutions[r]=(b0c,bk,s)
        print(f"rate {r}: b0 norm={float(b0.norm()):.4g} bk norm={float(bk.norm()):.4g} "
              f"bk med={float(bk.median()):.4g} n0={int((n_arr==0).sum())}",flush=True)
    # evaluate topk overlap on sample0 1023 tokens
    # first exam2 topk scores and exam15 scores chunked
    top2_k=1311
    score2=torch.empty(N_EVAL,NK,device="cuda",dtype=torch.float32)
    score15={r:torch.empty(N_EVAL,NK,device="cuda",dtype=torch.float32) for r in RATES}
    R_eval=F.linear(Xe,Wr)
    probs=torch.softmax(R_eval,dim=-1)
    p2=probs.pow(2); p2=p2/p2.sum(-1,keepdim=True)
    b0x={r:F.linear(Xe,solutions[r][0][None,:])[:,0] for r in RATES}
    with torch.inference_mode():
        for st in range(0,NK,CHUNK):
            en=min(st+CHUNK,NK)
            Gc=G[st:en]
            Ye=F.linear(Xe,Gc)
            Ze=F.linear(Xe,xmean_all[st:en])
            ek=e_of_k[st:en]
            score2[:,st:en]=Ye*p2[:,ek]
            re=2.0*R_eval[:,ek]
            for r in RATES:
                b0c,bk,s=solutions[r]
                score15[r][:,st:en]=Ye - s[st:en][None,:]*Ze + b0x[r][:,None] + re + bk[st:en][None,:]
            del Gc,Ye,Ze,ek,re
    over={}
    for r in RATES:
        idx2=torch.topk(score2,SPARSE_K,dim=1,largest=True,sorted=False).indices
        idx15=torch.topk(score15[r],SPARSE_K,dim=1,largest=True,sorted=False).indices
        mask=torch.zeros(N_EVAL,NK,dtype=torch.bool,device="cuda"); mask.scatter_(1,idx2,True)
        hits=mask.gather(1,idx15).float().sum(1)
        top1=(idx2[:,0]==idx15[:,0]).float().mean()
        over[r]={"overlap_mean":float((hits/SPARSE_K).mean()),"overlap_median":float((hits/SPARSE_K).median()),
                 "hits_mean":float(hits.mean()),"top1_match":float(top1),
                 "random":float(SPARSE_K/NK)}
        print(f"rate {r}: overlap ratio={over[r]['overlap_mean']:.4f} median={over[r]['overlap_median']:.4f} "
              f"top1_match={over[r]['top1_match']:.4f}",flush=True)
    OUT.write_text(json.dumps({"rates":over,"KTOP":KTOP,"N_eval":N_EVAL,"N_fit":N},indent=2))
    print("saved",OUT,flush=True)

if __name__=="__main__": main()
