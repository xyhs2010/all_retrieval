"""Prepare layer39 x (1024) and gate_w rows whose max(gate_w.x)>2 on those x."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT=Path("/root/all_retrieval"); DATA=ROOT/"data"; MODEL=DATA/"model/Qwen3.5-35B-A3B"; LAYERS=DATA/"moe_as_ivf/layers"
OUT=DATA/"tune/exam14"
HIDDEN,INTER,E,NK=2048,512,256,256*512; N_ALL=32*4096
N=8192; THRESH=6.0; L=39

def get_tensor(idx,k):
    with safe_open(str(MODEL/idx[k]),framework="pt",device="cpu") as f: return f.get_tensor(k)

def main():
    idx=json.load(open(MODEL/"model.safetensors.index.json"))["weight_map"]
    G=get_tensor(idx,f"model.language_model.layers.{L}.mlp.experts.gate_up_proj")[:,:INTER].reshape(NK,HIDDEN).to("cuda",torch.float32)
    Xmm=np.load(LAYERS/f"layer_{L:02d}.npy",mmap_mode="r").reshape(N_ALL,HIDDEN)
    rng=np.random.default_rng(0)
    tok=rng.permutation(N_ALL)[:N]
    X=np.ascontiguousarray(Xmm[tok]).astype(np.float32)
    Xt=torch.from_numpy(X).to("cuda",torch.float32)
    keep=[]; maxes=[]
    with torch.inference_mode():
        for st in range(0,NK,8192):
            en=min(st+8192,NK)
            Y=F.linear(Xt,G[st:en])  # (N, chunk)
            mx=Y.max(dim=0).values
            sel=(mx>THRESH).nonzero().flatten()
            keep.append(sel.cpu()+st); maxes.append(mx[sel].cpu())
    keep=torch.cat(keep); maxes=torch.cat(maxes)
    gw=G[keep].cpu().numpy().astype(np.float32)
    OUT.mkdir(parents=True,exist_ok=True)
    np.save(OUT/"x.npy",X)
    np.save(OUT/"gate_w.npy",gw)
    np.save(OUT/"gate_idx.npy",keep.numpy().astype(np.int32))
    meta={"layer":L,"n_x":N,"token_idx":tok.astype(int).tolist(),"threshold":THRESH,
          "n_gate":int(len(keep)),"max_y_stats":{"min":float(maxes.min()),"median":float(maxes.median()),"max":float(maxes.max())}}
    (OUT/"meta.json").write_text(json.dumps(meta,indent=2))
    print("saved",OUT,"x",X.shape,"gate_w",gw.shape,"threshold",THRESH,
          "max_y min/med/max",meta["max_y_stats"])

if __name__=="__main__": main()
