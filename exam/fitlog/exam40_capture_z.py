"""Capture normal final hidden (after layer39) for a token file range."""
import argparse, time
from pathlib import Path
import numpy as np, torch
from transformers import Qwen3_5MoeForConditionalGeneration
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

ROOT=Path("/root/all_retrieval"); DATA=ROOT/"data"; MODEL=DATA/"model/Qwen3.5-35B-A3B"
HIDDEN,T=2048,4096

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--tokens",type=Path,default=DATA/"text/tokens_more128b.npy")
    ap.add_argument("--start",type=int,default=0)
    ap.add_argument("--end",type=int,default=128)
    ap.add_argument("--out",type=Path,default=DATA/"fitlog/exam40/z_more128b.npy")
    args=ap.parse_args()
    t0=time.time(); args.out.parent.mkdir(parents=True,exist_ok=True)
    model=Qwen3_5MoeForConditionalGeneration.from_pretrained(str(MODEL),dtype=torch.bfloat16,low_cpu_mem_usage=True,use_kernels=False)
    del model.model.visual
    model.config._experts_implementation="eager"; model.config.text_config._experts_implementation="eager"
    model.eval(); torch.set_grad_enabled(False)
    lm=model.model.language_model; lm.embed_tokens.to("cuda")
    tokens=np.load(args.tokens); ids=[torch.from_numpy(tokens[s].astype(np.int64)).unsqueeze(0).to("cuda") for s in range(args.start,args.end)]
    ns=args.end-args.start
    dummy=torch.zeros(1,T,HIDDEN,dtype=torch.bfloat16,device="cuda")
    full_pos=torch.arange(T,device="cuda").view(1,1,-1).expand(4,1,-1); text_pos=full_pos[0]
    pe=tuple(t.to("cuda") for t in lm.rotary_emb(dummy,full_pos[1:]))
    mk={"config":lm.config,"inputs_embeds":dummy,"attention_mask":None,"cache":None,"position_ids":text_pos}
    m_full=create_causal_mask(**mk); m_lin=create_recurrent_attention_mask(**mk)
    if m_full is not None: m_full=m_full.to("cuda")
    if m_lin is not None: m_lin=m_lin.to("cuda")
    arr=np.lib.format.open_memmap(args.out,mode="w+",dtype=np.float16,shape=(ns,T,HIDDEN))
    hidden=[lm.embed_tokens(x) for x in ids]
    for l in range(40):
        layer=lm.layers[l]; layer.to("cuda")
        mask=m_full if layer.block_type=="full_attention" else m_lin
        for s in range(ns):
            hidden[s]=layer(hidden[s],position_embeddings=pe,attention_mask=mask,position_ids=text_pos,cache=None,use_cache=False)
            if l==39: arr[s]=hidden[s][0].to(torch.float16).cpu().numpy()
        layer.to("cpu"); del layer; torch.cuda.empty_cache()
        print(f"layer {l:02d} done total={time.time()-t0:.1f}s",flush=True)
    arr.flush(); print(f"ALL DONE {time.time()-t0:.1f}s",flush=True)

if __name__=="__main__": main()
