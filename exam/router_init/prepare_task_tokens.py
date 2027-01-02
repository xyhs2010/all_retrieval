"""Pack benchmark TRAIN splits (PIQA train minus first 1000 dev, HellaSwag train subset,
ARC-e/c train) into (N, 4096) tokens + weights (answer tokens 1, prompt/EOS/pad 0).
Formats match eval: PIQA/ARC "Question: q\nAnswer: a"; HellaSwag "label: ctx ending".
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

DATA = Path("/root/all_retrieval/data")
RAW = DATA / "raw_clean"
OUT = DATA / "router_init/task"
L, HS_N, SEED = 4096, 15000, 0
tok = Tokenizer.from_file(str(DATA / "model/Qwen3.5-35B-A3B/tokenizer.json"))
EOS = tok.token_to_id("<|endoftext|>")
rng = np.random.default_rng(SEED)

pairs = []  # (prompt, answer)
for it in pq.read_table(DATA / "bench/piqa_train.parquet").to_pylist()[1000:]:
    pairs.append((f"Question: {it['goal']}\nAnswer:", " " + it["sol1" if it["label"] == 0 else "sol2"]))
n_piqa = len(pairs)
for f in ("arc_easy_train.parquet", "arc_challenge_train.parquet"):
    for it in pq.read_table(RAW / f).to_pylist():
        lab = it["choices"]["label"]
        if it["answerKey"] in lab:
            pairs.append((f"Question: {it['question']}\nAnswer:",
                          " " + it["choices"]["text"][lab.index(it["answerKey"])]))
n_arc = len(pairs) - n_piqa
hs = pq.read_table(RAW / "hellaswag_train.parquet").to_pylist()
for i in rng.choice(len(hs), size=min(HS_N, len(hs)), replace=False):
    it = hs[int(i)]
    pairs.append((f"{it['activity_label']}: {it['ctx']}", " " + it["endings"][int(it["label"])]))
n_hs = len(pairs) - n_piqa - n_arc
rng.shuffle(pairs)

seqs, wts, cur_t, cur_w = [], [], [], []
for q, a in pairs:
    qi = tok.encode(q, add_special_tokens=False).ids
    ai = tok.encode(a, add_special_tokens=False).ids
    t = qi + ai + [EOS]
    w = [0.0] * len(qi) + [1.0] * len(ai) + [0.0]
    if len(cur_t) + len(t) > L:
        pad = L - len(cur_t)
        seqs.append(cur_t + [EOS] * pad)
        wts.append(cur_w + [0.0] * pad)
        cur_t, cur_w = [], []
    cur_t += t
    cur_w += w
OUT.mkdir(parents=True, exist_ok=True)
np.save(OUT / "tokens_train.npy", np.array(seqs, dtype=np.int32))
np.save(OUT / "weights_train.npy", np.array(wts, dtype=np.float16))
meta = {"piqa": n_piqa, "arc": n_arc, "hellaswag": n_hs, "seqs": len(seqs),
        "answer_tokens": int(np.array(wts).sum())}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print(meta)
