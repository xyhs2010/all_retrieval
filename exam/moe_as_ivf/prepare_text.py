"""Build 32 x 4096-token samples from Wikitext-103 test."""
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
SEQ_LEN, N_SAMPLES, SEED = 4096, 32, 42

rows = pq.read_table(DATA / "raw/wikitext_test.parquet")["text"].to_pylist()
text = "".join(rows)
tok = Tokenizer.from_file(str(DATA / "model/Qwen3.5-35B-A3B/tokenizer.json"))
ids = tok.encode(text, add_special_tokens=False).ids
n_chunks = len(ids) // SEQ_LEN
print(f"tokens={len(ids)} chunks={n_chunks}")
assert n_chunks >= N_SAMPLES

chosen = sorted(random.Random(SEED).sample(range(n_chunks), N_SAMPLES))
out = DATA / "text"
out.mkdir(parents=True, exist_ok=True)
tokens = np.stack([ids[c * SEQ_LEN:(c + 1) * SEQ_LEN] for c in chosen]).astype(np.int32)
np.save(out / "tokens.npy", tokens)
for i in range(N_SAMPLES):
    (out / f"sample_{i:02d}.txt").write_text(tok.decode(tokens[i].tolist()))
print("saved", tokens.shape, out)
