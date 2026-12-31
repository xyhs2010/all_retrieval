"""Build clean fixed-length token arrays for train/val from a raw-text manifest.

Manifest format (JSON list, or {"sources": [...]}):
  [
    {"path": "/path/train.parquet", "text_field": "text", "split": "train",
     "domain": "wiki_en", "join_rows": true},
    {"path": "/path/books.jsonl", "text_field": "text", "split": "auto",
     "domain": "books_en"},
    {"path": "/path/val.txt", "split": "val", "domain": "news_zh"}
  ]

- parquet: reads `text_field` column; jsonl: per-line field; txt: paragraphs
  separated by blank lines.
- `split` can be "train", "val", or "auto" (row/document hash split with --val-frac).
  Use official split files or "auto"; never point at benchmark test files.
- `join_rows: true` concatenates all rows in the file into one stream (useful for
  WikiText-style line-based official split files such as train/validation).
- Every document/chunk is checked against benchmark test texts via token n-gram
  hash overlap (default 13-gram), plus exact-text dedup. Contaminated/duplicate
  items are dropped and counted in audit.json.
- Outputs: tokens_train.npy, tokens_val.npy (int32 [n, seq_len]), audit.json.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path("/root/all_retrieval")
DATA = ROOT / "data"
DEFAULT_TOKENIZER = DATA / "model/Qwen3.5-35B-A3B/tokenizer.json"
DEFAULT_BENCH_DIR = DATA / "bench"


def load_manifest(path):
    m = json.load(open(path))
    if isinstance(m, dict):
        m = m.get("sources", [])
    if not isinstance(m, list) or not m:
        raise ValueError("manifest must be a non-empty list or {'sources': [...]}")
    return m


def iter_docs(entry):
    p = Path(entry["path"])
    field = entry.get("text_field", "text")
    join_rows = bool(entry.get("join_rows", False))
    suf = p.suffix.lower()
    if suf == ".parquet":
        vals = pq.read_table(p).column(field).to_pylist()
    elif suf in (".jsonl", ".ndjson"):
        vals = []
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                v = obj.get(field, "")
                vals.append(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
    else:
        text = p.read_text(errors="ignore")
        vals = [x.strip() for x in re.split(r"\n\s*\n", text) if x.strip()]
    if join_rows:
        yield "".join(vals)
    else:
        for v in vals:
            if v:
                yield v


def bench_sequences(bench_dir):
    """Yield benchmark test text sequences (used only to build contamination hashes)."""
    p = bench_dir / "wikitext103_test.parquet"
    if p.exists():
        yield "".join(pq.read_table(p).column("text").to_pylist())
    p = bench_dir / "lambada_test.jsonl"
    if p.exists():
        with open(p) as f:
            for line in f:
                yield json.loads(line).get("text", "")
    p = bench_dir / "piqa_valid.jsonl"
    if p.exists():
        with open(p) as f:
            for line in f:
                it = json.loads(line)
                yield f"Question: {it.get('goal', '')}\nAnswer: {it.get('sol1', '')}"
                yield f"Question: {it.get('goal', '')}\nAnswer: {it.get('sol2', '')}"


def shingle_hashes(ids, coef):
    ng = len(coef)
    if len(ids) < ng:
        return np.empty(0, dtype=np.uint64)
    arr = np.asarray(ids, dtype=np.uint64)
    view = np.lib.stride_tricks.sliding_window_view(arr, ng)
    with np.errstate(over="ignore"):
        return (view * coef).sum(axis=1, dtype=np.uint64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--bench-dir", type=Path, default=DEFAULT_BENCH_DIR)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--contam-ngram", type=int, default=13)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--min-chars", type=int, default=50)
    args = ap.parse_args()
    t0 = time.time()
    entries = load_manifest(args.manifest)
    tok = Tokenizer.from_file(str(args.tokenizer))
    coef = np.random.default_rng(13).integers(1, 2**63, size=args.contam_ngram, dtype=np.uint64)

    bench = set()
    n_bench_seq = 0
    for text in bench_sequences(args.bench_dir):
        if not text:
            continue
        n_bench_seq += 1
        ids = tok.encode(text, add_special_tokens=False).ids
        for h in shingle_hashes(ids, coef):
            bench.add(int(h))
    bench_sorted = np.sort(np.fromiter(bench, dtype=np.uint64, count=len(bench)))

    def contaminated(ids):
        if len(bench_sorted) == 0 or len(ids) < args.contam_ngram:
            return False
        h = shingle_hashes(ids, coef)
        pos = np.searchsorted(bench_sorted, h)
        pos_c = np.minimum(pos, len(bench_sorted) - 1)
        return bool(((pos < len(bench_sorted)) & (bench_sorted[pos_c] == h)).any())

    # token buffers: (split, domain) -> list of token arrays (docs or clean chunks)
    buffers = {}
    seen_text = set()
    seen_chunk = set()
    source_stats = []
    dropped_dup = dropped_contam = dropped_short = 0

    for entry in entries:
        p = Path(entry["path"])
        domain = entry.get("domain", p.stem)
        split_cfg = entry.get("split", "auto")
        join_rows = bool(entry.get("join_rows", False))
        if join_rows and split_cfg not in ("train", "val"):
            raise ValueError(f"{p}: join_rows requires explicit split train/val")
        docs = 0
        kept = 0
        for text in iter_docs(entry):
            docs += 1
            norm = re.sub(r"\s+", " ", text).strip()
            if len(norm) < args.min_chars:
                dropped_short += 1
                continue
            if join_rows:
                split = split_cfg
            elif split_cfg in ("train", "val"):
                split = split_cfg
            else:
                h = hashlib.md5((norm + str(args.seed)).encode()).digest()
                u = int.from_bytes(h[:4], "big") / 2**32
                split = "val" if u < args.val_frac else "train"
            th = hashlib.md5(norm.encode()).hexdigest()
            if th in seen_text:
                dropped_dup += 1
                continue
            ids = tok.encode(text, add_special_tokens=False).ids
            if len(ids) < args.contam_ngram:
                dropped_short += 1
                continue
            if not join_rows:
                # document-level contamination check before concatenation
                if contaminated(ids):
                    dropped_contam += 1
                    continue
                seen_text.add(th)
                buffers.setdefault((split, domain), []).append(np.asarray(ids, dtype=np.int32))
                kept += 1
            else:
                # server-side exact doc check is too coarse for line-based files;
                # check each chunk below
                seen_text.add(th)
                step = args.seq_len
                for st in range(0, len(ids) - step + 1, step):
                    chunk = np.asarray(ids[st:st + step], dtype=np.int32)
                    chash = hashlib.md5(chunk.tobytes()).hexdigest()
                    if chash in seen_chunk:
                        dropped_dup += 1
                        continue
                    if contaminated(chunk):
                        dropped_contam += 1
                        continue
                    seen_chunk.add(chash)
                    buffers.setdefault((split, domain), []).append(chunk)
                    kept += 1
        source_stats.append({"path": str(p), "domain": domain, "split": split_cfg,
                             "docs_or_rows": docs, "kept": kept})
        print(f"source {p.name} domain={domain} docs={docs} kept={kept} "
              f"t={time.time()-t0:.1f}s", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    audit = {
        "manifest": str(args.manifest),
        "tokenizer": str(args.tokenizer),
        "seq_len": args.seq_len,
        "contam_ngram": args.contam_ngram,
        "bench_ngrams": len(bench_sorted),
        "bench_sequences": n_bench_seq,
        "seed": args.seed,
        "val_frac": args.val_frac,
        "dropped": {"short": dropped_short, "dup": dropped_dup, "contaminated": dropped_contam},
        "sources": source_stats,
        "splits": {},
    }
    for split in ("train", "val"):
        parts = []
        spans = []
        n = 0
        for (sp, domain) in sorted(k for k in buffers if k[0] == split):
            arrs = buffers[(sp, domain)]
            flat = np.concatenate(arrs) if arrs else np.empty(0, dtype=np.int32)
            m = len(flat) // args.seq_len
            if m == 0:
                continue
            parts.append(flat[:m * args.seq_len].reshape(m, args.seq_len))
            spans.append({"domain": domain, "start": n, "end": n + m})
            n += m
        arr = np.concatenate(parts, 0) if parts else np.empty((0, args.seq_len), dtype=np.int32)
        out = args.out_dir / f"tokens_{split}.npy"
        np.save(out, arr)
        audit["splits"][split] = {"file": str(out), "samples": int(arr.shape[0]), "spans": spans}
        print(f"{split}: {arr.shape} -> {out}", flush=True)
    audit["time_s"] = round(time.time() - t0, 1)
    (args.out_dir / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in audit.items() if k != "sources"}, indent=2))


if __name__ == "__main__":
    main()
