"""Build clean document-aware token arrays + loss weights for train/val.

Manifest format (JSON list, or {"sources": [...]}):
  [
    {"path": "/path/train.parquet", "text_field": "text", "split": "train",
     "domain": "wiki_en", "max_chars": 16000000},
    {"path": "/path/wiki_all.parquet", "text_field": "text", "split": "val",
     "join_rows": true, "domain": "wikitext_en"},
    {"path": "/path/arc_train.parquet", "format": "arc", "split": "auto",
     "domain": "qa_choice_en", "prompt_weight": 0.1, "answer_weight": 1.0}
  ]

- parquet: reads `text_field`; jsonl: per-line field; txt: blank-line paragraphs.
- split: "train", "val", or "auto" (doc hash split with per-entry val_frac or
  global --val-frac). join_rows requires explicit train/val.
- max_chars caps how much text is consumed per source.
- format="arc" / "hellaswag": converts QA/choice examples to
  "Question/Context: ...\\nAnswer: <gold>" with lower weight on prompt tokens.
- Short docs are packed complete into seq_len slots with EOS separators and
  zero-weight padding; long docs are split into full seq_len chunks.
- Drops exact duplicates, near-duplicates (MinHash LSH on token 13-grams), and
  docs/chunks sharing token n-grams with data/bench test sets.
- Outputs: tokens_{split}.npy int32 [n,L], weights_{split}.npy float16 [n,L],
  audit.json.
"""
import argparse
import ast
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
EOS_ID = 248044  # <|endoftext|> in Qwen3.5 tokenizer


def load_manifest(path):
    m = json.load(open(path))
    if isinstance(m, dict):
        m = m.get("sources", [])
    if not isinstance(m, list) or not m:
        raise ValueError("manifest must be a non-empty list or {'sources': [...]}")
    return m


def iter_docs(entry):
    """Yield (text, prompt, answer); prompt/answer are None for plain text."""
    p = Path(entry["path"])
    field = entry.get("text_field", "text")
    join_rows = bool(entry.get("join_rows", False))
    max_chars = entry.get("max_chars")
    fmt = entry.get("format")
    if fmt == "arc":
        for r in pq.read_table(p).to_pylist():
            choices = r["choices"]
            if isinstance(choices, str):
                choices = ast.literal_eval(choices)
            texts = choices.get("text", [])
            labels = choices.get("label", [])
            key = str(r.get("answerKey", ""))
            ans = texts[labels.index(key)] if key in labels else ""
            prompt = f"Question: {r.get('question', '')}\nAnswer:"
            yield prompt + " " + ans, prompt, " " + ans
        return
    if fmt == "hellaswag":
        for r in pq.read_table(p).to_pylist():
            endings = r.get("endings") or []
            try:
                ans = endings[int(r.get("label", 0))]
            except (ValueError, IndexError):
                continue
            prompt = f"Context: {r.get('ctx', '')}\nAnswer:"
            yield prompt + " " + ans, prompt, " " + ans
        return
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
        if not max_chars:
            yield "".join(vals), None, None
            return
        parts = []
        n = 0
        for v in vals:
            v = v or ""
            parts.append(v)
            n += len(v)
            if n >= max_chars:
                break
        yield "".join(parts), None, None
    else:
        for v in vals:
            if v:
                yield v, None, None


def bench_sequences(bench_dir):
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


def pack_docs(items, seq_len):
    """Pack short docs complete with EOS + zero-weight padding; split long docs."""
    out_t, out_w = [], []
    cur_t, cur_w = [], []

    def flush():
        if not cur_t:
            return
        t = np.array(cur_t, dtype=np.int32)
        w = np.array(cur_w, dtype=np.float16)
        n = len(t)
        if n < seq_len:
            t = np.concatenate([t, np.full(seq_len - n, EOS_ID, dtype=np.int32)])
            w = np.concatenate([w, np.zeros(seq_len - n, dtype=np.float16)])
        out_t.append(t)
        out_w.append(w)
        cur_t.clear()
        cur_w.clear()

    for ids, w in items:
        n = len(ids)
        if n >= seq_len:
            flush()
            for st in range(0, n - seq_len + 1, seq_len):
                out_t.append(ids[st:st + seq_len].astype(np.int32))
                out_w.append(w[st:st + seq_len].astype(np.float16))
            continue
        need = n + (1 if cur_t else 0)
        if len(cur_t) + need > seq_len:
            flush()
        if cur_t:
            cur_t.append(EOS_ID)
            cur_w.append(1.0)
        cur_t.extend(ids.tolist())
        cur_w.extend(w.tolist())
    flush()
    if not out_t:
        return (np.empty((0, seq_len), dtype=np.int32),
                np.empty((0, seq_len), dtype=np.float16))
    return np.stack(out_t), np.stack(out_w)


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
    ap.add_argument("--near-dup", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    t0 = time.time()
    entries = load_manifest(args.manifest)
    tok = Tokenizer.from_file(str(args.tokenizer))
    coef = np.random.default_rng(13).integers(1, 2**63, size=args.contam_ngram, dtype=np.uint64)
    salts = np.random.default_rng(7).integers(1, 2**63, size=16, dtype=np.uint64)

    bench = set()
    n_bench_seq = 0
    for text in bench_sequences(args.bench_dir):
        if not text:
            continue
        n_bench_seq += 1
        for h in shingle_hashes(tok.encode(text, add_special_tokens=False).ids, coef):
            bench.add(int(h))
    bench_sorted = np.sort(np.fromiter(bench, dtype=np.uint64, count=len(bench)))

    def contaminated(ids):
        if len(bench_sorted) == 0 or len(ids) < args.contam_ngram:
            return False
        h = shingle_hashes(ids, coef)
        pos = np.searchsorted(bench_sorted, h)
        pos_c = np.minimum(pos, len(bench_sorted) - 1)
        return bool(((pos < len(bench_sorted)) & (bench_sorted[pos_c] == h)).any())

    # buffers: (split, domain) -> list of (ids, weights) documents/streams
    buffers = {}
    seen_text = set()
    seen_chunk = set()
    seen_buckets = set()
    source_stats = []
    dropped = {"short": 0, "dup": 0, "contaminated": 0, "near_dup": 0}

    def near_dup(ids, weights):
        if not args.near_dup:
            return False
        valid = ids[np.asarray(weights) > 0] if weights is not None else ids
        if len(valid) < args.contam_ngram:
            return False
        hs = shingle_hashes(valid, coef)
        sig = [(hs ^ s).min() for s in salts]
        keys = []
        for b in range(0, 16, 2):
            keys.append((b, int(sig[b]), int(sig[b + 1])))
        hit = any(k in seen_buckets for k in keys)
        seen_buckets.update(keys)
        return hit

    for entry in entries:
        p = Path(entry["path"])
        domain = entry.get("domain", p.stem)
        split_cfg = entry.get("split", "auto")
        join_rows = bool(entry.get("join_rows", False))
        if join_rows and split_cfg not in ("train", "val"):
            raise ValueError(f"{p}: join_rows requires explicit split train/val")
        weight = float(entry.get("weight", 1.0))
        pw = float(entry.get("prompt_weight", 0.1))
        aw = float(entry.get("answer_weight", 1.0))
        docs = kept = entry_chars = 0
        max_chars = entry.get("max_chars")
        for text, prompt, answer in iter_docs(entry):
            if max_chars and entry_chars >= max_chars:
                break
            entry_chars += len(text)
            docs += 1
            norm = re.sub(r"\s+", " ", text).strip()
            if len(norm) < args.min_chars:
                dropped["short"] += 1
                continue
            if join_rows:
                split = split_cfg
            elif split_cfg in ("train", "val"):
                split = split_cfg
            else:
                h = hashlib.md5((norm + str(args.seed)).encode()).digest()
                u = int.from_bytes(h[:4], "big") / 2**32
                split = "val" if u < entry.get("val_frac", args.val_frac) else "train"
            th = hashlib.md5(norm.encode()).hexdigest()
            if th in seen_text:
                dropped["dup"] += 1
                continue
            ids = tok.encode(text, add_special_tokens=False).ids
            if len(ids) < args.contam_ngram:
                dropped["short"] += 1
                continue
            if answer is not None:
                pids = tok.encode(prompt, add_special_tokens=False).ids
                k = 0
                for a, b in zip(ids, pids):
                    if a != b:
                        break
                    k += 1
                w = np.full(len(ids), pw, dtype=np.float32)
                w[k:] = aw
            else:
                w = np.full(len(ids), weight, dtype=np.float32)
            if not join_rows:
                if contaminated(ids):
                    dropped["contaminated"] += 1
                    continue
                seen_text.add(th)
                if near_dup(np.asarray(ids, dtype=np.int32), w):
                    dropped["near_dup"] += 1
                    continue
                buffers.setdefault((split, domain), []).append(
                    (np.asarray(ids, dtype=np.int32), w))
                kept += 1
            else:
                seen_text.add(th)
                step = args.seq_len
                for st in range(0, len(ids) - step + 1, step):
                    chunk = np.asarray(ids[st:st + step], dtype=np.int32)
                    cw = np.full(step, weight, dtype=np.float32)
                    chash = hashlib.md5(chunk.tobytes()).hexdigest()
                    if chash in seen_chunk:
                        dropped["dup"] += 1
                        continue
                    if contaminated(chunk):
                        dropped["contaminated"] += 1
                        continue
                    if near_dup(chunk, cw):
                        dropped["near_dup"] += 1
                        continue
                    seen_chunk.add(chash)
                    buffers.setdefault((split, domain), []).append((chunk, cw))
                    kept += 1
        source_stats.append({"path": str(p), "domain": domain, "split": split_cfg,
                             "docs_or_rows": docs, "kept": kept})
        print(f"source {p.name} domain={domain} docs={docs} kept={kept} "
              f"t={time.time()-t0:.1f}s", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    audit = {
        "manifest": str(args.manifest), "tokenizer": str(args.tokenizer),
        "seq_len": args.seq_len, "contam_ngram": args.contam_ngram,
        "bench_ngrams": len(bench_sorted), "bench_sequences": n_bench_seq,
        "seed": args.seed, "val_frac": args.val_frac, "near_dup": args.near_dup,
        "dropped": dropped, "sources": source_stats, "splits": {},
    }
    for split in ("train", "val"):
        parts, spans, n = [], [], 0
        for (sp, domain) in sorted(k for k in buffers if k[0] == split):
            items = buffers[(sp, domain)]
            tarr, warr = pack_docs(items, args.seq_len)
            if len(tarr) == 0:
                continue
            parts.append((tarr, warr))
            spans.append({"domain": domain, "start": n, "end": n + len(tarr)})
            n += len(tarr)
        if parts:
            arr = np.concatenate([x[0] for x in parts], 0)
            wts = np.concatenate([x[1] for x in parts], 0)
        else:
            arr = np.empty((0, args.seq_len), dtype=np.int32)
            wts = np.empty((0, args.seq_len), dtype=np.float16)
        tok_out = args.out_dir / f"tokens_{split}.npy"
        w_out = args.out_dir / f"weights_{split}.npy"
        np.save(tok_out, arr)
        np.save(w_out, wts)
        audit["splits"][split] = {"file": str(tok_out), "weights": str(w_out),
                                  "samples": int(arr.shape[0]), "spans": spans}
        print(f"{split}: {arr.shape} weights mean={float(wts.mean()):.3f} -> {tok_out}",
              flush=True)
    audit["time_s"] = round(time.time() - t0, 1)
    (args.out_dir / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in audit.items() if k != "sources"}, indent=2))


if __name__ == "__main__":
    main()
