"""Shared driver used by every baseline/approach: chunk each gold doc the same
way training data was chunked, call a per-chunk `predict_fn(chunk_text) ->
(parsed_dict_or_None, schema_valid_bool, raw_output_str, n_in_tok, n_out_tok)`,
merge chunk predictions back to document level, time it, and write the
prediction JSON files the eval harness expects.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.chunking import chunk_document, merge_chunk_spans
from data.schema import CATEGORY_TO_KEY

GOLD_PATH = Path(__file__).resolve().parent.parent / "data" / "gold" / "gold_docs.json"
EMPTY = {k: [] for k in CATEGORY_TO_KEY.values()}


def slugify(title: str) -> str:
    import re
    return re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_")[:120]


def load_gold(limit: int = None):
    docs = json.loads(GOLD_PATH.read_text())
    if limit:
        docs = docs[:limit]
    return docs


def run_approach(approach: str, predict_fn, out_dir: Path, limit: int = None, verbose_every: int = 10):
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = load_gold(limit=limit)
    for i, doc in enumerate(docs):
        slug = slugify(doc["title"])
        chunks = chunk_document(doc["context"])
        per_chunk_spans = {}
        any_invalid = False
        raw_outputs = []
        t0 = time.time()
        n_in_total, n_out_total = 0, 0
        for ci, chunk in enumerate(chunks):
            parsed, valid, raw, n_in, n_out = predict_fn(chunk.text)
            n_in_total += n_in or 0
            n_out_total += n_out or 0
            raw_outputs.append(raw)
            if not valid or parsed is None:
                any_invalid = True
                parsed = {}
            per_chunk_spans.setdefault(ci, {})
            for key in CATEGORY_TO_KEY.values():
                vals = parsed.get(key, []) if isinstance(parsed, dict) else []
                if not isinstance(vals, list):
                    vals = []
                per_chunk_spans[ci][key] = [v for v in vals if isinstance(v, str)]
        elapsed = time.time() - t0

        merged = {}
        for key in CATEGORY_TO_KEY.values():
            per_chunk_for_key = {ci: per_chunk_spans[ci].get(key, []) for ci in per_chunk_spans}
            merged[key] = merge_chunk_spans(per_chunk_for_key)

        rec = {
            "prediction": merged,
            "schema_valid": not any_invalid,
            "latency_seconds": elapsed,
            "n_input_tokens": n_in_total,
            "n_output_tokens": n_out_total,
            "n_chunks": len(chunks),
        }
        (out_dir / f"{slug}.json").write_text(json.dumps(rec, ensure_ascii=False))

        if (i + 1) % verbose_every == 0 or (i + 1) == len(docs):
            print(f"[{approach}] {i+1}/{len(docs)} docs done", file=sys.stderr)


def run_approach_batched(approach: str, batch_predict_fn, out_dir: Path, limit: int = None):
    """Like run_approach, but collects every chunk from every doc into one flat
    list and calls batch_predict_fn(list[str]) -> list[(parsed, valid, raw, n_in, n_out)]
    exactly once, so a vLLM engine underneath can use continuous batching across
    the whole gold set instead of one blocking call per chunk."""
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = load_gold(limit=limit)

    flat_chunks = []          # list of chunk texts, in order
    doc_chunk_ranges = []      # (doc_idx, start, end) into flat_chunks
    for doc in docs:
        chunks = chunk_document(doc["context"])
        start = len(flat_chunks)
        flat_chunks.extend(c.text for c in chunks)
        doc_chunk_ranges.append((start, len(flat_chunks)))

    print(f"[{approach}] running {len(flat_chunks)} chunks across {len(docs)} docs "
          f"in one batched call...", file=sys.stderr)
    t0 = time.time()
    results = batch_predict_fn(flat_chunks)
    total_elapsed = time.time() - t0
    assert len(results) == len(flat_chunks)

    for doc, (start, end) in zip(docs, doc_chunk_ranges):
        slug = slugify(doc["title"])
        per_chunk_spans = {}
        any_invalid = False
        n_in_total, n_out_total = 0, 0
        doc_elapsed = 0.0
        for ci, idx in enumerate(range(start, end)):
            parsed, valid, raw, n_in, n_out, elapsed = results[idx]
            n_in_total += n_in or 0
            n_out_total += n_out or 0
            doc_elapsed += elapsed or 0.0
            if not valid or parsed is None:
                any_invalid = True
                parsed = {}
            per_chunk_spans.setdefault(ci, {})
            for key in CATEGORY_TO_KEY.values():
                vals = parsed.get(key, []) if isinstance(parsed, dict) else []
                if not isinstance(vals, list):
                    vals = []
                per_chunk_spans[ci][key] = [v for v in vals if isinstance(v, str)]

        merged = {}
        for key in CATEGORY_TO_KEY.values():
            per_chunk_for_key = {ci: per_chunk_spans[ci].get(key, []) for ci in per_chunk_spans}
            merged[key] = merge_chunk_spans(per_chunk_for_key)

        rec = {
            "prediction": merged,
            "schema_valid": not any_invalid,
            "latency_seconds": doc_elapsed,
            "n_input_tokens": n_in_total,
            "n_output_tokens": n_out_total,
            "n_chunks": end - start,
        }
        (out_dir / f"{slug}.json").write_text(json.dumps(rec, ensure_ascii=False))

    print(f"[{approach}] done: {len(docs)} docs, {len(flat_chunks)} chunks, "
          f"{total_elapsed:.1f}s wall clock total", file=sys.stderr)
