"""Convert data/train/train_docs.json into instruction->JSON SFT pairs.

For every document: chunk it (data/chunking.py), and for every chunk build the
target JSON by checking, for each of the 41 categories, which of that
document's gold spans are verbatim substrings of this chunk. This naturally
produces hard negatives for free: any chunk that contains no spans for a
given category has value [] for that key -- the model sees far more "absent"
examples than "present" ones (consistent with the 32% label density measured
in prepare_cuad.py), which is exactly what teaches it to emit null instead of
hallucinating.

We additionally tag each example with `n_present` so training/config code can
upsample present-heavy examples if class imbalance turns out to hurt rare
categories (see eval/report macro-F1 by class).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.chunking import chunk_document
from data.prompts import build_messages
from data.schema import CATEGORY_TO_KEY

TRAIN_DOCS = Path(__file__).resolve().parent / "train" / "train_docs.json"
OUT_PATH = Path(__file__).resolve().parent / "train" / "sft_pairs.jsonl"


def spans_in_chunk(clauses: dict, chunk_text: str) -> dict:
    target = {}
    for key, spans in clauses.items():
        target[key] = [s for s in spans if s in chunk_text]
    return target


def build_pairs(docs, rich_fraction_seed=None):
    pairs = []
    for doc in docs:
        chunks = chunk_document(doc["context"])
        for ci, chunk in enumerate(chunks):
            target = spans_in_chunk(doc["clauses"], chunk.text)
            n_present = sum(1 for v in target.values() if v)
            messages = build_messages(chunk.text, rich=False)
            pairs.append({
                "doc_title": doc["title"],
                "chunk_idx": ci,
                "n_chunks": len(chunks),
                "messages": messages,
                "target": target,
                "n_present": n_present,
            })
    return pairs


def main():
    docs = json.loads(TRAIN_DOCS.read_text())
    pairs = build_pairs(docs)
    n_with_signal = sum(1 for p in pairs if p["n_present"] > 0)
    n_empty = len(pairs) - n_with_signal
    print(f"{len(docs)} docs -> {len(pairs)} chunk-level instruction pairs "
          f"({n_with_signal} with >=1 present clause, {n_empty} pure hard-negatives, "
          f"{100*n_empty/len(pairs):.1f}% empty)", file=sys.stderr)

    with open(OUT_PATH, "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Wrote {OUT_PATH}", file=sys.stderr)


if __name__ == "__main__":
    main()
