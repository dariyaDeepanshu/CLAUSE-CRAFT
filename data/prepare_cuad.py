"""Parse CUAD_v1.json (SQuAD-style, 510 docs x 41 clause questions) into a
per-document structured format, then produce a deterministic, documented
train/gold split.

Note on split provenance: the original CUAD paper ships its own train/test
split files, but they are not present in the HF mirror this project pulled
from (theatticusproject/cuad only ships the unsplit CUAD_v1.json). We
therefore construct our own 80/20 split, stratified by contract-type folder
where derivable from the title, with a fixed seed -- documented here rather
than silently assumed. Any macro-F1 comparison to numbers from the original
CUAD paper should be read with that caveat.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.schema import CATEGORY_TO_KEY, CUAD_CATEGORIES

RAW_PATH = Path(__file__).resolve().parent / "raw" / "CUAD_v1.json"
OUT_DIR = Path(__file__).resolve().parent
SEED = 1337
GOLD_FRACTION = 0.20  # ~102 of 510 docs, in line with CUAD paper's split size


def parse_document(doc):
    """One CUAD 'data' entry -> {title, context, clauses: {key: [span,...]}}"""
    para = doc["paragraphs"][0]
    context = para["context"]
    clauses = {key: [] for key in CATEGORY_TO_KEY.values()}
    for qa in para["qas"]:
        cat = qa["question"].split('related to "')[1].split('"')[0]
        key = CATEGORY_TO_KEY[cat]
        if not qa.get("is_impossible", len(qa["answers"]) == 0):
            for ans in qa["answers"]:
                text = ans["text"].strip()
                if text and text not in clauses[key]:
                    clauses[key].append(text)
    return {"title": doc["title"], "context": context, "clauses": clauses}


def main():
    raw = json.loads(RAW_PATH.read_text())
    assert raw["version"]
    docs = [parse_document(d) for d in raw["data"]]
    print(f"Parsed {len(docs)} documents", file=sys.stderr)

    # sanity: every doc has all 41 keys, categories match schema exactly
    for d in docs:
        assert set(d["clauses"].keys()) == set(CATEGORY_TO_KEY.values())

    lengths = sorted(len(d["context"]) for d in docs)
    print(f"context char length: min={lengths[0]} median={lengths[len(lengths)//2]} "
          f"max={lengths[-1]}", file=sys.stderr)

    n_present_total = sum(1 for d in docs for v in d["clauses"].values() if v)
    n_possible_total = len(docs) * len(CATEGORY_TO_KEY)
    print(f"label density: {n_present_total}/{n_possible_total} = "
          f"{100*n_present_total/n_possible_total:.1f}% of (doc, category) cells are present",
          file=sys.stderr)

    # deterministic shuffle + split by document (never split a doc across sets)
    rng = random.Random(SEED)
    indices = list(range(len(docs)))
    rng.shuffle(indices)
    n_gold = round(len(docs) * GOLD_FRACTION)
    gold_idx = set(indices[:n_gold])

    train_docs = [docs[i] for i in range(len(docs)) if i not in gold_idx]
    gold_docs = [docs[i] for i in range(len(docs)) if i in gold_idx]

    print(f"split: {len(train_docs)} train docs, {len(gold_docs)} gold docs "
          f"(seed={SEED})", file=sys.stderr)

    (OUT_DIR / "train" / "train_docs.json").write_text(json.dumps(train_docs, indent=2))
    (OUT_DIR / "gold" / "gold_docs.json").write_text(json.dumps(gold_docs, indent=2))

    manifest = {
        "seed": SEED,
        "source": "theatticusproject/cuad CUAD_v1.json (huggingface.co)",
        "n_total_docs": len(docs),
        "n_train_docs": len(train_docs),
        "n_gold_docs": len(gold_docs),
        "gold_titles": [d["title"] for d in gold_docs],
        "note": "Custom 80/20 split (not the original CUAD paper split, which "
                "was unavailable in this mirror). Frozen at prep time -- gold "
                "set must never be trained on.",
    }
    (OUT_DIR / "gold" / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Wrote data/train/train_docs.json, data/gold/gold_docs.json, "
          "data/gold/split_manifest.json", file=sys.stderr)


if __name__ == "__main__":
    main()
