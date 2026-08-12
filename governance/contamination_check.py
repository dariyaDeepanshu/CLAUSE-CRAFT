#!/usr/bin/env python3
"""N-gram overlap between train and gold set. If a contract (or a near-dupe of
one) leaked across the split, every downstream number is inflated. This
checks two things:
  1. Exact document-title collisions (should be zero by construction).
  2. High n-gram Jaccard overlap between any (train_doc, gold_doc) pair --
     catches near-duplicate contracts (same template, different party names)
     that a title-only check would miss.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

N = 8            # word n-gram size
JACCARD_FLAG_THRESHOLD = 0.3

ROOT = Path(__file__).resolve().parent.parent


def ngrams(text: str, n: int = N):
    words = text.lower().split()
    return set(tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1)))


def main():
    train_docs = json.loads((ROOT / "data" / "train" / "train_docs.json").read_text())
    gold_docs = json.loads((ROOT / "data" / "gold" / "gold_docs.json").read_text())

    train_titles = {d["title"] for d in train_docs}
    gold_titles = {d["title"] for d in gold_docs}
    title_overlap = train_titles & gold_titles
    print(f"Exact title collisions: {len(title_overlap)}")
    if title_overlap:
        print("  !! LEAK:", list(title_overlap)[:10])

    print(f"Computing {N}-gram sets for {len(train_docs)} train + {len(gold_docs)} gold docs...",
          file=sys.stderr)
    train_ngrams = [(d["title"], ngrams(d["context"])) for d in train_docs]
    gold_ngrams = [(d["title"], ngrams(d["context"])) for d in gold_docs]

    flagged = []
    for g_title, g_ng in gold_ngrams:
        if not g_ng:
            continue
        best_overlap, best_train_title = 0.0, None
        for t_title, t_ng in train_ngrams:
            if not t_ng:
                continue
            inter = len(g_ng & t_ng)
            union = len(g_ng | t_ng)
            jac = inter / union if union else 0.0
            if jac > best_overlap:
                best_overlap, best_train_title = jac, t_title
        if best_overlap >= JACCARD_FLAG_THRESHOLD:
            flagged.append((g_title, best_train_title, best_overlap))

    print(f"\nGold docs with >= {JACCARD_FLAG_THRESHOLD} {N}-gram Jaccard overlap to some train doc: "
          f"{len(flagged)}/{len(gold_docs)}")
    for g, t, j in sorted(flagged, key=lambda x: -x[2])[:20]:
        print(f"  {j:.2f}  gold={g[:60]!r}  <->  train={t[:60]!r}")

    report = {
        "n_gram_size": N,
        "jaccard_flag_threshold": JACCARD_FLAG_THRESHOLD,
        "n_title_collisions": len(title_overlap),
        "n_flagged_near_duplicates": len(flagged),
        "n_gold_docs": len(gold_docs),
        "flagged": [{"gold": g, "train": t, "jaccard": j} for g, t, j in flagged],
    }
    out = ROOT / "governance" / "contamination_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
