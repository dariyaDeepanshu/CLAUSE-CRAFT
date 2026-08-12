#!/usr/bin/env python3
"""Inter-annotator-agreement proxy on a 30-doc sample of the gold set.

Honesty note up front: the original project spec calls for relabeling 30
gold docs yourself and measuring human-vs-human agreement to establish a
label-noise ceiling. This session has no second human annotator available.
As an honest substitute, we use the frontier-proxy LLM's zero-shot
predictions (frontier_proxy_zeroshot, already run through the standard
pipeline) as a second "annotator" and measure its agreement with CUAD's
expert labels. This is an LLM-vs-expert agreement proxy, NOT a human-human
IAA ceiling -- it will typically UNDERSTATE the true ceiling (an LLM makes
different, and probably more, errors than a second trained lawyer would),
so any macro-F1 that approaches or exceeds this number should be read with
that caveat, not treated as "at the label-noise ceiling." Documented
prominently in the model card.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.metrics import score_document, aggregate
from eval.predict_common import slugify

ROOT = Path(__file__).resolve().parent.parent
GOLD_PATH = ROOT / "data" / "gold" / "gold_docs.json"
N_SAMPLE = 30
SEED = 2024


def main():
    docs = json.loads(GOLD_PATH.read_text())
    # NOTE: deliberately the *first* N_SAMPLE docs in gold_docs.json order, not
    # a random sample -- this must line up with whatever prefix of the gold
    # set baselines/llm_baseline.py --limit N has actually predicted (it uses
    # the same docs[:limit] slicing). Once frontier_proxy_zeroshot covers the
    # full 102-doc gold set this is equivalent to a fixed reproducible sample.
    sample = docs[:N_SAMPLE]

    pred_dir = ROOT / "predictions" / "frontier_proxy_zeroshot"
    per_class = {}
    n_scored, n_missing = 0, 0
    for doc in sample:
        slug = slugify(doc["title"])
        pred_path = pred_dir / f"{slug}.json"
        if not pred_path.exists():
            n_missing += 1
            continue
        rec = json.loads(pred_path.read_text())
        score_document(rec["prediction"], doc["clauses"], per_class)
        n_scored += 1

    if n_scored == 0:
        print("No predictions found for the 30-doc IAA sample yet -- run "
              "baselines/llm_baseline.py --approach frontier_proxy_zeroshot first "
              "(needs to cover at least this sample).", file=sys.stderr)
        sys.exit(1)

    metrics = aggregate(per_class)
    print(f"IAA proxy (LLM-vs-expert agreement), n={n_scored}/{N_SAMPLE} docs "
          f"({n_missing} not yet predicted):")
    print(f"  macro_f1 (agreement)   = {metrics['macro_f1']:.3f}")
    print(f"  micro_f1               = {metrics['micro_f1']:.3f}")
    print(f"  exact_match_pct        = {metrics['exact_match_pct']:.3f}")
    print(f"  null_recall            = {metrics['null_recall']:.3f}")
    print(f"  hallucination_rate     = {metrics['hallucination_rate']:.3f}")
    print("\nInterpretation: this project's 'label-noise ceiling' proxy is "
          f"macro-F1={metrics['macro_f1']:.3f}. Any approach's macro-F1 reported "
          "at or above this number should be read as 'matches how much a strong "
          "LLM (not a second lawyer) agrees with the CUAD annotators' -- not as "
          "proof of a true ceiling.")

    out = ROOT / "eval" / "results" / "iaa_proxy.json"
    metrics["n_docs_sampled"] = N_SAMPLE
    metrics["n_docs_scored"] = n_scored
    metrics["seed"] = SEED
    metrics["method"] = "LLM-vs-expert proxy (frontier_proxy_zeroshot vs CUAD gold), NOT human-human IAA"
    out.write_text(json.dumps(metrics, indent=2))
    print(f"\nWrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
