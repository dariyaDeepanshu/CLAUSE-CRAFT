"""Core metric functions for the ClauseCraft eval harness. Every baseline is
scored with exactly these functions so numbers are comparable across
approaches -- see eval/harness.py for the runnable CLI that wires this up.

Span matching follows the CUAD paper's own convention: two spans "match" if
their token-level overlap (Jaccard over whitespace tokens) is >= MATCH_IOU,
not only on byte-exact equality, since two lawyers (or a model and the gold
label) rarely pick the identical start/end character for a real clause.
Exact-match is reported *separately* and is intentionally stricter.
"""
import json
import re
from dataclasses import dataclass, field

MATCH_IOU = 0.5


def _tokens(s: str) -> set:
    return set(re.findall(r"\w+", s.lower()))


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def span_iou(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    union = len(ta | tb)
    return inter / union if union else 0.0


def match_spans(pred_spans: list, gold_spans: list, iou_thresh: float = MATCH_IOU):
    """Greedy bipartite matching by IoU. Returns (n_matched, n_pred, n_gold)."""
    pred_spans = [p for p in pred_spans if p and p.strip()]
    gold_spans = [g for g in gold_spans if g and g.strip()]
    if not pred_spans and not gold_spans:
        return 0, 0, 0
    used_gold = set()
    matched = 0
    for p in pred_spans:
        best_j, best_iou = -1, 0.0
        for j, g in enumerate(gold_spans):
            if j in used_gold:
                continue
            iou = span_iou(p, g)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= iou_thresh:
            used_gold.add(best_j)
            matched += 1
    return matched, len(pred_spans), len(gold_spans)


@dataclass
class ClassAccumulator:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    n_cells_gold_absent: int = 0
    n_cells_pred_null_given_absent: int = 0  # null-recall numerator
    n_cells_gold_present: int = 0
    n_cells_exact_match: int = 0
    n_hallucinated_cells: int = 0  # predicted non-empty where gold is empty

    def precision(self):
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 1.0

    def recall(self):
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 1.0

    def f1(self):
        p, r = self.precision(), self.recall()
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def null_recall(self):
        if self.n_cells_gold_absent == 0:
            return None
        return self.n_cells_pred_null_given_absent / self.n_cells_gold_absent

    def exact_match_rate(self, n_total_cells):
        return self.n_cells_exact_match / n_total_cells if n_total_cells else 0.0

    def hallucination_rate(self):
        if self.n_cells_gold_absent == 0:
            return None
        return self.n_hallucinated_cells / self.n_cells_gold_absent


def score_document(pred: dict, gold: dict, per_class: dict):
    """pred, gold: {category_key: [span, ...]}. Mutates per_class accumulators
    (dict of key -> ClassAccumulator), and returns whether every cell in this
    doc was an exact match (for document-level exact-match-rate if wanted)."""
    for key in gold:
        acc = per_class.setdefault(key, ClassAccumulator())
        gold_spans = gold[key]
        pred_spans = pred.get(key, []) if isinstance(pred, dict) else []
        matched, n_pred, n_gold = match_spans(pred_spans, gold_spans)
        acc.tp += matched
        acc.fp += (n_pred - matched)
        acc.fn += (n_gold - matched)

        gold_is_absent = len(gold_spans) == 0
        pred_is_null = len(pred_spans) == 0
        if gold_is_absent:
            acc.n_cells_gold_absent += 1
            if pred_is_null:
                acc.n_cells_pred_null_given_absent += 1
            else:
                acc.n_hallucinated_cells += 1
        else:
            acc.n_cells_gold_present += 1

        gold_norm = sorted(_normalize(s) for s in gold_spans)
        pred_norm = sorted(_normalize(s) for s in pred_spans)
        if gold_norm == pred_norm:
            acc.n_cells_exact_match += 1


def aggregate(per_class: dict):
    """-> dict with macro/micro F1, overall null-recall, hallucination-rate, exact-match%."""
    f1s = [acc.f1() for acc in per_class.values()]
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

    tp = sum(acc.tp for acc in per_class.values())
    fp = sum(acc.fp for acc in per_class.values())
    fn = sum(acc.fn for acc in per_class.values())
    micro_p = tp / (tp + fp) if (tp + fp) else 1.0
    micro_r = tp / (tp + fn) if (tp + fn) else 1.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0

    n_absent = sum(acc.n_cells_gold_absent for acc in per_class.values())
    n_null_correct = sum(acc.n_cells_pred_null_given_absent for acc in per_class.values())
    n_halluc = sum(acc.n_hallucinated_cells for acc in per_class.values())
    n_exact = sum(acc.n_cells_exact_match for acc in per_class.values())
    n_total_cells = sum(acc.n_cells_gold_absent + acc.n_cells_gold_present for acc in per_class.values())

    return {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "null_recall": n_null_correct / n_absent if n_absent else None,
        "hallucination_rate": n_halluc / n_absent if n_absent else None,
        "exact_match_pct": n_exact / n_total_cells if n_total_cells else 0.0,
        "n_categories": len(per_class),
        "per_class_f1": {k: acc.f1() for k, acc in per_class.items()},
    }


def validate_schema(obj, expected_keys: set) -> bool:
    if not isinstance(obj, dict):
        return False
    if set(obj.keys()) != expected_keys:
        return False
    for v in obj.values():
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            return False
    return True


def try_parse_json(raw: str):
    """Best-effort JSON extraction from raw model output (handles markdown
    fences and leading/trailing chatter some models emit despite instructions)."""
    raw = raw.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
    if m:
        raw = m.group(1)
    else:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            raw = raw[start:end + 1]
    try:
        return json.loads(raw), True
    except (json.JSONDecodeError, ValueError):
        return None, False
