#!/usr/bin/env python3
"""Synthetic augmentation: generate contract-clause variants with a strong
local model, then PROGRAMMATICALLY VERIFY every synthetic label before it's
allowed into the training set (never trust an LLM's self-reported label).

Strategy per training chunk that contains >=1 present clause:
  1. Ask the model to rewrite the chunk's surrounding paragraph in a different
     style/phrasing (different company names, reordered clauses) while
     preserving the *legal meaning* of the target clause(s).
  2. Verification: the rewritten chunk must (a) parse as valid text, (b)
     still literally CONTAIN a paraphrase-preserving span for the clause --
     checked by requiring the model to also re-emit the exact verbatim span
     it used from ITS OWN rewritten text, and confirming that span is an
     exact substring of the rewritten text (rejects hallucinated citations).
  3. Rejected synthetic examples are logged, not silently dropped, so the
     rejection rate itself is a reportable number (see report_synthetic_lift.py).
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.prompts import build_messages
from data.schema import CATEGORY_TO_KEY, KEY_TO_CATEGORY
from eval.metrics import try_parse_json

ROOT = Path(__file__).resolve().parent.parent

GEN_SYSTEM = (
    "You rewrite excerpts of commercial contracts to vary the wording, party "
    "names, and sentence structure, WITHOUT changing the legal substance. You "
    "will be given an excerpt and a specific clause type present in it. "
    "Respond with ONLY a JSON object: "
    '{"rewritten_text": "...", "clause_span": "..."} '
    "where clause_span is copied VERBATIM from your own rewritten_text (not "
    "from the original) and is the specific substring expressing the clause."
)


def build_gen_prompt(chunk_text: str, category: str, original_span: str) -> list:
    user = (
        f"Original excerpt:\n\"\"\"\n{chunk_text[:2500]}\n\"\"\"\n\n"
        f"Clause type present: \"{category}\"\n"
        f"Original span for this clause: \"{original_span}\"\n\n"
        "Rewrite the excerpt with different party names, phrasing, and sentence "
        "order, but keep the same clause type expressed somewhere in the rewrite. "
        "Then output the JSON described in the system prompt."
    )
    return [{"role": "system", "content": GEN_SYSTEM}, {"role": "user", "content": user}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--n-samples", type=int, default=300)
    ap.add_argument("--quantization", default="awq")
    ap.add_argument("--gpu-mem-util", type=float, default=0.75)
    ap.add_argument("--out", default="data/synthetic/synthetic_pairs.jsonl")
    ap.add_argument("--rejected-out", default="data/synthetic/rejected.jsonl")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    rng = random.Random(42)
    src_rows = []
    with open(ROOT / "data/train/sft_pairs.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            present = [(k, v) for k, v in rec["target"].items() if v]
            if present:
                src_rows.append((rec, present))
    rng.shuffle(src_rows)
    src_rows = src_rows[:args.n_samples]

    llm = LLM(model=args.model_path, quantization=args.quantization,
              gpu_memory_utilization=args.gpu_mem_util, max_model_len=6144, dtype="auto")
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.8, top_p=0.9, max_tokens=1024)

    prompts, meta = [], []
    for rec, present in src_rows:
        key, spans = rng.choice(present)
        chunk_text = rec["messages"][-1]["content"]
        chunk_text = chunk_text.split('"""\n', 1)[1].rsplit('\n"""', 1)[0]
        cat = KEY_TO_CATEGORY[key]
        msgs = build_gen_prompt(chunk_text, cat, spans[0])
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        meta.append({"key": key, "category": cat, "orig_doc": rec["doc_title"]})

    print(f"Generating {len(prompts)} synthetic variants...", file=sys.stderr)
    outputs = llm.generate(prompts, sp, use_tqdm=True)

    accepted, rejected = [], []
    for m, out in zip(meta, outputs):
        raw = out.outputs[0].text
        parsed, ok = try_parse_json(raw)
        if not ok or not isinstance(parsed, dict):
            rejected.append({**m, "reason": "not_valid_json", "raw": raw[:300]})
            continue
        rewritten = parsed.get("rewritten_text", "")
        span = parsed.get("clause_span", "")
        if not rewritten or not span:
            rejected.append({**m, "reason": "missing_field"})
            continue
        # PROGRAMMATIC VERIFICATION: span must be an exact substring of the
        # model's own rewritten text -- this is the check that stops
        # hallucinated synthetic labels from entering the training set.
        if span not in rewritten:
            rejected.append({**m, "reason": "span_not_in_rewritten_text", "span": span[:200]})
            continue
        if len(rewritten) < 50 or len(span) < 5:
            rejected.append({**m, "reason": "degenerate_output"})
            continue

        target = {k: [] for k in CATEGORY_TO_KEY.values()}
        target[m["key"]] = [span]
        accepted.append({
            "doc_title": f"SYNTHETIC::{m['orig_doc']}",
            "messages": build_messages(rewritten, rich=False),
            "target": target,
            "source_category": m["category"],
        })

    n_total = len(prompts)
    print(f"Synthetic generation: {len(accepted)}/{n_total} accepted "
          f"({100*len(accepted)/n_total:.1f}%), {len(rejected)} rejected "
          f"(reasons: {sorted({r['reason'] for r in rejected})})", file=sys.stderr)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for a in accepted:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    rej_path = ROOT / args.rejected_out
    with open(rej_path, "w") as f:
        for r in rejected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path} and {rej_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
