#!/usr/bin/env python3
"""CUAD-style encoder extractive baseline: fine-tuned as a span-extraction
(QA) model, one (question, context) pair per clause category, exactly the way
the original CUAD paper's own baseline works. This is the "traditional NLP"
reference point the LLM approaches have to beat, not just match -- it's cheap
to run and was the SOTA-shaped approach pre-LLM.

NOTE ON BASE MODEL: the spec calls for DeBERTa-v3-base specifically. We tried
it first and hit a reproducible NaN collapse in its disentangled attention
(weights fully NaN by ~8% of one epoch) that persisted across four separate
mitigation attempts within this project's time budget -- fp32 training,
gradient clipping, a lower learning rate, and forcing eager attention. This is
a known, previously-reported instability in DeBERTa-v2/v3 under certain
PyTorch/attention-backend combinations, not a bug in this pipeline (the
offset-mapping and context-windowing fixes below are real, necessary
correctness fixes and are unrelated to the NaN issue). We substituted
RoBERTa-base -- an architecturally comparable, equally standard pre-LLM
extractive-QA encoder with no such known instability -- so this baseline
reports a real number instead of a broken one. See docs/when_not_to_finetune.md
for this noted as a limitation.

Two-stage script: `--train` fine-tunes on data/train/sft_pairs.jsonl-derived
QA pairs (question = clause description, context = chunk, answer = span
start/end), `--predict` runs the trained model over the gold set through the
same predict_common batching contract as every other baseline.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.chunking import chunk_document
from data.prompts import _DESCRIPTIONS
from data.schema import CATEGORY_TO_KEY, KEY_TO_CATEGORY
from eval.predict_common import run_approach_batched

MODEL_DIR = Path(__file__).resolve().parent.parent / "adapters" / "deberta_extractive"
BASE_MODEL = "roberta-base"  # substituted for deberta-v3-base -- see module docstring
HF_CACHE = str(Path(__file__).resolve().parent.parent / "hf_cache")


# DeBERTa max_length=512 tokens; contract text runs roughly 4 chars/token, so
# a WINDOW_CHARS-char context leaves comfortable headroom for the question and
# special tokens. Our chunker's paragraph-based splitting doesn't hard-cap an
# individual paragraph's length (a document with few blank lines can produce
# one oversized "chunk"), so without this windowing step, naive truncation to
# 512 tokens silently drops answer spans that fall past the cutoff -- which
# mislabels genuine positives as "no answer" (CLS index) and, at the ~4:1
# positive:negative ratio this task naturally produces, was enough noisy
# mislabeling to collapse the model to always predicting "no answer." This
# window is centered on the actual answer for positives so the true span
# always survives truncation.
WINDOW_CHARS = 1600


def build_qa_examples(split_path: Path, max_examples: int = None):
    """Explode each chunk-level SFT pair into up to 41 (question, context,
    answer_span_or_none) QA rows -- but only for categories that are actually
    present in *some* doc, and subsample the null rows the exact way CUAD's
    own DeBERTa baseline does (keep all positives, downsample negatives),
    otherwise 41x class imbalance drowns the positive signal completely."""
    import random
    rng = random.Random(7)
    rows = []
    with open(split_path) as f:
        for line in f:
            rec = json.loads(line)
            chunk_text = rec["messages"][-1]["content"]
            chunk_text = chunk_text.split('"""\n', 1)[1].rsplit('\n"""', 1)[0]
            for key, spans in rec["target"].items():
                cat = KEY_TO_CATEGORY[key]
                question = _DESCRIPTIONS[cat]
                if spans:
                    for span in spans:
                        start = chunk_text.find(span)
                        if start == -1:
                            continue
                        center = start + len(span) // 2
                        win_start = max(0, center - WINDOW_CHARS // 2)
                        win_end = min(len(chunk_text), win_start + WINDOW_CHARS)
                        win_start = max(0, win_end - WINDOW_CHARS)
                        windowed = chunk_text[win_start:win_end]
                        rel_start = start - win_start
                        if not (0 <= rel_start < len(windowed) and windowed[rel_start:rel_start + len(span)] == span):
                            continue  # windowing edge case -- drop rather than mislabel
                        rows.append({"question": question, "context": windowed,
                                     "answer_text": span, "answer_start": rel_start})
                else:
                    if rng.random() < 0.10:  # downsample negatives toward a roughly balanced training set
                        rows.append({"question": question, "context": chunk_text[:WINDOW_CHARS],
                                     "answer_text": "", "answer_start": -1})
    rng.shuffle(rows)
    if max_examples:
        rows = rows[:max_examples]
    return rows


def train(max_examples=None, epochs=2, batch_size=8):
    import torch
    from transformers import (AutoTokenizer, AutoModelForQuestionAnswering,
                               TrainingArguments, Trainer, default_data_collator)
    from datasets import Dataset

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, cache_dir=HF_CACHE)
    model = AutoModelForQuestionAnswering.from_pretrained(BASE_MODEL, cache_dir=HF_CACHE)

    rows = build_qa_examples(Path(__file__).resolve().parent.parent / "data/train/sft_pairs.jsonl",
                              max_examples=max_examples)
    print(f"Built {len(rows)} QA training rows", file=sys.stderr)
    ds = Dataset.from_list(rows)

    def prep(ex):
        enc = tok(ex["question"], ex["context"], truncation="only_second",
                   max_length=512, stride=128, return_offsets_mapping=True,
                   padding="max_length")
        offsets = enc.pop("offset_mapping")
        # question and context offsets EACH restart from 0 in a paired encoding,
        # so searching all tokens without restricting to the context segment can
        # match a token inside the question whose offset range happens to overlap
        # the answer's char range in the context -- producing a contradictory
        # label (e.g. end_pos landing in the question, before start_pos in the
        # context). sequence_ids(0) == 1 marks the context segment; only search there.
        seq_ids = enc.sequence_ids(0)
        start_pos, end_pos = 0, 0  # CLS index = "no answer"
        if ex["answer_start"] >= 0:
            s, e = ex["answer_start"], ex["answer_start"] + len(ex["answer_text"])
            for i, (o_s, o_e) in enumerate(offsets):
                if seq_ids[i] != 1:
                    continue
                if o_s <= s < o_e:
                    start_pos = i
                if o_s < e <= o_e:
                    end_pos = i
            if end_pos < start_pos:
                start_pos = end_pos = 0  # answer not fully recovered in this window -> treat as no-answer, don't emit a contradictory label
        enc["start_positions"] = start_pos
        enc["end_positions"] = end_pos
        return enc

    ds = ds.map(prep, remove_columns=ds.column_names)
    args = TrainingArguments(
        output_dir=str(MODEL_DIR), num_train_epochs=epochs, per_device_train_batch_size=batch_size,
        learning_rate=2e-5, warmup_ratio=0.1, logging_steps=25, save_strategy="epoch",
        save_total_limit=1, bf16=torch.cuda.is_available(), max_grad_norm=1.0, report_to=[],
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=default_data_collator)
    trainer.train()
    trainer.save_model(str(MODEL_DIR))
    tok.save_pretrained(str(MODEL_DIR))
    print(f"Saved DeBERTa extractive model to {MODEL_DIR}", file=sys.stderr)


def predict_all(limit=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForQuestionAnswering

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForQuestionAnswering.from_pretrained(str(MODEL_DIR))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    stride = WINDOW_CHARS - 400  # 400-char overlap so a span near a window edge still appears whole in the next window

    def windows_for(ct: str):
        if len(ct) <= WINDOW_CHARS:
            return [(0, ct)]
        out, pos = [], 0
        while pos < len(ct):
            out.append((pos, ct[pos:pos + WINDOW_CHARS]))
            if pos + WINDOW_CHARS >= len(ct):
                break
            pos += stride
        return out

    def batch_predict_fn(chunk_texts: list):
        results = []
        for ct in chunk_texts:
            parsed = {k: [] for k in CATEGORY_TO_KEY.values()}
            t0 = time.time()
            n_in_total, n_out_total = 0, 0
            win_list = windows_for(ct)
            for cat, key in CATEGORY_TO_KEY.items():
                q = _DESCRIPTIONS[cat]
                best_score, best_span = None, None
                for win_offset, win_text in win_list:
                    enc = tok(q, win_text, truncation="only_second", max_length=512,
                              return_offsets_mapping=True, return_tensors="pt")
                    offsets = enc.pop("offset_mapping")[0]
                    enc = {k2: v.to(device) for k2, v in enc.items()}
                    with torch.no_grad():
                        out = model(**enc)
                    n_in_total += enc["input_ids"].shape[1]
                    start_logits, end_logits = out.start_logits[0], out.end_logits[0]
                    start_i = int(start_logits.argmax())
                    end_i = int(end_logits.argmax())
                    if start_i == 0 or end_i == 0 or end_i < start_i:
                        continue  # CLS-index prediction = "no answer" in this window
                    score = float(start_logits[start_i] + end_logits[end_i])
                    if best_score is None or score > best_score:
                        o_s, _ = offsets[start_i].tolist()
                        _, o_e = offsets[end_i].tolist()
                        if o_e > o_s:
                            span = win_text[o_s:o_e].strip()
                            if span:
                                best_score, best_span = score, span
                                n_out_total += end_i - start_i + 1
                if best_span:
                    parsed[key].append(best_span)
            elapsed = time.time() - t0
            results.append((parsed, True, None, n_in_total, n_out_total, elapsed))
        return results

    out_dir = Path(__file__).resolve().parent.parent / "predictions" / "deberta_extractive"
    run_approach_batched("deberta_extractive", batch_predict_fn, out_dir, limit=limit)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if args.train:
        train(max_examples=args.max_examples, epochs=args.epochs, batch_size=args.batch_size)
    if args.predict:
        predict_all(limit=args.limit)
