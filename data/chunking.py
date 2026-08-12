"""Chunk-and-merge strategy for contracts that exceed the model's usable
context window. CUAD contracts run up to ~340K chars (~85K tokens), so this
is not optional.

Approach:
  - Split on paragraph boundaries (blank lines / numbered-clause headers)
    rather than fixed character windows, so we don't cut a clause in half.
  - Overlap consecutive chunks by OVERLAP_CHARS so a clause that starts near
    a boundary still appears whole in at least one chunk.
  - Each chunk is labeled independently at train time (a span either falls
    inside a chunk or it doesn't); at inference/merge time, spans recovered
    from overlapping chunks are de-duplicated by normalized-text match.
"""
import re
from dataclasses import dataclass

MAX_CHUNK_CHARS = 6000   # ~1.5K tokens of contract text, leaves headroom for schema+instructions
OVERLAP_CHARS = 800       # generous overlap vs typical clause length so boundary clauses survive whole


@dataclass
class Chunk:
    text: str
    start: int  # char offset into original document
    end: int


def split_into_paragraphs(text: str):
    """Split on blank lines and numbered clause headers (e.g. '1.2 Termination.'),
    keeping offsets so we can reconstruct absolute positions."""
    spans = []
    for m in re.finditer(r"[^\n]+(?:\n(?!\s*\n)[^\n]+)*", text):
        spans.append((m.start(), m.end(), m.group()))
    if not spans:
        spans = [(0, len(text), text)]
    return spans


def chunk_document(text: str, max_chars: int = MAX_CHUNK_CHARS, overlap: int = OVERLAP_CHARS):
    if len(text) <= max_chars:
        return [Chunk(text=text, start=0, end=len(text))]

    paras = split_into_paragraphs(text)
    chunks = []
    cur_start = None
    cur_end = None
    cur_parts = []
    cur_len = 0

    def flush():
        if cur_parts:
            chunks.append(Chunk(text="\n".join(cur_parts), start=cur_start, end=cur_end))

    for (s, e, p) in paras:
        if cur_start is None:
            cur_start, cur_end, cur_parts, cur_len = s, e, [p], len(p)
            continue
        if cur_len + len(p) + 1 > max_chars:
            flush()
            # start next chunk, walking back `overlap` chars worth of prior paragraphs
            overlap_parts = []
            overlap_len = 0
            for op in reversed(cur_parts):
                if overlap_len >= overlap:
                    break
                overlap_parts.insert(0, op)
                overlap_len += len(op)
            new_start = cur_end - overlap_len if overlap_len else s
            cur_start, cur_end, cur_parts, cur_len = new_start, e, overlap_parts + [p], overlap_len + len(p)
        else:
            cur_parts.append(p)
            cur_end = e
            cur_len += len(p) + 1
    flush()
    return chunks


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def merge_chunk_spans(per_chunk_spans: dict) -> list:
    """per_chunk_spans: {chunk_idx: [span_text, ...]} -> deduplicated flat list,
    preserving first-seen order, matching on normalized text so a span
    duplicated across an overlap region is only counted once."""
    seen = set()
    merged = []
    for idx in sorted(per_chunk_spans):
        for span in per_chunk_spans[idx]:
            norm = _normalize(span)
            if norm and norm not in seen:
                seen.add(norm)
                merged.append(span)
    return merged


if __name__ == "__main__":
    sample = ("A" * 100 + "\n\n") * 200
    cs = chunk_document(sample)
    print(f"{len(sample)} chars -> {len(cs)} chunks, sizes: {[len(c.text) for c in cs][:10]}")
