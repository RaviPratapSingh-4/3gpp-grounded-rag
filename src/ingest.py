"""
Ingestion pipeline for 3GPP spec PDFs.

Design rationale:
- 3GPP specs are numbered hierarchically (e.g. "5.5.1.2 Registration procedure
  for initial registration"). Fixed-token-window chunking cuts mid-procedure and
  destroys the very structure that makes grounded, citable answers possible.
- We instead detect clause headings via regex and chunk on clause boundaries,
  merging tiny clauses upward and splitting oversized ones (some clauses run
  several pages) with sentence-aware sub-splitting.
- Every chunk carries metadata: spec_id, clause_number, section_title, release,
  page_start — this is what enables inline citations like [TS 24.501 §5.5.1.2].
"""
import re
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import pdfplumber

# Matches clause headings like "5.5.1.2 Registration procedure for initial registration"
# 3GPP clause numbers: digits separated by dots, optionally with a trailing letter (5.3.19A)
CLAUSE_RE = re.compile(
    r"^(?P<num>\d{1,2}(?:\.\d{1,3}[A-Za-z]?){0,5})\s+(?P<title>[A-Z][^\n]{2,120})$"
)

# Table-of-contents entries look like "4.6.3.7 Some title ..................... 119"
# — a dot-leader followed by a trailing page number. Real body headings never
# have this. Without excluding it, ToC lines get misdetected as clause headings,
# corrupting titles (truncated mid-dots) and creating duplicate clause entries
# (once from the ToC, once from the real body heading later in the document).
TOC_LEADER_RE = re.compile(r"\.{2,}\s*\d+\s*$")

MAX_CHUNK_CHARS = 2200   # ~ 400-500 tokens, keeps retrieval precision high
MIN_CHUNK_CHARS = 200    # merge clauses smaller than this into the next one


@dataclass
class Chunk:
    spec_id: str
    release: str
    clause_number: str
    section_title: str
    page_start: int
    text: str


def extract_pages(pdf_path: str):
    """Yield (page_number, text) for each page, skipping the boilerplate
    front matter (IPR notice, foreword) which starts every 3GPP/ETSI PDF."""
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            yield i, text


def find_clause_start(pdf_path: str) -> int:
    """3GPP docs always have a numbered 'Scope' as clause 1. Front matter
    (IPR, legal notice, contents) precedes it — skip to the real body.
    The table of contents ALSO contains a "1 Scope ..... 27" line, so we
    must skip that (it has a dot-leader + page number) and match only the
    real body heading, which is "1 Scope" alone on its line."""
    for page_num, text in extract_pages(pdf_path):
        for line in text.splitlines():
            stripped = line.strip()
            if re.match(r"^1\s+Scope\s*$", stripped) and not TOC_LEADER_RE.search(stripped):
                return page_num
    return 1


def chunk_pdf(pdf_path: str, spec_id: str, release: str) -> list[Chunk]:
    start_page = find_clause_start(pdf_path)
    chunks: list[Chunk] = []
    current_num, current_title, current_page = "0", "Preamble", start_page
    buf: list[str] = []

    def flush():
        text = "\n".join(buf).strip()
        if not text:
            return
        # Split oversized clauses on paragraph boundaries
        if len(text) <= MAX_CHUNK_CHARS:
            chunks.append(Chunk(spec_id, release, current_num, current_title, current_page, text))
            return
        paras = text.split("\n")
        part, part_len = [], 0
        for p in paras:
            if part_len + len(p) > MAX_CHUNK_CHARS and part:
                chunks.append(Chunk(spec_id, release, current_num, current_title, current_page, "\n".join(part)))
                part, part_len = [], 0
            part.append(p)
            part_len += len(p)
        if part:
            chunks.append(Chunk(spec_id, release, current_num, current_title, current_page, "\n".join(part)))

    for page_num, text in extract_pages(pdf_path):
        if page_num < start_page:
            continue
        for line in text.splitlines():
            stripped = line.strip()
            if TOC_LEADER_RE.search(stripped):
                buf.append(line)  # ToC-style line — treat as body text, not a heading
                continue
            m = CLAUSE_RE.match(stripped)
            if m:
                flush()
                buf = []
                current_num, current_title = m.group("num"), m.group("title").strip()
                current_page = page_num
            else:
                buf.append(line)
    flush()

    # Merge undersized chunks into their successor to avoid noisy tiny embeddings
    merged: list[Chunk] = []
    carry = ""
    for c in chunks:
        if len(c.text) < MIN_CHUNK_CHARS:
            carry += ("\n" + c.text if carry else c.text)
            continue
        if carry:
            c.text = carry + "\n" + c.text
            carry = ""
        merged.append(c)

    return merged


def main():
    if len(sys.argv) < 4:
        print("Usage: python ingest.py <pdf_path> <spec_id e.g. TS_24.501> <release e.g. Rel-18>")
        sys.exit(1)
    pdf_path, spec_id, release = sys.argv[1], sys.argv[2], sys.argv[3]
    chunks = chunk_pdf(pdf_path, spec_id, release)
    out_path = Path("data/processed") / f"{spec_id}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")
    print(f"{spec_id}: {len(chunks)} chunks -> {out_path}")


if __name__ == "__main__":
    main()