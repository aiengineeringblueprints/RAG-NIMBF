#!/usr/bin/env python3
"""Export RAGBench EManual into the jsonl-shared layout for MCP benchmarking.

The `mcp` adapter needs a corpus directory the corpus MCP server
(examples/corpus_mcp_server.py) can search, plus a jsonl-shared question
file. This script reproduces the exact seeded sample the ragbench adapter
uses (train split, shuffle(seed=SAMPLING_SEED), first `sample_size` rows) so
the exported questions are the same 500 rows the earlier EManual runs saw.

Outputs (relative to repo root):
  datasets/emanual-mcp/questions.jsonl   question rows with gold metadata
  datasets/emanual-mcp/corpus/<hash>.txt one file per unique document

Gold-doc ids: each document text is hashed (md5, 12 hex chars); a question's
metadata carries gold_doc_id(s) pointing at the corpus files built from its
documents. Sentence-label metadata (documents_sentences,
all_relevant_sentence_keys) is kept on the *questions* only, never on the
corpus, matching the ragbench adapter's convention.

Usage: python scripts/export_emanual_mcp.py [--sample-size 500]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset

SAMPLING_SEED = 42  # keep in sync with benchmark/dataset.py


def doc_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("datasets/emanual-mcp"))
    args = parser.parse_args()

    ds = load_dataset("rungalileo/ragbench", "emanual", split="train")
    if args.sample_size < len(ds):
        ds = ds.shuffle(seed=SAMPLING_SEED).select(range(args.sample_size))

    corpus_dir = args.out / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, str] = {}  # hash -> file path
    questions: list[dict] = []
    for row in ds:
        docs = row.get("documents") or []
        if not isinstance(docs, list):
            docs = [docs]
        docs = [str(d) for d in docs if d]
        doc_ids = []
        for text in docs:
            h = doc_hash(text)
            if h not in written:
                path = corpus_dir / f"{h}.txt"
                path.write_text(text, encoding="utf-8")
                written[h] = str(path)
            doc_ids.append(h)
        metadata = {
            "id": row.get("id"),
            "dataset_name": row.get("dataset_name", "emanual"),
            "gold_doc_ids": doc_ids,
            "gold_doc_id": doc_ids[0] if doc_ids else None,
            "documents_sentences": row.get("documents_sentences"),
            "all_relevant_sentence_keys": row.get("all_relevant_sentence_keys"),
            "adherence_score": row.get("adherence_score"),
            "answerable": bool(row.get("all_relevant_sentence_keys")),
        }
        questions.append(
            {
                "question": row.get("question"),
                "ground_truth": row.get("response"),
                "context": "\n\n".join(docs),
                "metadata": metadata,
            }
        )

    questions_path = args.out / "questions.jsonl"
    with questions_path.open("w", encoding="utf-8") as fh:
        for q in questions:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")

    print(f"questions: {len(questions)} -> {questions_path}")
    print(f"unique corpus documents: {len(written)} -> {corpus_dir}")


if __name__ == "__main__":
    main()
