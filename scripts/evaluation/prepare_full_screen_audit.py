"""Reconstruct packed contexts for every frozen development-screen question."""

import argparse
import json
from pathlib import Path

from scripts.indexing.build_embeddings import ROOT, read_chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    directory = ROOT / "results/phase4" / args.run_id
    evaluation = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    subset = Path(evaluation["screening_subset"]["chunk_directory"])
    chunks = {row["chunk_id"]: row for row in read_chunks(subset / "chunks.jsonl")}
    questions = {
        row["id"]: row
        for row in read_chunks(ROOT / "data/processed/techqa/evaluation/development_answerable.jsonl")
    }
    rows = []
    for result in read_chunks(directory / "per_query.jsonl"):
        question = questions[result["id"]]
        context = [chunks[chunk_id] for chunk_id in result["context_chunk_ids"]]
        rows.append({
            "embedding_run_id": args.run_id,
            "id": result["id"],
            "question": question["question"],
            "reference_answer": question["answer"],
            "context": context,
            "evidence_supported": None,
            "review_notes": "",
            "supporting_chunk_ids": [],
        })
    if len(rows) != 50 or len({row["id"] for row in rows}) != 50:
        raise ValueError("Expected 50 unique frozen development questions")
    destination = directory / "evidence_audit_50.jsonl"
    if destination.exists():
        raise ValueError("Existing audit judgments must not be overwritten")
    with destination.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
