"""Create a source-only manifest for the frozen 50-question chunk screen."""

import argparse
import json
from pathlib import Path

from scripts.indexing.build_embeddings import ROOT, read_chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "data/processed/techqa/model_screen_subsets/5b5bd090d9c486904896")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/processed/techqa/corpus_manifest.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/techqa/model_screen_subsets/selected_corpus_manifest.jsonl")
    args = parser.parse_args()
    selection = json.loads((args.baseline / "selected_source_ids.json").read_text(encoding="utf-8"))
    selected = set(selection["source_ids"])
    rows = [row for row in read_chunks(args.manifest) if row["document_id"] in selected and row["status"] == "ready"]
    if len(rows) != len(selected) or any(row["status"] != "ready" for row in rows):
        raise ValueError("Frozen source selection differs from ready corpus manifest")
    content = "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows)
    if args.output.exists() and args.output.read_text(encoding="utf-8") != content:
        raise ValueError("Existing compact source manifest differs")
    args.output.write_text(content, encoding="utf-8")
    print(f"{args.output}: {len(rows)} ready sources")


if __name__ == "__main__":
    main()
