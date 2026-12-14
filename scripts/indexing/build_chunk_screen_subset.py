"""Project frozen model-screen sources onto another complete chunk strategy."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.indexing.build_embeddings import ROOT, canonical, file_hash, read_chunks, write_json


def build(parent: Path, baseline: Path, output_root: Path) -> Path:
    parent_config = json.loads((parent / "config.json").read_text(encoding="utf-8"))
    baseline_config = json.loads((baseline / "config.json").read_text(encoding="utf-8"))
    if parent_config["strategy"] not in {"fixed", "recursive", "structure"}:
        raise ValueError("Expected an active chunk strategy")
    if any(parent_config[key] != baseline_config[key] for key in (
        "corpus_version", "tokenizer_sha256", "max_input_tokens"
    )):
        raise ValueError("Parent and baseline chunk controls differ")
    selection = json.loads((baseline / "selected_source_ids.json").read_text(encoding="utf-8"))
    questions = json.loads((baseline / "selected_question_ids.json").read_text(encoding="utf-8"))
    selected = set(selection["source_ids"])
    gold = set(selection["gold_source_ids"])
    if not gold <= selected or len(questions["question_ids"]) != 50:
        raise ValueError("Frozen screening selection is invalid")
    config = {
        **parent_config,
        "artifact_type": "development_model_screen_subset",
        "parent_chunk_configuration_id": parent.name,
        "selection": {
            **baseline_config["selection"],
            "name": f"{parent_config['strategy']}-v{parent_config['strategy_version']}-50-question-chunk-screen",
            "parent_chunk_configuration_id": parent.name,
            "baseline_subset_id": baseline.name,
        },
    }
    identifier = hashlib.sha256(canonical(config).encode("utf-8")).hexdigest()[:20]
    directory = output_root / identifier
    if directory.exists():
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        if file_hash(directory / "chunks.jsonl") != report["chunks_sha256"]:
            raise ValueError("Existing subset checksum mismatch")
        return directory
    directory.mkdir(parents=True)
    seen = set()
    count = 0
    with (directory / "chunks.jsonl").open("w", encoding="utf-8") as stream:
        for row in read_chunks(parent / "chunks.jsonl"):
            if row["source_id"] in selected:
                seen.add(row["source_id"])
                stream.write(json.dumps({**row, "configuration_id": identifier,
                                         "parent_configuration_id": parent.name}, ensure_ascii=False) + "\n")
                count += 1
    if seen != selected or not gold <= seen:
        raise ValueError("Subset source or gold coverage mismatch")
    write_json(directory / "config.json", config)
    write_json(directory / "report.json", {
        "configuration_id": identifier, "state": "screening_subset_ready",
        "chunks": count, "sources": len(seen), "gold_source_count": len(gold),
        "gold_source_coverage": 1.0,
        "chunks_sha256": file_hash(directory / "chunks.jsonl"),
        "parent_chunk_configuration_id": parent.name,
    })
    write_json(directory / "selected_source_ids.json", selection)
    write_json(directory / "selected_question_ids.json", questions)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=ROOT / "data/processed/techqa/model_screen_subsets/5b5bd090d9c486904896")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/processed/techqa/model_screen_subsets")
    args = parser.parse_args()
    print(build(args.parent, args.baseline, args.output_root))


if __name__ == "__main__":
    main()
