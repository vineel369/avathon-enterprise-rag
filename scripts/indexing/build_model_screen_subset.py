"""Create a frozen, gold-coverage-preserving chunk subset for model screening."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

from scripts.indexing.build_embeddings import ROOT, canonical, file_hash, read_chunks, write_json


def source_family(filename: str) -> str:
    match = re.match(r"[a-zA-Z]+", filename)
    return match.group(0).casefold() if match else "other"


def source_bucket(chunk_count: int, edges: list[int]) -> str:
    for edge in edges:
        if chunk_count <= edge:
            return f"up_to_{edge}"
    return f"over_{edges[-1]}"


def stable_order(seed: str, source_id: str) -> str:
    return hashlib.sha256(f"{seed}:{source_id}".encode("utf-8")).hexdigest()


def load_development_records(corpus_root: Path) -> list[dict]:
    records = list(read_chunks(corpus_root / "evaluation/development_answerable.jsonl"))
    if not records or any(row["is_impossible"] or not row["gold_document_ids"] for row in records):
        raise ValueError("Development manifest must contain answerable records with gold sources")
    return records


def select_development_records(records: list[dict], controls: dict) -> list[dict]:
    """Select one deterministic question per gold source for the compact screen."""
    requested = controls.get("development_question_count")
    if requested is None:
        return records
    if not 1 <= requested <= len(records):
        raise ValueError("Development question count must be within the frozen manifest")
    by_source: dict[str, list[dict]] = defaultdict(list)
    for row in records:
        if len(row["gold_document_ids"]) != 1:
            raise ValueError("Compact screen requires exactly one gold source per selected question")
        by_source[row["gold_document_ids"][0]].append(row)
    if requested > len(by_source):
        raise ValueError("Requested compact-screen questions exceed unique gold sources")
    chosen_sources = sorted(by_source, key=lambda source: stable_order(controls["seed"], source))[:requested]
    return [
        min(by_source[source], key=lambda row: stable_order(controls["seed"], row["id"]))
        for source in chosen_sources
    ]


def build_subset(parent: Path, output_root: Path, controls: dict, corpus_root: Path) -> Path:
    parent_config = json.loads((parent / "config.json").read_text(encoding="utf-8"))
    parent_report = json.loads((parent / "report.json").read_text(encoding="utf-8"))
    if parent.name != controls["parent_chunk_configuration_id"]:
        raise ValueError("Subset controls and parent chunk configuration differ")
    records = select_development_records(load_development_records(corpus_root), controls)
    gold_sources = {source for row in records for source in row["gold_document_ids"]}
    by_source: dict[str, list[dict]] = defaultdict(list)
    for row in read_chunks(parent / "chunks.jsonl"):
        by_source[row["source_id"]].append(row)
    if missing := gold_sources - by_source.keys():
        raise ValueError(f"Development gold sources absent from parent chunk manifest: {len(missing)}")

    selected = set(gold_sources)
    selected_chunks = sum(len(by_source[source]) for source in selected)
    if selected_chunks > controls["target_chunk_count"]:
        raise ValueError("Gold sources alone exceed the screening chunk target")

    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for source, rows in by_source.items():
        if source not in selected:
            key = (source_family(rows[0]["source_filename"]), source_bucket(len(rows), controls["bucket_edges"]))
            strata[key].append(source)
    queues = {
        key: sorted(values, key=lambda source: stable_order(controls["seed"], source))
        for key, values in sorted(strata.items())
    }
    positions = {key: 0 for key in queues}
    while selected_chunks < controls["target_chunk_count"]:
        progressed = False
        for key in sorted(queues):
            index = positions[key]
            if index >= len(queues[key]):
                continue
            source = queues[key][index]
            positions[key] += 1
            selected.add(source)
            selected_chunks += len(by_source[source])
            progressed = True
            if selected_chunks >= controls["target_chunk_count"]:
                break
        if not progressed:
            break

    selection = {
        "subset_version": controls["version"],
        "name": controls["name"],
        "parent_chunk_configuration_id": parent.name,
        "parent_chunks_sha256": parent_report["chunks_sha256"],
        "development_manifest_sha256": file_hash(corpus_root / "evaluation/development_answerable.jsonl"),
        "development_question_count": len(records),
        "development_question_selection": "one_deterministic_question_per_unique_gold_source",
        "gold_source_count": len(gold_sources),
        "gold_chunk_count": sum(len(by_source[source]) for source in gold_sources),
        "selected_source_count": len(selected),
        "target_chunk_count": controls["target_chunk_count"],
        "seed": controls["seed"],
        "distractor_policy": controls["distractor_policy"],
        "bucket_edges": controls["bucket_edges"],
    }
    config = {
        **parent_config,
        "artifact_type": "development_model_screen_subset",
        "parent_chunk_configuration_id": parent.name,
        "selection": selection,
    }
    identifier = hashlib.sha256(canonical(config).encode("utf-8")).hexdigest()[:20]
    directory = output_root / identifier
    output = []
    for row in read_chunks(parent / "chunks.jsonl"):
        if row["source_id"] in selected:
            output.append({**row, "configuration_id": identifier, "parent_configuration_id": parent.name})
    if len(output) < controls["target_chunk_count"]:
        raise ValueError("Not enough chunks in parent manifest to reach the screening target")
    if {row["source_id"] for row in output} & gold_sources != gold_sources:
        raise ValueError("Subset lost a development gold source")
    directory.mkdir(parents=True, exist_ok=True)
    chunks_path = directory / "chunks.jsonl"
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output)
    temporary_chunks = chunks_path.with_suffix(".jsonl.partial")
    temporary_chunks.write_text(content, encoding="utf-8")
    temporary_chunks.replace(chunks_path)
    report = {
        "configuration_id": identifier,
        "state": "screening_subset_ready",
        "chunks": len(output),
        "sources": len(selected),
        "gold_source_count": len(gold_sources),
        "gold_source_coverage": 1.0,
        "chunks_sha256": file_hash(chunks_path),
        "parent_chunk_configuration_id": parent.name,
    }
    write_json(directory / "config.json", config)
    write_json(directory / "report.json", report)
    write_json(directory / "selected_source_ids.json", {"source_ids": sorted(selected), "gold_source_ids": sorted(gold_sources)})
    write_json(directory / "selected_question_ids.json", {"question_ids": sorted(row["id"] for row in records)})
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=ROOT / "data/processed/techqa/chunks/d116966770a2af165b87")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/processed/techqa/model_screen_subsets")
    parser.add_argument("--controls", type=Path, default=ROOT / "config/model_screen_subset.json")
    parser.add_argument("--corpus-root", type=Path, default=ROOT / "data/processed/techqa")
    args = parser.parse_args()
    directory = build_subset(args.parent, args.output_root, json.loads(args.controls.read_text(encoding="utf-8")), args.corpus_root)
    print(directory)


if __name__ == "__main__":
    main()
