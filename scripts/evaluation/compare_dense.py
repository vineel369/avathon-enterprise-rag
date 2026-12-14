"""Export operational evidence and comparable completed development runs."""

import argparse
import json
from pathlib import Path

from scripts.indexing.build_embeddings import ROOT, file_hash, write_json


def compare(results_root=None, embeddings_root=None):
    results_root = Path(results_root or ROOT / "results/phase4")
    embeddings_root = Path(embeddings_root or ROOT / "data/indexes/embeddings")
    controls = json.loads(
        (ROOT / "config/dense_experiment.json").read_text(encoding="utf-8")
    )
    manifest = ROOT / "data/processed/techqa/evaluation/development_answerable.jsonl"
    manifest_hash = file_hash(manifest)
    completed, pending = [], []
    for path in sorted(embeddings_root.glob("*/report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        entry = {
            "embedding_run_id": path.parent.name,
            "embedding": config["embedding"],
            "chunk_configuration_id": config["chunk_configuration_id"],
            "progress": report,
        }
        score_dir = results_root / path.parent.name
        if (score_dir / "summary.json").exists() and (
            score_dir / "config.json"
        ).exists():
            summary = json.loads(
                (score_dir / "summary.json").read_text(encoding="utf-8")
            )
            evaluation = json.loads(
                (score_dir / "config.json").read_text(encoding="utf-8")
            )
            index_path = path.parent / "index_report.json"
            index = (
                json.loads(index_path.read_text(encoding="utf-8"))
                if index_path.exists()
                else {}
            )
            if (
                report["state"] == "complete"
                and index.get("state") == "ready"
                and summary["state"] == "complete"
                and summary["queries_scored"] == evaluation["queries_expected"]
                and not summary["held_out_scored"]
                and evaluation["controls"] == controls
                and evaluation["development_manifest_sha256"] == manifest_hash
                and evaluation["embedding"] == config["embedding"]
                and evaluation["embedding_run_id"] == path.parent.name
            ):
                completed.append({**entry, "development": summary})
                continue
        pending.append(entry)
    return {
        "completed_development_runs": completed,
        "pending_embedding_runs": pending,
        "operational_probes": [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((results_root / "probes").glob("*.json"))
        ],
        "final_winner": None,
        "held_out_scored": False,
        "note": "Probes and partial caches are not quality results. Compare model scores only on identical chunk configurations; boundary scores require a fixed model. Manual evidence audit, staged sweeps, and hybrid confirmation remain required.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/phase4/comparison.json"
    )
    args = parser.parse_args()
    result = compare()
    write_json(args.output, result)
    print(
        json.dumps(
            {
                "complete_runs": len(result["completed_development_runs"]),
                "pending_runs": len(result["pending_embedding_runs"]),
                "final_winner": None,
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
