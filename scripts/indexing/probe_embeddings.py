"""Bounded feasibility probes; estimates are operational, never retrieval scores."""

import argparse
from datetime import datetime, timezone
from itertools import islice
import json
from pathlib import Path
import time

import psutil

from scripts.indexing.build_embeddings import (
    ROOT,
    adapter_from_args,
    model_arguments,
    read_chunks,
    write_json,
)
from scripts.indexing.embedders import EmbeddingError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument("--sample-size", type=int, default=8)
    parser.add_argument("--min-available-gb", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("Sample size must be positive")
    memory = psutil.virtual_memory()
    report = {
        "candidate": args.model,
        "dimensions": args.dimensions,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "ram_total_gb": memory.total / 1e9,
        "ram_available_gb": memory.available / 1e9,
        "paid_usage": False,
        "retrieval_quality_measured": False,
    }
    minimum = (
        args.min_available_gb
        if args.min_available_gb is not None
        else (
            0.4
            if args.runtime == "onnx"
            else {"bge": 1.25, "jina": 1.25, "qwen": 2.5, "gemini": 0}[args.model]
        )
    )
    if memory.available / 1e9 < minimum:
        report.update(
            state="deferred_resources",
            reason="Available RAM is below conservative probe floor",
            required_available_gb=minimum,
        )
    else:
        try:
            started = time.perf_counter()
            adapter = adapter_from_args(args)
            report["load_seconds"] = time.perf_counter() - started
            rows = list(
                islice(
                    read_chunks(
                        ROOT
                        / "data/processed/techqa/chunks/d116966770a2af165b87/chunks.jsonl"
                    ),
                    args.sample_size,
                )
            )
            started = time.perf_counter()
            adapter.embed(
                [row["text"] for row in rows], titles=[row.get("title") for row in rows]
            )
            seconds = time.perf_counter() - started
            query_start = time.perf_counter()
            adapter.embed(
                ["How do I resolve a service connection error?"], kind="query"
            )
            report.update(
                state="probe_passed",
                provenance=adapter.provenance(),
                document_count=len(rows),
                document_embedding_seconds=seconds,
                query_embedding_seconds=time.perf_counter() - query_start,
                estimated_fixed_corpus_seconds=seconds / len(rows) * 98241,
                rss_after_probe_bytes=psutil.Process().memory_info().rss,
                provider_calls=getattr(adapter, "calls", 0),
            )
        except EmbeddingError as error:
            report.update(state="deferred_operational", reason=str(error))
        except Exception as error:
            report.update(state="deferred_adapter", reason=type(error).__name__)
    output = (
        args.output
        or ROOT
        / f"results/phase4/probes/{args.model}-{args.runtime}-{args.dimensions or 'default'}.json"
    )
    write_json(output, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
