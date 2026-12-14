"""Measure warm query encoder memory for completed compact-screen runs."""

import argparse
import json
import os

import psutil

from scripts.indexing.embedders import create_embedder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["bge", "jina", "qwen"], required=True)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    process = psutil.Process(os.getpid())
    baseline = process.memory_info().rss
    runtime = "onnx" if args.model == "bge" else "torch"
    embedder = create_embedder(args.model, runtime=runtime, device="cpu", threads=4)
    loaded = process.memory_info().rss
    embedder.embed(["How do I resolve a connection error?"], kind="query")
    warmed = process.memory_info().rss
    print(json.dumps({
        "model": args.model,
        "baseline_rss_bytes": baseline,
        "loaded_rss_bytes": loaded,
        "warm_rss_bytes": warmed,
        "warm_increment_bytes": warmed - baseline,
        "protocol": "fresh Python process, CPU, four threads, pinned query encoder, one warm query",
    }))


if __name__ == "__main__":
    main()
