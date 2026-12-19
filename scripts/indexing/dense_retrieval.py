"""Dense query service bound to a completed embedding space and corpus version."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from scripts.indexing.build_embeddings import adapter_from_args, model_arguments
from scripts.indexing.index_qdrant import local_client


class DenseRetriever:
    def __init__(self, embedding_dir, client, embedder):
        directory = Path(embedding_dir)
        self.report = json.loads(
            (directory / "index_report.json").read_text(encoding="utf-8")
        )
        self.config = json.loads(
            (directory / "config.json").read_text(encoding="utf-8")
        )
        if self.report["state"] != "ready":
            raise ValueError("Retrieval requires a completed dense index")
        if self.config["embedding"] != embedder.provenance():
            raise ValueError(
                "Query embedding configuration differs from indexed document space"
            )
        if (
            client.count(self.report["collection"], exact=True).count
            != self.report["expected_chunks"]
        ):
            raise ValueError("Dense index count differs from its ready manifest")
        self.client, self.embedder = client, embedder

    def search(
        self,
        question,
        candidate_limit=100,
        max_candidates=1000,
        min_sources=5,
        exact=True,
        timeout=None,
    ):
        from qdrant_client import models

        if not 1 <= candidate_limit <= max_candidates:
            raise ValueError("Require 1 <= candidate_limit <= max_candidates")
        start = time.perf_counter()
        vector = self.embedder.embed([question], kind="query")[0]
        embedded = time.perf_counter()
        limit = candidate_limit
        while True:
            points = self.client.query_points(
                self.report["collection"],
                query=vector.tolist(),
                limit=limit,
                with_payload=True,
                search_params=models.SearchParams(exact=exact),
                timeout=timeout,
            ).points
            sources = list(
                dict.fromkeys(point.payload["source_id"] for point in points)
            )
            if len(sources) >= min_sources or limit >= max_candidates:
                break
            limit = min(max_candidates, limit * 2)
        for point in points:
            if point.payload.get("embedding_run_id") != self.report["embedding_run_id"]:
                raise ValueError(
                    "Retrieved payload belongs to a different embedding space"
                )
        return {
            "hits": [{**point.payload, "score": point.score} for point in points],
            "source_ids": sources,
            "candidate_limit_used": limit,
            "query_embedding_seconds": embedded - start,
            "retrieval_seconds": time.perf_counter() - embedded,
            "total_seconds": time.perf_counter() - start,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--url", default="http://localhost:6333")
    parser.add_argument("--local-path", type=Path)
    parser.add_argument("--candidate-limit", type=int, default=100)
    model_arguments(parser)
    args = parser.parse_args()
    client = local_client(args.url, args.local_path)
    try:
        result = DenseRetriever(
            args.embedding_dir, client, adapter_from_args(args)
        ).search(args.question, args.candidate_limit)
        result["hits"] = result["hits"][:5]
        print(json.dumps(result, indent=2, ensure_ascii=False))
    finally:
        client.close()


if __name__ == "__main__":
    main()
