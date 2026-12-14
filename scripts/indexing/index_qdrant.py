"""Idempotent dense indexing into an explicitly local, free Qdrant instance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import uuid
from urllib.parse import urlsplit

from scripts.indexing.build_embeddings import (
    EmbeddingStore,
    read_chunks,
    validate_chunks,
    write_json,
)


def local_client(url="http://localhost:6333", path=None):
    from qdrant_client import QdrantClient

    if path is not None:
        return QdrantClient(path=str(path))
    parsed = urlsplit(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"localhost", "127.0.0.1", "qdrant"}
        or parsed.username
        or parsed.password
    ):
        raise ValueError("Only local free Qdrant endpoints are permitted")
    return QdrantClient(url=url, timeout=120)


def point_id(run_id, chunk_id):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"techqa:{run_id}:{chunk_id}"))


def index_embeddings(embedding_dir, client, batch_size=128):
    from qdrant_client import models

    if batch_size < 1:
        raise ValueError("Index batch size must be positive")
    directory = Path(embedding_dir).resolve()
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if report["state"] != "complete":
        raise ValueError("Cannot index a partial embedding run")
    store = EmbeddingStore(directory / "vectors.sqlite3")
    try:
        config = store.config
        if store.count() != config["expected_chunks"]:
            raise ValueError("Vector count differs from completed embedding manifest")
        chunks_dir = Path(report["chunks_directory"])
        _, chunks_report = validate_chunks(chunks_dir)
        if chunks_report["chunks_sha256"] != config["chunks_sha256"]:
            raise ValueError("Embedding run and chunk manifest differ")
        name = "techqa_" + directory.name
        dimensions = config["embedding"]["dimensions"]
        if not client.collection_exists(name):
            client.create_collection(
                name,
                vectors_config=models.VectorParams(
                    size=dimensions, distance=models.Distance.COSINE
                ),
            )
        else:
            vector_config = client.get_collection(name).config.params.vectors
            if (
                vector_config.size != dimensions
                or vector_config.distance != models.Distance.COSINE
            ):
                raise ValueError(
                    "Existing collection has an incompatible vector configuration"
                )
        index_report = {
            "state": "building",
            "collection": name,
            "embedding_run_id": directory.name,
            "expected_chunks": config["expected_chunks"],
            "completed_chunks": 0,
            "chunk_configuration_id": config["chunk_configuration_id"],
            "embedding": config["embedding"],
        }
        write_json(directory / "index_report.json", index_report)
        points = []
        indexed = 0
        for row in read_chunks(chunks_dir / "chunks.jsonl"):
            vector = store.get(row["chunk_id"], row["content_hash"])
            if vector is None:
                raise ValueError("Completed embedding cache is missing a chunk")
            points.append(
                models.PointStruct(
                    id=point_id(directory.name, row["chunk_id"]),
                    vector=vector.tolist(),
                    payload={**row, "embedding_run_id": directory.name},
                )
            )
            if len(points) >= batch_size:
                client.upsert(name, points=points, wait=True)
                indexed += len(points)
                points = []
                index_report["completed_chunks"] = indexed
                write_json(directory / "index_report.json", index_report)
        if points:
            client.upsert(name, points=points, wait=True)
            indexed += len(points)
        if (
            indexed != config["expected_chunks"]
            or client.count(name, exact=True).count != indexed
        ):
            raise ValueError("Qdrant completion count mismatch")
        index_report.update(state="ready", completed_chunks=indexed)
        write_json(directory / "index_report.json", index_report)
        return index_report
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--url", default="http://localhost:6333")
    parser.add_argument("--local-path", type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    client = local_client(args.url, args.local_path)
    try:
        print(
            json.dumps(
                index_embeddings(args.embedding_dir, client, args.batch_size), indent=2
            )
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
