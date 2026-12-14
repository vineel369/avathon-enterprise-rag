"""Resumable full-corpus embedding cache; never indexes benchmark QA records."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
import psutil

from scripts.chunking.build_chunks import STRATEGY_VERSIONS
from scripts.indexing.embedders import (
    ROOT,
    EmbeddingError,
    create_embedder,
    normalize_vectors,
)


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def read_chunks(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def validate_chunks(directory):
    directory = Path(directory).resolve()
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if config["strategy_version"] != STRATEGY_VERSIONS[config["strategy"]]:
        raise ValueError(
            "Superseded chunk strategy cannot be embedded as an active candidate"
        )
    if directory.name != report["configuration_id"]:
        raise ValueError("Chunk configuration directory/report mismatch")
    if file_hash(directory / "chunks.jsonl") != report["chunks_sha256"]:
        raise ValueError("Chunk manifest checksum mismatch")
    return config, report


class EmbeddingStore:
    """SQLite commits successful batches atomically; duplicate IDs cannot append."""

    def __init__(self, path, config=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS vectors (chunk_id TEXT PRIMARY KEY, ordinal INTEGER UNIQUE NOT NULL, text_hash TEXT NOT NULL, vector BLOB NOT NULL)"
        )
        existing = self.db.execute(
            "SELECT value FROM metadata WHERE key='config'"
        ).fetchone()
        if existing:
            self.config = json.loads(existing[0])
            if config is not None and self.config != config:
                self.db.close()
                raise ValueError("Embedding cache configuration mismatch")
        elif config is not None:
            self.config = config
            self.db.execute(
                "INSERT INTO metadata VALUES ('config', ?)", (canonical(config),)
            )
            self.db.commit()
        else:
            self.db.close()
            raise ValueError("Embedding cache has no provenance")

    def get(self, chunk_id, text_hash=None):
        row = self.db.execute(
            "SELECT text_hash,vector FROM vectors WHERE chunk_id=?", (chunk_id,)
        ).fetchone()
        if row is None:
            return None
        if text_hash is not None and row[0] != text_hash:
            raise ValueError("Cached text hash differs from current input")
        vector = np.frombuffer(row[1], dtype="<f4").copy()
        return normalize_vectors([vector], self.config["embedding"]["dimensions"], 1)[0]

    def put_batch(self, rows, vectors):
        values = normalize_vectors(
            vectors, self.config["embedding"]["dimensions"], len(rows)
        )
        with self.db:
            for (ordinal, row), vector in zip(rows, values, strict=True):
                # No replacement: a changed input/config is a provenance error.
                self.db.execute(
                    "INSERT INTO vectors VALUES (?,?,?,?)",
                    (
                        row["chunk_id"],
                        ordinal,
                        row["content_hash"],
                        vector.astype("<f4").tobytes(),
                    ),
                )

    def count(self):
        return self.db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]

    def close(self):
        self.db.close()


def build_embeddings(
    chunks_dir, embedder, output_root=None, batch_size=8, max_new_chunks=None
):
    chunks_dir = Path(chunks_dir).resolve()
    chunk_config, chunk_report = validate_chunks(chunks_dir)
    if batch_size < 1 or (max_new_chunks is not None and max_new_chunks < 1):
        raise ValueError("Batch size and optional work bound must be positive")
    if embedder.spec["backend"] == "gemini_free" and batch_size > 100:
        raise ValueError("Gemini standard synchronous batch limit is 100")
    config = {
        "pipeline_version": "1",
        "chunk_configuration_id": chunks_dir.name,
        "chunks_sha256": chunk_report["chunks_sha256"],
        "corpus_version": chunk_config["corpus_version"],
        "expected_chunks": chunk_report["chunks"],
        "embedding": embedder.provenance(),
    }
    identifier = hashlib.sha256(canonical(config).encode()).hexdigest()[:20]
    directory = Path(output_root or ROOT / "data/indexes/embeddings") / identifier
    directory.mkdir(parents=True, exist_ok=True)
    store = EmbeddingStore(directory / "vectors.sqlite3", config)
    write_json(directory / "config.json", config)
    started = time.perf_counter()
    new = 0
    pending = []
    error = None

    def progress(state, last_error=None):
        memory = psutil.Process().memory_info()
        return {
            "embedding_run_id": identifier,
            "state": state,
            "completed_chunks": store.count(),
            "expected_chunks": config["expected_chunks"],
            "new_chunks_this_run": new,
            "elapsed_seconds_this_run": time.perf_counter() - started,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "batch_size": batch_size,
            "provider_calls_this_run": getattr(embedder, "calls", 0),
            "last_error": last_error,
            "chunks_directory": chunks_dir.as_posix(),
            "truncation_count": 0,
            "rss_bytes": memory.rss,
            "peak_rss_bytes": getattr(memory, "peak_wset", None),
            "cache_bytes": sum(
                path.stat().st_size for path in directory.glob("vectors.sqlite3*")
            ),
        }

    write_json(directory / "report.json", progress("running"))
    try:
        for ordinal, row in enumerate(read_chunks(chunks_dir / "chunks.jsonl")):
            if (
                row["configuration_id"] != chunks_dir.name
                or row["corpus_version"] != config["corpus_version"]
            ):
                raise ValueError("Mixed chunk identities in manifest")
            if hashlib.sha256(row["text"].encode()).hexdigest() != row["content_hash"]:
                raise ValueError("Chunk text hash mismatch")
            if store.get(row["chunk_id"], row["content_hash"]) is not None:
                continue
            pending.append((ordinal, row))
            remaining = None if max_new_chunks is None else max_new_chunks - new
            if len(pending) >= batch_size or (
                remaining is not None and len(pending) >= remaining
            ):
                vectors = embedder.embed(
                    [r["text"] for _, r in pending],
                    titles=[r.get("title") for _, r in pending],
                )
                store.put_batch(pending, vectors)
                new += len(pending)
                pending = []
                write_json(directory / "report.json", progress("running"))
                if new % 256 == 0:
                    print(
                        f"{embedder.name}: {store.count()}/{config['expected_chunks']} chunks cached",
                        flush=True,
                    )
                if max_new_chunks is not None and new >= max_new_chunks:
                    break
        if pending:
            vectors = embedder.embed(
                [r["text"] for _, r in pending],
                titles=[r.get("title") for _, r in pending],
            )
            store.put_batch(pending, vectors)
            new += len(pending)
    except Exception as failure:
        # Only controlled error messages may be persisted. Unexpected errors are
        # identified by class; provider/library messages could contain secrets.
        error = (
            str(failure)
            if isinstance(failure, EmbeddingError)
            else type(failure).__name__
        )
        raise
    finally:
        count = store.count()
        report = progress(
            "complete"
            if count == config["expected_chunks"] and error is None
            else "partial",
            error,
        )
        write_json(directory / "config.json", config)
        write_json(directory / "report.json", report)
        store.close()
        print(json.dumps(report, indent=2), flush=True)
    return directory


def model_arguments(parser):
    parser.add_argument(
        "--model", choices=["bge", "qwen", "jina", "gemini"], default="bge"
    )
    parser.add_argument("--dimensions", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--runtime", choices=["torch", "onnx"], default="torch")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--free-tier-confirmed", action="store_true")
    parser.add_argument("--request-budget", type=int, default=100)
    parser.add_argument("--requests-per-minute", type=int, default=15)


def adapter_from_args(args):
    if args.model == "gemini":
        return create_embedder(
            args.model,
            args.dimensions,
            free_tier_confirmed=args.free_tier_confirmed,
            request_budget=args.request_budget,
            requests_per_minute=args.requests_per_minute,
        )
    return create_embedder(
        args.model,
        args.dimensions,
        runtime=args.runtime,
        device=args.device,
        threads=args.threads,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chunks-dir",
        type=Path,
        default=ROOT / "data/processed/techqa/chunks/d116966770a2af165b87",
    )
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-new-chunks", type=int)
    model_arguments(parser)
    args = parser.parse_args()
    try:
        build_embeddings(
            args.chunks_dir,
            adapter_from_args(args),
            args.output_root,
            args.batch_size or (32 if args.model == "gemini" else 8),
            args.max_new_chunks,
        )
    except EmbeddingError as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
