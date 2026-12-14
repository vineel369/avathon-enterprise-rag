"""Free-only enforcement, resumability, vector-space isolation and local Qdrant integration."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import urllib.error

import numpy as np
from qdrant_client import QdrantClient

from scripts.indexing.build_embeddings import (
    build_embeddings,
    canonical,
    file_hash,
    write_json,
)
from scripts.indexing.dense_retrieval import DenseRetriever
from scripts.indexing.embedders import (
    BaseEmbedder,
    EmbeddingError,
    GeminiFreeEmbedder,
    normalize_vectors,
)
from scripts.indexing.index_qdrant import index_embeddings, local_client, point_id


class FixtureEmbedder(BaseEmbedder):
    """Deterministic test-only vectors; never a production candidate or benchmark."""

    def __init__(self):
        super().__init__("bge")
        self.calls = 0

    def embed(self, texts, kind="document", titles=None):
        self.calls += 1
        values = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.split():
                values[
                    i, int(hashlib.sha256(word.encode()).hexdigest()[:6], 16) % 767
                ] += 1
        return normalize_vectors(values, self.dimensions, len(texts))


def fixture_chunks(root):
    directory = root / "fixture-chunks"
    directory.mkdir()
    config = {
        "strategy": "fixed",
        "strategy_version": "1",
        "corpus_version": "fixture-corpus",
    }
    rows = []
    for i, text in enumerate(["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]):
        rows.append(
            {
                "chunk_id": str(i),
                "configuration_id": directory.name,
                "corpus_version": "fixture-corpus",
                "source_id": text,
                "source_filename": f"{text}.txt",
                "title": text,
                "text": text,
                "content_hash": hashlib.sha256(text.encode()).hexdigest(),
            }
        )
    (directory / "chunks.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    write_json(directory / "config.json", config)
    write_json(
        directory / "report.json",
        {
            "configuration_id": directory.name,
            "chunks": len(rows),
            "chunks_sha256": file_hash(directory / "chunks.jsonl"),
        },
    )
    return directory


class Phase4Tests(unittest.TestCase):
    def workspace_temp(self):
        root = Path(__file__).resolve().parents[1] / "data/.test-tmp"
        root.mkdir(exist_ok=True)
        return tempfile.TemporaryDirectory(dir=root)

    def test_resume_reuse_and_complete_index_gate(self):
        with self.workspace_temp() as temporary:
            root = Path(temporary)
            chunks = fixture_chunks(root)
            adapter = FixtureEmbedder()
            directory = build_embeddings(
                chunks, adapter, root / "vectors", 2, max_new_chunks=2
            )
            self.assertEqual(
                json.loads((directory / "report.json").read_text())["state"], "partial"
            )
            client = QdrantClient(":memory:")
            try:
                with self.assertRaises(ValueError):
                    index_embeddings(directory, client)
                build_embeddings(chunks, adapter, root / "vectors", 2)
                calls = adapter.calls
                build_embeddings(chunks, adapter, root / "vectors", 2)
                self.assertEqual(calls, adapter.calls)
                report = index_embeddings(directory, client, 2)
                index_embeddings(directory, client, 2)
                self.assertEqual(
                    client.count(report["collection"], exact=True).count, 6
                )
                found = DenseRetriever(directory, client, adapter).search("alpha", 6, 6)
                self.assertEqual(found["source_ids"][0], "alpha")
                self.assertEqual(found["hits"][0]["chunk_id"], "0")
                incompatible = FixtureEmbedder()
                incompatible.spec = {**incompatible.spec, "revision": "changed"}
                with self.assertRaises(ValueError):
                    DenseRetriever(directory, client, incompatible)
                self.assertEqual(
                    point_id(directory.name, "0"), point_id(directory.name, "0")
                )
            finally:
                client.close()

    def test_failed_batch_persists_successful_progress(self):
        class Failing(FixtureEmbedder):
            def embed(self, texts, kind="document", titles=None):
                if self.calls:
                    raise EmbeddingError("simulated interruption")
                return super().embed(texts, kind, titles)

        with self.workspace_temp() as temporary:
            root = Path(temporary)
            chunks = fixture_chunks(root)
            with self.assertRaises(EmbeddingError):
                build_embeddings(chunks, Failing(), root / "vectors", 2)
            directory = next((root / "vectors").iterdir())
            self.assertEqual(
                json.loads((directory / "report.json").read_text())["completed_chunks"],
                2,
            )
            build_embeddings(chunks, FixtureEmbedder(), root / "vectors", 2)
            self.assertEqual(
                json.loads((directory / "report.json").read_text())["state"], "complete"
            )

    def test_vector_validation(self):
        for invalid in [np.zeros((1, 3)), [[float("nan"), 1, 2]], [[1, 2]]]:
            with self.assertRaises(EmbeddingError):
                normalize_vectors(invalid, 3, 1)
        vector = normalize_vectors([[3, 4, 0]], 3, 1)
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1)

    def test_allowlist_and_local_only_qdrant(self):
        with self.assertRaises(ValueError):
            BaseEmbedder("paid-provider")
        with self.assertRaises(ValueError):
            BaseEmbedder("bge", 1536)
        with self.assertRaises(ValueError):
            local_client("https://cloud.example.com")

    def test_gemini_requires_confirmation_and_preserves_key_secrecy(self):
        with self.assertRaises(EmbeddingError):
            GeminiFreeEmbedder(api_key="fixture-secret")
        seen = []

        def opener(request, timeout):
            seen.append(request)
            return io.BytesIO(json.dumps({"embedding": {"values": [1] * 768}}).encode())

        adapter = GeminiFreeEmbedder(
            free_tier_confirmed=True,
            api_key="fixture-secret",
            request_budget=2,
            opener=opener,
            sleeper=lambda _: None,
        )
        values = adapter.embed(["safe fixture"], titles=["Example"])
        self.assertEqual(values.shape, (1, 768))
        self.assertNotIn("fixture-secret", canonical(adapter.provenance()))
        self.assertNotIn("fixture-secret", seen[0].full_url)
        self.assertEqual(
            json.loads(seen[0].data)["content"]["parts"][0]["text"],
            "title: Example | text: safe fixture",
        )
        self.assertEqual(json.loads(seen[0].data)["outputDimensionality"], 768)
        self.assertEqual(
            adapter.format_texts(["why"], "query"),
            ["task: question answering | query: why"],
        )

    def test_gemini_quota_budget_and_overflow_stop_without_fallback(self):
        calls = []

        def quota(request, timeout):
            calls.append(1)
            raise urllib.error.HTTPError(
                request.full_url, 429, "fixture-secret", {}, None
            )

        adapter = GeminiFreeEmbedder(
            free_tier_confirmed=True,
            api_key="fixture-secret",
            opener=quota,
            sleeper=lambda _: None,
        )
        with self.assertRaises(EmbeddingError) as failure:
            adapter.embed(["safe fixture"])
        self.assertEqual(len(calls), 1)
        self.assertNotIn("fixture-secret", str(failure.exception))
        with self.assertRaises(EmbeddingError):
            adapter.embed(["word" * 3000])
        self.assertEqual(len(calls), 1)
        adapter.budget = adapter.calls
        with self.assertRaises(EmbeddingError):
            adapter.embed(["safe fixture"])
        self.assertEqual(len(calls), 1)

    def test_gemini_sync_batch_preserves_individual_vectors(self):
        def opener(request, timeout):
            self.assertTrue(request.full_url.endswith(":batchEmbedContents"))
            payload = json.loads(request.data)
            self.assertEqual(len(payload["requests"]), 2)
            self.assertNotIn("fixture-secret", request.data.decode())
            return io.BytesIO(
                json.dumps(
                    {
                        "embeddings": [
                            {"values": [1, 0] + [0] * 766},
                            {"values": [0, 1] + [0] * 766},
                        ]
                    }
                ).encode()
            )

        adapter = GeminiFreeEmbedder(
            free_tier_confirmed=True, api_key="fixture-secret", opener=opener
        )
        values = adapter.embed(["first", "second"])
        self.assertEqual(adapter.calls, 1)
        self.assertEqual(values[0, 0], 1)
        self.assertEqual(values[1, 1], 1)

    def test_evaluation_reads_only_frozen_development_manifest(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from scripts.evaluation.run_evaluation import evaluate

        with self.workspace_temp() as temporary:
            root = Path(temporary)
            adapter = FixtureEmbedder()
            vectors = build_embeddings(
                fixture_chunks(root), adapter, root / "vectors", 2
            )
            corpus = root / "corpus"
            qa_dir = corpus / "evaluation"
            qa_dir.mkdir(parents=True)
            labels = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]
            rows = [
                {
                    "id": f"dev-{label}",
                    "question": label,
                    "answer": label,
                    "gold_document_ids": [label],
                    "is_impossible": False,
                    "issues": [],
                }
                for label in labels
            ]
            (qa_dir / "development_answerable.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            (qa_dir / "test_answerable.jsonl").write_text("DO NOT READ HELD-OUT DATA")
            write_json(
                corpus / "splits.json",
                {
                    "development_answerable": [r["id"] for r in rows],
                    "test_answerable": ["held-out"],
                    "test_unanswerable": [],
                },
            )
            tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
            tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
            tokenizer.save(str(root / "tokenizer.json"))
            controls = json.loads(
                (
                    Path(__file__).resolve().parents[1] / "config/dense_experiment.json"
                ).read_text()
            )
            client = QdrantClient(":memory:")
            try:
                index_embeddings(vectors, client, 2)
                summary = evaluate(
                    vectors,
                    client,
                    adapter,
                    corpus,
                    root / "scores",
                    controls,
                    root / "tokenizer.json",
                )
                self.assertEqual(summary["queries_scored"], 6)
                self.assertEqual(summary["metrics"]["recall@5"], 1)
                self.assertEqual(summary["metrics"]["mrr"], 1)
                self.assertFalse(summary["held_out_scored"])
                self.assertIsNone(summary["evidence_coverage"])
                self.assertIsNone(summary["final_winner"])
            finally:
                client.close()

    def test_superseded_chunks_are_rejected_before_embedding(self):
        with self.workspace_temp() as temporary:
            root = Path(temporary)
            chunks = fixture_chunks(root)
            write_json(
                chunks / "config.json",
                {"strategy": "structure", "strategy_version": "1"},
            )
            with self.assertRaises(ValueError):
                build_embeddings(chunks, FixtureEmbedder(), root / "vectors")


if __name__ == "__main__":
    unittest.main()
