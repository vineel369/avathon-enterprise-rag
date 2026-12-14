"""Compare a local ONNX cross-encoder against the frozen full-corpus dense run."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import onnxruntime as ort
import psutil
from tokenizers import Tokenizer

from scripts.evaluation.run_evaluation import bounded_text, development_records, pack_context
from scripts.indexing.build_embeddings import ROOT, file_hash, read_chunks, write_json
from scripts.indexing.dense_retrieval import DenseRetriever
from scripts.indexing.embedders import create_embedder
from scripts.indexing.index_qdrant import local_client

RUN = "5048e25fc593545dcbf1"
TOP = 20
THREADS = 4
BATCH_SIZE = 4
MODELS = {
    "gte": (
        "Alibaba-NLP/gte-reranker-modernbert-base",
        "204bdd4d405882a9e8ca9452c223fc49f02e8451",
        "onnx/model_quantized.onnx",
        "ecc6a0ae67cee3d898167802383112d9185ca9250e07bd5d1fa65019b050179d",
        "Apache-2.0",
    ),
    "bge": (
        "BAAI/bge-reranker-base",
        "5804651",
        "onnx/model.onnx",
        "15b9a8c3da82eddf263df571281166e00e9308fe19d077084b642ebfcaf06d2b",
        "MIT",
    ),
}


class CrossEncoder:
    def __init__(self, weights, tokenizer_path):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=512)
        padding = self.tokenizer.padding
        if padding is None:
            padding = {"pad_id": self.tokenizer.token_to_id("<pad>"), "pad_token": "<pad>"}
        if padding["pad_id"] is None:
            raise ValueError("Expected a padding token in the published tokenizer")
        self.tokenizer.enable_padding(
            pad_id=padding["pad_id"], pad_token=padding["pad_token"]
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        self.session = ort.InferenceSession(
            str(weights), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def score(self, question, passages):
        result = []
        for start in range(0, len(passages), BATCH_SIZE):
            pairs = [(question, text) for text in passages[start:start + BATCH_SIZE]]
            encodings = self.tokenizer.encode_batch(pairs)
            fields = {
                "input_ids": [row.ids for row in encodings],
                "attention_mask": [row.attention_mask for row in encodings],
                "token_type_ids": [row.type_ids for row in encodings],
            }
            inputs = {
                item.name: np.asarray(
                    fields[item.name], dtype=np.int32 if item.type == "tensor(int32)" else np.int64
                )
                for item in self.session.get_inputs()
            }
            logits = self.session.run(["logits"], inputs)[0].reshape(-1)
            if len(logits) != len(pairs) or not np.isfinite(logits).all():
                raise ValueError("Expected one finite relevance score per query–passage pair")
            result.extend(logits.tolist())
        return result


def timing(rows, field):
    values = sorted(row[field] for row in rows)
    return {"mean": mean(values), "p95": values[min(len(values) - 1, int(len(values) * .95))]}


def main():
    from scripts.evaluation.retrieval_metrics import retrieval_scores_at_k

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reranker", choices=MODELS, required=True)
    parser.add_argument("--resume", action="store_true", help="Reuse a saved sequential query prefix")
    args = parser.parse_args()
    model, revision, model_file, sha256, license_id = MODELS[args.reranker]
    model_dir = ROOT / "data/models/rerank" / args.reranker
    weights = model_dir / model_file
    tokenizer_path = model_dir / "tokenizer.json"
    if file_hash(weights) != sha256:
        raise ValueError("Reranker weights do not match the published SHA-256")

    baseline_dir = ROOT / "results/phase4" / RUN
    baseline = json.loads((baseline_dir / "config.json").read_text(encoding="utf-8"))
    baseline_summary = json.loads((baseline_dir / "summary.json").read_text(encoding="utf-8"))
    controls = baseline["controls"]
    corpus = ROOT / "data/processed/techqa"
    evaluation_tokenizer = ROOT / controls["evaluation_tokenizer"]
    for path, key in (
        (corpus / "splits.json", "splits_sha256"),
        (corpus / "evaluation/development_answerable.jsonl", "development_manifest_sha256"),
        (evaluation_tokenizer, "evaluation_tokenizer_sha256"),
    ):
        if file_hash(path) != baseline[key]:
            raise ValueError(f"Frozen baseline input changed: {path}")
    records = development_records(corpus)
    dense_rows = {row["id"]: row for row in read_chunks(baseline_dir / "per_query.jsonl")}
    if len(records) != 100 or set(dense_rows) != {row["id"] for row in records}:
        raise ValueError("Expected the same 100 questions as the full-corpus dense run")
    audit_ids = {row["id"] for row in read_chunks(baseline_dir / "evidence_audit_sample_20.jsonl")}
    tokenizer = Tokenizer.from_file(str(evaluation_tokenizer))
    process = psutil.Process()
    embedder = create_embedder("bge", runtime="onnx", device="cpu", threads=THREADS)
    embedder.embed(["How do I resolve a connection error?"], kind="query")
    rss_before = process.memory_info().rss
    reranker = CrossEncoder(weights, tokenizer_path)
    reranker.score("How do I resolve a connection error?", ["Check the connection settings."])
    warm_rss = process.memory_info().rss

    output = baseline_dir / "rerank" / args.reranker
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    per_query = output / "per_query.jsonl"
    audit_path = output / "evidence_audit.jsonl"
    if args.resume and per_query.exists():
        rows = list(read_chunks(per_query))
        if [row["id"] for row in rows] != [record["id"] for record in records[:len(rows)]]:
            raise ValueError("Saved queries are not a prefix of the frozen development run")
        audited = {row["id"] for row in read_chunks(audit_path)} if audit_path.exists() else set()
        if {row["id"] for row in rows} & audit_ids != audited:
            raise ValueError("Saved evidence rows do not match the saved query prefix")
    resumed_queries = len(rows)
    mode = "a" if resumed_queries else "w"
    write_json(output / "summary.json", {"state": "running", "queries_expected": len(records)})
    client = local_client("http://localhost:6333", None)
    try:
        retriever = DenseRetriever(ROOT / "data/indexes/embeddings" / RUN, client, embedder)
        with (
            per_query.open(mode, encoding="utf-8") as stream,
            audit_path.open(mode, encoding="utf-8") as audit,
        ):
            for record in records[resumed_queries:]:
                question, _, _ = bounded_text(record["question"], tokenizer, controls["query_head_tokens"])
                original = dense_rows[record["id"]]
                gold = set(record["gold_document_ids"])
                if question != original["question_used"] or gold != set(original["gold_source_ids"]):
                    raise ValueError(f"Question or relevance mismatch: {record['id']}")
                dense = retriever.search(
                    question, controls["candidate_chunks"], controls["max_candidate_chunks"],
                    exact=controls["exact_search"],
                )
                head, tail = dense["hits"][:TOP], dense["hits"][TOP:]
                start = perf_counter()
                scores = reranker.score(question, [hit["text"] for hit in head])
                reordered = [
                    {**head[i], "reranker_score": scores[i]}
                    for i in sorted(range(len(head)), key=scores.__getitem__, reverse=True)
                ] + tail
                source_ids = list(dict.fromkeys(hit["source_id"] for hit in reordered))
                rerank_seconds = perf_counter() - start
                recalled = len(gold & {hit["source_id"] for hit in head}) / len(gold)
                metrics = retrieval_scores_at_k(source_ids, gold, 5)
                metrics["mrr"] = retrieval_scores_at_k(source_ids, gold, len(source_ids))["mrr"]
                context, tokens = pack_context(reordered, tokenizer, controls["context_token_budget"])
                row = {
                    "id": record["id"],
                    "metrics": metrics,
                    "candidate_source_recall_at_20_chunks": recalled,
                    "dense_sources_match_saved": dense["source_ids"] == original["retrieved_source_ids"],
                    "retrieved_source_ids": source_ids,
                    "gold_source_ids": record["gold_document_ids"],
                    "dense_top20_chunk_ids": [hit["chunk_id"] for hit in head],
                    "reranked_top20_chunk_ids": [hit["chunk_id"] for hit in reordered[:TOP]],
                    "context_chunk_ids": [hit["chunk_id"] for hit in context],
                    "context_tokens": tokens,
                    "dense_seconds": dense["total_seconds"],
                    "rerank_seconds": rerank_seconds,
                    "total_seconds": dense["total_seconds"] + rerank_seconds,
                    "rss_bytes": process.memory_info().rss,
                }
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                if record["id"] in audit_ids:
                    answer = record["answer"]
                    audit.write(json.dumps({
                        "id": record["id"], "reference_answer": answer, "context": context,
                        "question": record["question"],
                        "evidence_supported": None,
                        "exact_answer_containment_diagnostic": (
                            answer.strip().casefold() in "\n".join(hit["text"] for hit in context).casefold()
                        ),
                    }, ensure_ascii=False) + "\n")
                    audit.flush()
                rows.append(row)
                print(f"{args.reranker}: {len(rows)}/{len(records)}", flush=True)
    finally:
        client.close()

    summary = {
        "state": "complete",
        "queries_scored": len(rows),
        "queries_resumed": resumed_queries,
        "split": "development_answerable",
        "held_out_scored": False,
        "embedding_run_id": RUN,
        "development_manifest_sha256": baseline["development_manifest_sha256"],
        "reranker": {"model": model, "revision": revision, "file": model_file, "license": license_id,
                     "weights_sha256": sha256, "tokenizer_sha256": file_hash(tokenizer_path),
                     "onnxruntime": ort.__version__, "cpu_threads": THREADS, "batch_size": BATCH_SIZE,
                     "max_pair_tokens": 512, "weights_bytes": weights.stat().st_size},
        "reranked_chunks": TOP,
        "tail_policy": "retain dense order for chunks below the top 20",
        "mrr_cutoff": baseline_summary["mrr_cutoff"],
        "metrics": {key: mean(row["metrics"][key] for row in rows) for key in rows[0]["metrics"]},
        "candidate_source_recall_at_20_chunks": mean(row["candidate_source_recall_at_20_chunks"] for row in rows),
        "dense_source_rankings_matching_saved": sum(row["dense_sources_match_saved"] for row in rows),
        "latency_seconds": {field: timing(rows, field) for field in ("dense_seconds", "rerank_seconds", "total_seconds")},
        "warm_reranker_rss_increase_bytes": warm_rss - rss_before,
        "max_post_query_process_rss_bytes": max(row["rss_bytes"] for row in rows),
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
