"""Score dense retrieval on frozen answerable IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

from scripts.chunking.build_chunks import load_tokenizer
from scripts.indexing.build_embeddings import (
    ROOT,
    adapter_from_args,
    file_hash,
    model_arguments,
    read_chunks,
    write_json,
)
from scripts.indexing.dense_retrieval import DenseRetriever
from scripts.indexing.embedders import EmbeddingError
from scripts.indexing.index_qdrant import local_client


def answerable_records(root, split):
    splits = json.loads((root / "splits.json").read_text(encoding="utf-8"))
    records = list(read_chunks(root / "evaluation" / f"{split}.jsonl"))
    expected = set(splits[split])
    if not records or len(records) != len(expected) or {r["id"] for r in records} != expected:
        raise ValueError(f"{split} manifest does not match frozen IDs")
    if set(splits["development_answerable"] + splits.get("development_unanswerable", [])) & set(
        splits["test_answerable"] + splits["test_unanswerable"]
    ):
        raise ValueError("Development/held-out split overlap")
    if any(
        row["is_impossible"] or row["issues"] or not row["gold_document_ids"]
        for row in records
    ):
        raise ValueError(f"{split} manifest contains invalid labels")
    return records


def development_records(root, selected_ids=None):
    all_records = answerable_records(root, "development_answerable")
    if selected_ids is None:
        return all_records
    selected = set(selected_ids)
    if not selected or not selected <= {row["id"] for row in all_records}:
        raise ValueError("Screening question selection is not a subset of frozen development IDs")
    records = [row for row in all_records if row["id"] in selected]
    if {row["id"] for row in records} != selected:
        raise ValueError("Screening question selection contains an unavailable development ID")
    return records


def screening_subset(embedding_dir):
    report = json.loads((Path(embedding_dir) / "report.json").read_text(encoding="utf-8"))
    chunks_dir = Path(report["chunks_directory"])
    config = json.loads((chunks_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("artifact_type") != "development_model_screen_subset":
        return None
    question_ids = json.loads((chunks_dir / "selected_question_ids.json").read_text(encoding="utf-8"))["question_ids"]
    return {"chunk_directory": str(chunks_dir), "selection": config["selection"], "question_ids": question_ids}


def bounded_text(text, tokenizer, maximum):
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if len(encoded.ids) <= maximum:
        return text, False, len(encoded.ids)
    # Same source prefix for every model; never silently use model-specific cuts.
    return text[: encoded.offsets[maximum - 1][1]], True, len(encoded.ids)


def pack_context(hits, tokenizer, budget):
    selected = []
    tokens = 0
    for hit in hits:
        count = len(tokenizer.encode(hit["text"], add_special_tokens=False).ids)
        if tokens + count > budget:
            break
        selected.append(hit)
        tokens += count
    return selected, tokens


def evaluate(
    embedding_dir,
    client,
    embedder,
    corpus_root=None,
    output_root=None,
    controls=None,
    tokenizer_path=None,
    question_ids=None,
    audit_all=False,
    held_out=False,
):
    from scripts.evaluation.retrieval_metrics import retrieval_scores_at_k

    corpus_root = Path(corpus_root or ROOT / "data/processed/techqa")
    controls = controls or json.loads(
        (ROOT / "config/dense_experiment.json").read_text(encoding="utf-8")
    )
    screening = screening_subset(embedding_dir)
    split = "test_answerable" if held_out else "development_answerable"
    run_id = Path(embedding_dir).name
    tokenizer_path = tokenizer_path or ROOT / controls["evaluation_tokenizer"]
    output = Path(output_root or ROOT / "results/phase4") / run_id
    if held_out:
        freeze = json.loads((ROOT / "config/chunk_screen_selection.json").read_text(encoding="utf-8"))
        if (
            freeze.get("full_corpus_embedding_run_id") != run_id
            or freeze.get("status") != "project_configuration_frozen"
            or freeze.get("retrieval_mode") != "dense"
            or freeze.get("reranking_enabled") is not False
            or screening is not None
            or question_ids is not None
        ):
            raise ValueError("Held-out scoring requires the frozen full-corpus dense configuration")
        development = json.loads(
            (ROOT / "results/phase4" / run_id / "config.json").read_text(encoding="utf-8")
        )
        if (
            controls != development["controls"]
            or embedder.provenance() != development["embedding"]
            or file_hash(tokenizer_path) != development["evaluation_tokenizer_sha256"]
            or file_hash(corpus_root / "splits.json") != development["splits_sha256"]
        ):
            raise ValueError("Held-out settings differ from the verified full-corpus development run")
        output /= "held_out"
        previous = output / "summary.json"
        if previous.exists() and json.loads(previous.read_text(encoding="utf-8"))["state"] == "complete":
            raise ValueError(f"Completed held-out results already exist: {output}")
    if screening and question_ids is not None:
        if set(question_ids) != set(screening["question_ids"]):
            raise ValueError("Requested IDs must match the embedding subset's frozen questions")
    if screening:
        question_ids = screening["question_ids"]
    records = answerable_records(corpus_root, split) if held_out else development_records(corpus_root, question_ids)
    tokenizer = load_tokenizer(tokenizer_path)
    retriever = DenseRetriever(embedding_dir, client, embedder)
    audit_ids = {r["id"] for r in records} if audit_all else {
        r["id"]
        for r in sorted(
            records,
            key=lambda r: hashlib.sha256(
                (controls["evidence_audit_seed"] + r["id"]).encode()
            ).hexdigest(),
        )[: controls["evidence_audit_size"]]
    }
    output.mkdir(parents=True, exist_ok=True)
    run = {
        "embedding_run_id": Path(embedding_dir).name,
        "controls": controls,
        "evaluation_tokenizer_sha256": file_hash(tokenizer_path),
        "development_manifest_sha256": file_hash(
            corpus_root / "evaluation/development_answerable.jsonl"
        ),
        "splits_sha256": file_hash(corpus_root / "splits.json"),
        "corpus_version": retriever.config["corpus_version"],
        "embedding": retriever.config["embedding"],
        "queries_expected": len(records),
        "screening_subset": screening,
    }
    if question_ids is not None:
        run["question_ids"] = sorted(question_ids)
    if audit_all:
        run["audit_all"] = True
    if held_out:
        run.update(
            split=split,
            reranking_enabled=False,
            evaluation_manifest_sha256=file_hash(corpus_root / "evaluation" / f"{split}.jsonl"),
        )
    write_json(output / "config.json", run)
    results = []
    # Immutable scoring outputs per complete run; a failed run is explicitly partial.
    try:
        with (
            (output / "per_query.jsonl").open("w", encoding="utf-8") as stream,
            (output / "evidence_audit.jsonl").open("w", encoding="utf-8") as audit,
        ):
            for record in records:
                question, truncated, original_tokens = bounded_text(
                    record["question"], tokenizer, controls["query_head_tokens"]
                )
                retrieved = retriever.search(
                    question,
                    controls["candidate_chunks"],
                    controls["max_candidate_chunks"],
                    exact=controls["exact_search"],
                )
                source_ids = retrieved["source_ids"]
                if len(source_ids) < max(controls["source_k"]):
                    raise ValueError(
                        "Dense search could not supply five unique sources within frozen candidate bound"
                    )
                metrics = {}
                for k in controls["source_k"]:
                    score = retrieval_scores_at_k(
                        source_ids, set(record["gold_document_ids"]), k
                    )
                    metrics.update(
                        {key: value for key, value in score.items() if key != "mrr"}
                    )
                metrics["mrr"] = retrieval_scores_at_k(
                    source_ids, set(record["gold_document_ids"]), len(source_ids)
                )["mrr"]
                context, context_tokens = pack_context(
                    retrieved["hits"], tokenizer, controls["context_token_budget"]
                )
                row = {
                    "id": record["id"],
                    "question_used": question,
                    "query_truncated": truncated,
                    "original_query_tokens": original_tokens,
                    "metrics": metrics,
                    "retrieved_source_ids": source_ids,
                    "gold_source_ids": record["gold_document_ids"],
                    "context_chunk_ids": [hit["chunk_id"] for hit in context],
                    "context_tokens": context_tokens,
                    "candidate_limit_used": retrieved["candidate_limit_used"],
                    "query_embedding_seconds": retrieved["query_embedding_seconds"],
                    "retrieval_seconds": retrieved["retrieval_seconds"],
                    "total_seconds": retrieved["total_seconds"],
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if record["id"] in audit_ids:
                    evidence = {
                        "embedding_run_id": Path(embedding_dir).name,
                        "id": record["id"],
                        "question": record["question"],
                        "reference_answer": record["answer"],
                        "context": context,
                        "evidence_supported": None,
                        "review_notes": "",
                        "exact_answer_containment_diagnostic": record["answer"]
                        .strip()
                        .casefold()
                        in "\n".join(hit["text"] for hit in context).casefold(),
                    }
                    audit.write(json.dumps(evidence, ensure_ascii=False) + "\n")
                    audit.flush()
                results.append(row)
                print(f"{split}: {len(results)}/{len(records)} queries", flush=True)
    finally:
        summary = {
            "state": "complete" if len(results) == len(records) else "partial",
            "queries_scored": len(results),
            "queries_expected": len(records),
            "split": split,
            "held_out_scored": held_out and bool(results),
            "screening_subset": screening is not None,
            "metrics": {
                key: statistics.mean(row["metrics"][key] for row in results)
                for key in results[0]["metrics"]
            }
            if results
            else {},
            "query_truncations": sum(row["query_truncated"] for row in results),
            "context_budget_tokens": controls["context_token_budget"],
            "latency_mean_seconds": statistics.mean(
                row["total_seconds"] for row in results
            )
            if results
            else None,
            "latency_p95_seconds": sorted(row["total_seconds"] for row in results)[
                min(len(results) - 1, int(len(results) * 0.95))
            ]
            if results
            else None,
            "mrr_cutoff": "ranked unique sources within bounded dense candidates",
            "evidence_coverage": None,
            "evidence_audit_ids": sorted(audit_ids),
            "final_winner": None,
            "note": "Screening metrics are not full-corpus final metrics; manual evidence audit and later hybrid confirmation are pending.",
        }
        if held_out:
            summary["reranking_enabled"] = False
            summary["note"] = "Frozen dense retrieval on held-out answerable questions. No generation scoring."
        write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--url", default="http://localhost:6333")
    parser.add_argument("--local-path", type=Path)
    parser.add_argument("--question-ids-file", type=Path)
    parser.add_argument("--audit-all", action="store_true")
    parser.add_argument("--held-out", action="store_true", help="Score the frozen full-corpus dense configuration")
    model_arguments(parser)
    args = parser.parse_args()
    question_ids = None
    if args.question_ids_file:
        selection = json.loads(args.question_ids_file.read_text(encoding="utf-8"))
        question_ids = selection["question_ids"]
        if not isinstance(question_ids, list) or not all(isinstance(q, str) for q in question_ids):
            parser.error("question_ids must be a list of strings")
        if not question_ids or len(set(question_ids)) != len(question_ids):
            parser.error("question_ids must be nonempty and unique")
    client = local_client(args.url, args.local_path)
    try:
        print(
            json.dumps(
                evaluate(
                    args.embedding_dir,
                    client,
                    adapter_from_args(args),
                    question_ids=question_ids,
                    audit_all=args.audit_all,
                    held_out=args.held_out,
                ),
                indent=2,
            )
        )
    except EmbeddingError as error:
        parser.exit(2, str(error) + "\n")
    finally:
        client.close()


if __name__ == "__main__":
    main()
