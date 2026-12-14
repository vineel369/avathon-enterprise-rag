"""Update the README with completed top-20 reranker development results."""

import json
from statistics import mean

from scripts.evaluation.evaluate_reranker import RUN, TOP
from scripts.indexing.build_embeddings import ROOT, read_chunks, write_json


def read_summary(directory):
    return json.loads((directory / "summary.json").read_text(encoding="utf-8"))


def main():
    baseline_dir = ROOT / "results/phase4" / RUN
    dense = read_summary(baseline_dir)
    dense_rows = {row["id"]: row for row in read_chunks(baseline_dir / "per_query.jsonl")}
    dense_audit = {row["id"]: row for row in read_chunks(baseline_dir / "evidence_audit_sample_20.jsonl")}
    dense_exact = sum(row["exact_answer_containment_diagnostic"] for row in dense_audit.values())
    results = baseline_dir / "rerank"
    lines = [
        "Both reranker variants use the same 100 frozen development questions and the existing "
        "98,241-point BGE ONNX collection with fixed v1 at 384/64. Each reranker scores the "
        "first 20 dense chunks. The remaining chunks keep dense order, then source IDs are "
        "deduplicated for scoring and context is packed with the original 2,048-token budget.",
        "",
        "| Variant | Recall@5 | Precision@5 | MRR | Mean / P95 query time | Mean / P95 rerank time | Warm reranker RSS increase | Exact answer containment |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Dense baseline | {dense['metrics']['recall@5']:.2f} | "
        f"{dense['metrics']['precision@5']:.3f} | {dense['metrics']['mrr']:.4f} | "
        f"{dense['latency_mean_seconds']:.3f} / {dense['latency_p95_seconds']:.3f} s | "
        f"— | — | {dense_exact}/20 |",
    ]
    details = []
    comparisons = {}
    gte_candidates = None
    for key, label in (("gte", "GTE ModernBERT Base (quantized ONNX)"), ("bge", "BGE Reranker Base (FP32 ONNX)")):
        directory = results / key
        if not (directory / "summary.json").is_file():
            lines.append(f"| {label} | Pending | — | — | — | — | — | — |")
            continue
        summary = read_summary(directory)
        if summary["state"] != "complete":
            lines.append(f"| {label} | In progress | — | — | — | — | — | — |")
            continue
        rows = {row["id"]: row for row in read_chunks(directory / "per_query.jsonl")}
        audit = {row["id"]: row for row in read_chunks(directory / "evidence_audit.jsonl")}
        if set(rows) != set(dense_rows) or set(audit) != set(dense_audit):
            raise ValueError(f"{key} has different question or audit IDs")
        candidates = {qid: row["dense_top20_chunk_ids"] for qid, row in rows.items()}
        if key == "gte":
            gte_candidates = candidates
        elif gte_candidates is not None:
            same_candidates = sum(candidates[qid] == gte_candidates[qid] for qid in rows)
            details.append(f"- The two live runs had identical ordered top-20 dense chunks on {same_candidates}/100 questions.")
        metrics = summary["metrics"]
        latency = summary["latency_seconds"]
        exact = sum(row["exact_answer_containment_diagnostic"] for row in audit.values())
        recall_deltas = {
            qid: row["metrics"]["recall@5"] - dense_rows[qid]["metrics"]["recall@5"]
            for qid, row in rows.items()
        }
        gained = sum(delta > 0 for delta in recall_deltas.values())
        lost = sum(delta < 0 for delta in recall_deltas.values())
        lines.append(
            f"| {label} | {metrics['recall@5']:.2f} | {metrics['precision@5']:.3f} | "
            f"{metrics['mrr']:.4f} | {latency['total_seconds']['mean']:.3f} / {latency['total_seconds']['p95']:.3f} s | "
            f"{latency['rerank_seconds']['mean']:.3f} / {latency['rerank_seconds']['p95']:.3f} s | "
            f"{summary['warm_reranker_rss_increase_bytes'] / 2**20:.1f} MiB | {exact}/20 |"
        )
        matches = summary["dense_source_rankings_matching_saved"]
        candidate_recall = summary["candidate_source_recall_at_20_chunks"]
        details.append(
            f"- **{label}.** The top {TOP} dense chunks contained {candidate_recall:.0%} of "
            f"labeled sources on average. Recall@5 improved on {gained} questions and declined "
            f"on {lost}. The live dense ranking matched the saved ranking on {matches}/100 "
            f"questions. During this run, dense retrieval alone averaged "
            f"{latency['dense_seconds']['mean']:.3f} s with P95 {latency['dense_seconds']['p95']:.3f} s."
        )
        if summary.get("queries_resumed"):
            details.append(f"  The latency aggregate includes {summary['queries_resumed']} queries saved before the process resumed.")
        comparisons[key] = {
            "recall_at_5_delta": mean(recall_deltas.values()),
            "recall_improved_questions": gained,
            "recall_declined_questions": lost,
            "exact_answer_containment": exact,
            "audit_questions": len(audit),
        }
    lines += [
        "",
        *details,
        "",
        "MRR uses unique sources from the full bounded dense candidate list. Query latency "
        "includes encoding, Qdrant retrieval and reranking, and excludes model loading, "
        "context packing and generation. Reranker timings use CPU ONNX Runtime with four "
        "threads per encoder, batches of four pairs and a 512-token pair limit. Warm RSS "
        "increase is a process snapshot after loading and warming the reranker. Both variants "
        "reuse the same Qdrant index.",
        "",
        "The exact answer containment column uses the same 20 development questions as the "
        "dense evidence audit. It measures literal overlap in packed passages. The dense "
        "manual evidence audit remains 12/20. Reranker evidence support requires separate "
        "judgment of the saved contexts. The comparison covers development questions.",
        "",
        "Reproduce with `python -m scripts.evaluation.evaluate_reranker --reranker gte` or "
        "`--reranker bge` after making the pinned model files available under "
        "`data/models/rerank/`. Per-query scores, model provenance and sampled contexts are "
        f"in `results/phase4/{RUN}/rerank/`.",
        "",
        "Model artifacts: [GTE ModernBERT Base quantized ONNX (Apache 2.0)]"
        "(https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base/blob/204bdd4d405882a9e8ca9452c223fc49f02e8451/onnx/model_quantized.onnx) "
        "and [BGE Reranker Base ONNX (MIT)]"
        "(https://huggingface.co/BAAI/bge-reranker-base/blob/5804651/onnx/model.onnx).",
    ]
    write_json(results / "comparison.json", comparisons)
    readme = ROOT / "README.md"
    current = readme.read_text(encoding="utf-8")
    start = "<!-- reranker-results:start -->"
    end = "<!-- reranker-results:end -->"
    section = "\n".join([start, "### Full-corpus top-20 reranker comparison", "", *lines, end])
    if start in current:
        before, rest = current.split(start, 1)
        _, after = rest.split(end, 1)
        updated = before + section + after
    else:
        updated = current.rstrip() + "\n\n" + section + "\n"
    readme.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
