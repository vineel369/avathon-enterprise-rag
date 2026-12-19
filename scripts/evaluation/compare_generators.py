"""Freeze development passages, then compare fixed generator routes through LiteLLM."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
from math import ceil
import os
from statistics import mean
from time import perf_counter, sleep

from openai import OpenAI

from app.answer_flow import AnswerFlow, SYSTEM_PROMPT
from scripts.chunking.build_chunks import load_tokenizer
from scripts.evaluation.run_evaluation import bounded_text, pack_context
from scripts.indexing.build_embeddings import ROOT, file_hash, read_chunks, write_json
from scripts.indexing.dense_retrieval import DenseRetriever
from scripts.indexing.embedders import create_embedder
from scripts.indexing.index_qdrant import local_client


OUTPUT = ROOT / "results/generation-screen"
MODELS = {
    "gemini": "support-primary",
    "gpt-oss-20b": "evaluation-groq-20b",
    "gpt-oss-120b": "evaluation-groq-120b",
    "qwen-27b": "evaluation-groq-qwen-27b",
}
STRICT_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "support_answer", "strict": True,
        "schema": {
            "type": "object", "additionalProperties": False,
            "properties": {
                "status": {"type": "string", "enum": ["answered", "abstained"]},
                "claims": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False,
                    "properties": {"text": {"type": "string"}, "source": {"type": "integer"}, "quote": {"type": "string"}},
                    "required": ["text", "source", "quote"],
                }},
            },
            "required": ["status", "claims"],
        },
    },
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare():
    if (OUTPUT / "manifest.json").exists():
        raise ValueError("Comparison manifest already exists; reuse it without retrieving again")
    selection = read_json(ROOT / "config/chunk_screen_selection.json")
    if selection["retrieval_mode"] != "dense" or selection["reranking_enabled"]:
        raise ValueError("Expected frozen dense retrieval")
    run_id = selection["full_corpus_embedding_run_id"]
    base = ROOT / "results/phase4" / run_id
    controls = read_json(ROOT / selection["retrieval_protocol_config"])
    saved_config = read_json(base / "config.json")
    corpus = ROOT / "data/processed/techqa"
    if controls != saved_config["controls"] or file_hash(corpus / "splits.json") != saved_config["splits_sha256"]:
        raise ValueError("Frozen development controls or split changed")
    splits = read_json(corpus / "splits.json")
    dev_answerable = set(splits["development_answerable"])
    dev_unanswerable = set(splits["development_unanswerable"])
    held_out = set(splits["test_answerable"] + splits["test_unanswerable"])
    if (dev_answerable | dev_unanswerable) & held_out:
        raise ValueError("Development and held-out IDs overlap")
    sample = list(read_chunks(base / "evidence_audit_sample_20.jsonl"))
    if len(sample) != 20 or len({row["id"] for row in sample}) != 20 or any(
        row["id"] not in dev_answerable or row["embedding_run_id"] != run_id for row in sample
    ):
        raise ValueError("Expected the existing deterministic 20-question evidence audit")
    records = [
        {"id": row["id"], "question": row["question"], "reference": row["reference_answer"],
         "answerable": True, "baseline_evidence_supported": row["evidence_supported"],
         "context": row["context"]}
        for row in sample
    ]
    unanswerable = list(read_chunks(corpus / "evaluation/development_unanswerable.jsonl"))
    if len(unanswerable) != 20 or {row["id"] for row in unanswerable} != dev_unanswerable or any(
        not row["is_impossible"] for row in unanswerable
    ):
        raise ValueError("Expected all 20 frozen unanswerable development questions")
    tokenizer_path = ROOT / controls["evaluation_tokenizer"]
    if file_hash(tokenizer_path) != saved_config["evaluation_tokenizer_sha256"]:
        raise ValueError("Frozen tokenizer changed")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checkpoint = OUTPUT / "unanswerable-contexts.jsonl"
    cached = {row["id"]: row for row in read_chunks(checkpoint)} if checkpoint.exists() else {}
    if not set(cached) <= dev_unanswerable:
        raise ValueError("Unexpected question in context checkpoint")
    tokenizer = load_tokenizer(tokenizer_path)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    embedder = create_embedder("bge", runtime="onnx", device="cpu", threads=4)
    client = local_client(os.environ.get("QDRANT_URL", "http://localhost:6333"))
    try:
        retriever = DenseRetriever(ROOT / "data/indexes/embeddings" / run_id, client, embedder)
        for row in unanswerable:
            if row["id"] in cached:
                records.append(cached[row["id"]])
                continue
            query, _, _ = bounded_text(row["question"], tokenizer, controls["query_head_tokens"])
            hits = retriever.search(
                query, controls["candidate_chunks"], controls["max_candidate_chunks"], exact=controls["exact_search"], timeout=120
            )["hits"]
            context, _ = pack_context(hits, tokenizer, controls["context_token_budget"])
            records.append({"id": row["id"], "question": row["question"], "reference": row["answer"],
                            "answerable": False, "context": context})
            with checkpoint.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(records[-1], ensure_ascii=False) + "\n")
            print(f"Frozen context: {len(records)}/40", flush=True)
    finally:
        client.close()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "manifest.json", {
        "embedding_run_id": run_id, "controls": controls,
        "split_sha256": saved_config["splits_sha256"], "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "models": MODELS, "cases": records,
    })
    print(f"Prepared {len(records)} development cases.")


def summarize():
    manifest = read_json(OUTPUT / "manifest.json")
    evidence = {case["id"]: case["baseline_evidence_supported"] for case in manifest["cases"] if case["answerable"]}
    audit_path = OUTPUT / "unanswerable-evidence-audit.json"
    if audit_path.exists():
        audit = read_json(audit_path)["cases"]
        expected = {case["id"] for case in manifest["cases"] if not case["answerable"]}
        if {case["id"] for case in audit} != expected or len(audit) != len(expected):
            raise ValueError("Unanswerable evidence audit does not match frozen development cases")
        evidence.update({case["id"]: case["evidence_sufficient"] for case in audit})
    quality_path = OUTPUT / "answer-quality-audit.json"
    quality = read_json(quality_path)["judgments"] if quality_path.exists() else {}
    summary = {}
    for model in MODELS:
        path = OUTPUT / f"{model}.jsonl"
        if not path.exists():
            continue
        rows = list(read_chunks(path))
        answerable = [row for row in rows if row["answerable"]]
        unanswerable = [row for row in rows if not row["answerable"]]
        completed_answers = [row for row in rows if row["status"] == "answered"]
        judgments = [quality[row["id"]][model] for row in completed_answers if model in quality.get(row["id"], {})]
        invalid = [row for row in rows if row.get("validation_issue") == "invalid_citation"]
        latencies = sorted(row["seconds"] for row in rows)
        retry_path = OUTPUT / f"{model}-retries.jsonl"
        retries = list(read_chunks(retry_path)) if retry_path.exists() else []
        first_attempts = {row["id"]: row for row in rows}
        for event in retries:
            if event["attempt"] == 1:
                first_attempts[event["id"]] = event["previous"]
        first_latencies = sorted(row["seconds"] for row in first_attempts.values())
        summary[model] = {
            "cases_completed": len(rows), "cases_expected": len(manifest["cases"]),
            "answerable_answered": sum(row["status"] == "answered" for row in answerable),
            "answerable_total": len(answerable),
            "unanswerable_abstained": sum(row["status"] == "abstained" for row in unanswerable),
            "unanswerable_total": len(unanswerable),
            "service_errors": sum(row["status"] == "service_error" for row in rows),
            "first_attempt_service_errors": len({row["id"] for row in rows if row["status"] == "service_error"} | {event["id"] for event in retries}),
            "recovered_after_retry": len({event["id"] for event in retries if event["result"]["status"] != "service_error"}),
            "retry_requests": len(retries),
            "strict_schema_recovery_attempts": sum(event["attempt"] == 5 and event["result"].get("response_format") == "json_schema" for event in retries),
            "strict_schema_recovered": sum(event["attempt"] == 5 and event["result"].get("response_format") == "json_schema" and event["result"]["status"] != "service_error" for event in retries),
            "citation_valid_answers": len(completed_answers),
            "citation_invalid_answer_attempts": len(invalid),
            "mean_generation_seconds": mean(latencies) if latencies else None,
            "p95_generation_seconds": latencies[ceil(len(latencies) * .95) - 1] if latencies else None,
            "mean_first_attempt_seconds": mean(first_latencies) if first_latencies else None,
            "p95_first_attempt_seconds": first_latencies[ceil(len(first_latencies) * .95) - 1] if first_latencies else None,
            "answers_reviewed": len(judgments),
            "answers_correct": sum(judgment["correct"] for judgment in judgments),
            "answers_faithful": sum(judgment["faithful"] for judgment in judgments),
            "answers_correct_and_faithful": sum(judgment["correct"] and judgment["faithful"] for judgment in judgments),
            "faithfulness": sum(judgment["faithful"] for judgment in judgments) / len(judgments) if judgments else None,
            "answer_correctness": sum(judgment["correct"] for judgment in judgments) / len(judgments) if judgments else None,
            "evidence_appropriate_outcomes": sum(judgment["correct"] and judgment["faithful"] for judgment in judgments) + sum(row["status"] == "abstained" and evidence.get(row["id"]) is False for row in rows),
            "answerable_outcomes": outcome_breakdown(answerable, evidence),
            "unanswerable_outcomes": outcome_breakdown(unanswerable, evidence),
            "audited_evidence_cases": len(evidence),
            "evidence_sufficient_cases": sum(evidence.values()),
        }
    write_json(OUTPUT / "summary.json", summary)


def outcome_breakdown(rows, evidence):
    abstained = [row for row in rows if row["status"] == "abstained"]
    answered = [row for row in rows if row["status"] == "answered"]
    return {
        "processed": len(rows),
        "answered": len(answered),
        "abstained": len(abstained),
        "service_errors": sum(row["status"] == "service_error" for row in rows),
        "justified_abstentions": sum(evidence.get(row["id"]) is False for row in abstained),
        "missed_evidence_abstentions": sum(evidence.get(row["id"]) is True for row in abstained),
        "unreviewed_abstentions": sum(row["id"] not in evidence for row in abstained),
        "validation_triggered_abstentions": sum(bool(row.get("validation_issue")) for row in abstained),
        "answered_with_sufficient_evidence": sum(evidence.get(row["id"]) is True for row in answered),
        "answered_with_insufficient_evidence": sum(evidence.get(row["id"]) is False for row in answered),
    }


def save_results(path, rows):
    temporary = path.with_suffix(".jsonl.partial")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows.values():
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def generate_case(flow, case):
    start = perf_counter()
    answer = flow.answer_from_context(case["question"], case["context"])
    return {"id": case["id"], "answerable": case["answerable"], **asdict(answer), "seconds": perf_counter() - start,
            "max_completion_tokens": flow.max_completion_tokens, "response_format": flow.response_format["type"],
            "reasoning_effort": flow.reasoning_effort}


def retryable_result(row):
    reason = row.get("service_error_reason")
    return row["status"] == "service_error" and (
        reason in {None, "timeout", "connection_error", "rate_limit", "json_validate_failed", "incomplete_response", "invalid_response"}
        or reason.startswith("http_5")
    )


def run(model, spacing, max_retries=2):
    manifest = read_json(OUTPUT / "manifest.json")
    # Earlier manifests recorded GPT-OSS 20B under the former runtime alias.
    # Always replay that model through its dedicated route now that Qwen is selected.
    historical_models = {**MODELS, "gpt-oss-20b": "support-fallback"}
    if manifest["models"] not in (MODELS, historical_models) or manifest["prompt_sha256"] != hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest():
        raise ValueError("Generation configuration changed after freezing the comparison")
    credentials = dict(
        line.split("=", 1) for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    )
    key = os.getenv("GENERATION_EVAL_API_KEY") or credentials.get("GENERATION_EVAL_API_KEY")
    if not key:
        raise ValueError("Configure a scoped GENERATION_EVAL_API_KEY for the four model aliases")
    if model != "gemini" and not credentials.get("GROQ_API_KEY", "").strip():
        raise ValueError("Configure GROQ_API_KEY in .env before calling a Groq model")
    url = os.environ.get("LITELLM_BASE_URL", "http://localhost:4000").rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    path = OUTPUT / f"{model}.jsonl"
    results = {row["id"]: row for row in read_chunks(path)} if path.exists() else {}
    retry_path = OUTPUT / f"{model}-retries.jsonl"
    retry_counts = {}
    if retry_path.exists():
        for event in read_chunks(retry_path):
            results[event["id"]] = event["result"]
            retry_counts[event["id"]] = event["attempt"]
        save_results(path, results)
    with OpenAI(base_url=url, api_key=key, timeout=60, max_retries=0) as gateway:
        available = {entry.id for entry in gateway.models.list().data}
        if MODELS[model] not in available:
            raise ValueError(f"Gateway evaluation key lacks model {MODELS[model]}")
        flow = AnswerFlow(None, None, None, gateway, MODELS[model])
        repair_flow = AnswerFlow(None, None, None, gateway, MODELS[model], max_completion_tokens=4096)
        consecutive_errors = 0
        for case in manifest["cases"]:
            case_id = case["id"]
            if case_id not in results:
                results[case_id] = generate_case(flow, case)
                save_results(path, results)
                print(f"{model}: {len(results)}/40 ({results[case_id]['status']})", flush=True)
                sleep(max(0, spacing - results[case_id]["seconds"]))
            elif not retryable_result(results[case_id]):
                consecutive_errors = consecutive_errors + 1 if results[case_id]["status"] == "service_error" else 0
                continue
            while retryable_result(results[case_id]) and retry_counts.get(case_id, 0) < max_retries:
                previous = results[case_id]
                attempt = retry_counts.get(case_id, 0) + 1
                sleep(spacing * attempt)
                recovery = previous.get("service_error_reason") in {"json_validate_failed", "incomplete_response", "invalid_response"}
                if attempt == 5 and recovery and model.startswith("gpt-oss-"):
                    recovery_flow = AnswerFlow(None, None, None, gateway, MODELS[model], max_completion_tokens=4096,
                                               response_format=STRICT_RESPONSE_FORMAT, reasoning_effort="low")
                else:
                    recovery_flow = repair_flow if attempt > 2 and recovery else flow
                row = generate_case(recovery_flow, case)
                event = {"id": case_id, "attempt": attempt, "previous": previous, "result": row}
                with retry_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(event, ensure_ascii=False) + "\n")
                retry_counts[case_id] = attempt
                results[case_id] = row
                save_results(path, results)
                print(f"{model}: retry {attempt}/{max_retries} for {case_id} ({row['status']})", flush=True)
                sleep(max(0, spacing - row["seconds"]))
            consecutive_errors = consecutive_errors + 1 if results[case_id]["status"] == "service_error" else 0
            if consecutive_errors == 3:
                print(f"{model}: paused after three consecutive service errors", flush=True)
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--all", action="store_true", help="Run all four fixed-model routes with independent pacing")
    parser.add_argument("--spacing", type=float, default=45)
    parser.add_argument("--max-retries", type=int, choices=(2, 4, 5), default=2)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.model or args.all:
        if args.spacing < 45:
            parser.error("Use at least 45 seconds between requests for this free-tier screen.")
        if args.all:
            with ThreadPoolExecutor(max_workers=len(MODELS)) as executor:
                jobs = [executor.submit(run, model, args.spacing, args.max_retries) for model in MODELS]
                for job in jobs:
                    job.result()
        else:
            run(args.model, args.spacing, args.max_retries)
        summarize()
    else:
        summarize()


if __name__ == "__main__":
    main()
