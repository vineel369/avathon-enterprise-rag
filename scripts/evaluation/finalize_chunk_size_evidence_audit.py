"""Record reviewed full-screen evidence judgments for fixed-v1 size runs."""

import argparse
import json
from pathlib import Path


RUBRIC = (
    "Review only the packed passages. Mark supported when the material claims of "
    "the dataset reference are supported, including by paraphrase; partial evidence "
    "is insufficient. Reference support is distinct from whether the reference "
    "answers the user question."
)

DECISIONS = {
    "13f677016b80cc2632a3": {
        "DEV_Q110": "The packed passages omit the connection-pool purge procedure.",
        "DEV_Q234": "The packed passages show the permission error but omit the permission change and retry instructions.",
        "DEV_Q235": "The CVE passage ends before the temporal score and CVSS vector.",
        "DEV_Q268": "The packed APAR passages omit fix pack 8.5.5.9.",
        "TRAIN_Q076": "The CVE passage ends before the temporal score and CVSS vector.",
        "TRAIN_Q116": "The packed passages omit the stale OSGi-cache explanation.",
        "TRAIN_Q244": "The CVE passage ends before the environmental score and CVSS vector.",
        "TRAIN_Q299": "The packed passages do not establish the V8.0 combined WebSphere and SDK fix-pack policy.",
        "TRAIN_Q324": "The relevant CVE passage ends before the temporal score and CVSS vector.",
        "TRAIN_Q343": "The packed bulletins do not establish the referenced affected-version statement for the requested vulnerability.",
        "TRAIN_Q400": "The relevant CVE passage cuts off the full CVSS vector.",
        "TRAIN_Q403": "The relevant CVE passage ends before the CVSS vector.",
        "TRAIN_Q423": "The packed procedure cuts off before the SQL command, restart, and fallback restore step.",
        "TRAIN_Q511": "The packed bulletin omits the requested CVE entry and severity details.",
        "TRAIN_Q526": "The packed Rhapsody feature table stops before the ReporterPlus availability row.",
        "TRAIN_Q596": "The packed passages omit the referenced Fix Central download listing.",
    },
    "624ba8e5d4b610a79dbc": {
        "DEV_Q110": "The packed passages omit the connection-pool purge procedure.",
        "DEV_Q234": "The packed passages show the permission error but omit the permission change and retry instructions.",
        "TRAIN_Q116": "The packed passages omit the stale OSGi-cache explanation.",
        "TRAIN_Q215": "The packed bulletins omit the cited CVE-2017-1194 bulletin and link.",
        "TRAIN_Q299": "The packed passages do not establish the V8.0 combined WebSphere and SDK fix-pack policy.",
        "TRAIN_Q511": "The relevant CVE passage cuts off before the temporal score and CVSS vector.",
        "TRAIN_Q596": "The packed passages omit the referenced Fix Central download listing.",
    },
}

SUPPORTED_PARAPHRASES = {
    "13f677016b80cc2632a3": {
        "TRAIN_Q512": ([0, 1, 2], "The packed passages together cover the required files, dropins location, restart, and verification."),
        "TRAIN_Q586": ([0, 1, 3], "The packed passages include the session commands and complete persistent system.cfg procedure."),
        "TRAIN_Q595": ([0, 2, 3], "The packed passages together cover the three MQ SSL mutual-authentication steps."),
    },
    "624ba8e5d4b610a79dbc": {
        "TRAIN_Q526": ([0, 3], "The table header and ReporterPlus row establish its unavailability in 64-bit version 8.1.2."),
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id", choices=DECISIONS)
    args = parser.parse_args()
    directory = Path("results/phase4") / args.run_id
    path = directory / "evidence_audit_50.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 50 or len({row["id"] for row in rows}) != 50:
        raise ValueError("Expected 50 unique rows")
    if any(row["evidence_supported"] is not None for row in rows):
        raise ValueError("Audit already contains judgments")
    for row in rows:
        question_id = row["id"]
        answer = row["reference_answer"]
        matches = [chunk for chunk in row["context"] if answer in chunk["text"]]
        if question_id in DECISIONS[args.run_id]:
            if matches:
                raise ValueError(f"Negative judgment conflicts with full reference: {question_id}")
            row["evidence_supported"] = False
            row["review_notes"] = DECISIONS[args.run_id][question_id]
            row["supporting_chunk_ids"] = []
        elif question_id in SUPPORTED_PARAPHRASES[args.run_id]:
            indices, note = SUPPORTED_PARAPHRASES[args.run_id][question_id]
            row["evidence_supported"] = True
            row["review_notes"] = note
            row["supporting_chunk_ids"] = [row["context"][i]["chunk_id"] for i in indices]
        elif matches:
            row["evidence_supported"] = True
            row["review_notes"] = "The packed passage contains the full reference text."
            row["supporting_chunk_ids"] = [chunk["chunk_id"] for chunk in matches]
        else:
            raise ValueError(f"Missing reviewed decision: {question_id}")
    supported = sum(row["evidence_supported"] for row in rows)
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["full_screen_evidence_audit"] = {
        "file": path.name,
        "questions": 50,
        "supported": supported,
        "coverage": supported / 50,
        "context_budget_tokens": summary["context_budget_tokens"],
        "rubric": RUBRIC,
    }
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{args.run_id}: {supported}/50 evidence-supported")


if __name__ == "__main__":
    main()
