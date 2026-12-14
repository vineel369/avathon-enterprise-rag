"""Record the deterministic 20-question manual full-corpus evidence audit."""

import hashlib
import json
from pathlib import Path


RUN_ID = "5048e25fc593545dcbf1"
RUN_DIR = Path("results/phase4") / RUN_ID
SEED = "phase4-development-v1"

# Judgments use only the saved packed passages. Exact containment is checked
# separately; a lexical miss can still support the reference by paraphrase.
DECISIONS = {
    "DEV_Q016": (False, "Resolver customization is mentioned, but the required deployment and configuration procedure is incomplete."),
    "DEV_Q067": (False, "The required wimconfig.xml timeout change and restart are absent from the packed evidence."),
    "DEV_Q206": (True, "Reference answer is contained in a packed passage."),
    "TRAIN_Q145": (True, "Reference answer is contained in a packed passage."),
    "TRAIN_Q261": (False, "Security reset guidance is related, but the reference's full set of stated causes is unsupported."),
    "TRAIN_Q286": (False, "No packed passage recommends the PI64816 patch."),
    "TRAIN_Q297": (True, "Reference answer is contained in a packed passage."),
    "TRAIN_Q299": (False, "Packed passages do not establish the V8.0 combined server and SDK fixpack policy."),
    "TRAIN_Q374": (False, "Packed passages do not support the Rhapsody external-element procedure."),
    "TRAIN_Q383": (True, "Reference answer is contained in a packed passage."),
    "TRAIN_Q400": (True, "Reference answer is contained in a packed passage."),
    "TRAIN_Q403": (False, "Packed bulletins do not support the CVE-2015-1890 claims and details."),
    "TRAIN_Q423": (True, "Reference answer is contained in a packed passage."),
    "TRAIN_Q455": (True, "Reference answer is contained in a packed passage."),
    "TRAIN_Q471": (True, "The PI69518 passage supports the post-upgrade group-search failure and command symptom."),
    "TRAIN_Q475": (True, "The DASH patch passage supports the missing JAR fix; the reference URL is malformed."),
    "TRAIN_Q511": (False, "The CVE passage is partial and does not support all reference claims and scores."),
    "TRAIN_Q544": (True, "The TEPS passage supports removal of the variable and service restart."),
    "TRAIN_Q573": (True, "Reference answer is contained in a packed passage."),
    "TRAIN_Q592": (True, "Reference answer is contained in a packed passage."),
}


def main():
    rows = [json.loads(line) for line in (RUN_DIR / "evidence_audit.jsonl").open(encoding="utf-8")]
    selected = sorted(rows, key=lambda r: hashlib.sha256((SEED + r["id"]).encode()).hexdigest())[:20]
    assert {r["id"] for r in selected} == set(DECISIONS)
    for row in selected:
        supported, note = DECISIONS[row["id"]]
        if row["exact_answer_containment_diagnostic"]:
            assert supported, row["id"]
        row["evidence_supported"] = supported
        row["review_notes"] = note
    output = RUN_DIR / "evidence_audit_sample_20.jsonl"
    with output.open("w", encoding="utf-8") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary_path = RUN_DIR / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    supported_count = sum(r["evidence_supported"] for r in selected)
    summary["evidence_coverage"] = supported_count / len(selected)
    summary["evidence_audit_sample"] = {
        "sample_size": len(selected),
        "supported": supported_count,
        "selection": "20 smallest SHA-256(seed + question ID) among 100 frozen development questions",
        "seed": SEED,
        "rubric": "Material claims of the reference must be supported by packed passages; partial support is insufficient.",
        "path": str(output).replace("\\", "/"),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{supported_count}/{len(selected)} supported; {output}")


if __name__ == "__main__":
    main()
