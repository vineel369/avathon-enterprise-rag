"""Print reference and same-source packed passages for non-verbatim audit rows."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--filename", default="evidence_audit_50.jsonl")
    args = parser.parse_args()
    path = Path("results/phase4") / args.run_id / args.filename
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if args.ids and row["id"] not in args.ids:
            continue
        answer = row["reference_answer"]
        packed = "\n".join(c["text"] for c in row["context"])
        if not args.ids and answer in packed:
            continue
        print(f"\n### {row['id']} {row['question'][:120]}")
        if args.compact:
            print("ANSWER:", answer[:320].replace("\n", " "))
            for answer_line in answer.splitlines():
                if answer_line.strip() and answer_line.strip() not in packed:
                    print("MISSING:", answer_line[:100])
            for i, chunk in enumerate(row["context"][:3]):
                print(f"CHUNK {i} {chunk['source_filename']} {chunk['chunk_id'][:12]}: {chunk['text'][-100:]}")
            continue
        print("ANSWER:", answer)
        for i, chunk in enumerate(row["context"]):
            print(f"CHUNK {i} {chunk['source_filename']} {chunk['chunk_id'][:12]}:\n{chunk['text']}")


if __name__ == "__main__":
    main()
