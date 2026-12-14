"""Download allowlisted local embedding-model snapshots without executing model code."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from scripts.indexing.embedders import ROOT, load_specs


LOCAL_MODELS = ("bge", "qwen", "jina")


def download_model(name: str, cache_dir: Path) -> dict:
    """Fetch a pinned model snapshot into the ignored Hugging Face cache."""
    specs = load_specs()
    if name not in LOCAL_MODELS:
        raise ValueError(f"Only local candidates may be downloaded: {', '.join(LOCAL_MODELS)}")
    spec = specs[name]
    path = snapshot_download(
        repo_id=spec["model"],
        revision=spec["revision"],
        cache_dir=str(cache_dir),
        # This only transfers bytes. trust_remote_code is never imported or executed here.
        local_files_only=True,
    )
    return {"candidate": name, "model": spec["model"], "revision": spec["revision"], "path": path, "cached": True}


def fetch_model(name: str, cache_dir: Path) -> dict:
    try:
        return download_model(name, cache_dir)
    except LocalEntryNotFoundError:
        specs = load_specs()
        spec = specs[name]
        path = snapshot_download(
            repo_id=spec["model"], revision=spec["revision"], cache_dir=str(cache_dir)
        )
        return {"candidate": name, "model": spec["model"], "revision": spec["revision"], "path": path,
                "cached": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=LOCAL_MODELS, default=list(LOCAL_MODELS))
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data/models")
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    results = [fetch_model(name, args.cache_dir) for name in args.models]
    print(json.dumps({"cache_dir": str(args.cache_dir), "models": results}, indent=2))


if __name__ == "__main__":
    main()
