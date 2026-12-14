"""Allowlisted local/free embedding adapters. Secrets never enter provenance/logs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class EmbeddingError(RuntimeError):
    """Safe operational error; never wrap provider responses or credentials."""


def load_specs():
    return json.loads(
        (ROOT / "config/embedding_models.json").read_text(encoding="utf-8")
    )


def secret_from_env_file(name="GEMINI_API_KEY", path=None):
    value = os.environ.get(name)
    if not value:
        path = path or ROOT / ".env"
        if path.exists():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                key, separator, candidate = line.partition("=")
                if separator and key.strip() == name:
                    value = candidate.strip().strip("\"'")
                    break
    if not value or value.startswith("CHANGE_ME"):
        raise EmbeddingError("Gemini API key is not configured; no request made")
    return value


def normalize_vectors(values, dimensions, expected_rows):
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.shape != (expected_rows, dimensions) or not np.isfinite(matrix).all():
        raise EmbeddingError(
            "Embedding response has invalid dimensions or non-finite values"
        )
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise EmbeddingError("Embedding response contains a zero vector")
    return matrix / norms


class BaseEmbedder:
    def __init__(self, name, dimensions=None):
        specs = load_specs()
        if name not in specs:
            raise ValueError(
                "Only the configured free embedding shortlist is permitted"
            )
        self.name, self.spec = name, specs[name]
        self.dimensions = dimensions or self.spec["dimensions"][0]
        if self.dimensions not in self.spec["dimensions"]:
            raise ValueError("Unsupported output dimensions for this candidate")

    def format_texts(self, texts, kind, titles=None):
        if kind not in {"query", "document"}:
            raise ValueError("Embedding kind must be query or document")
        if kind == "query":
            return [self.spec["query_prefix"] + text for text in texts]
        if self.spec["backend"] == "gemini_free":
            titles = titles or [None] * len(texts)
            if len(titles) != len(texts):
                raise ValueError("Title count differs from document count")
            return [
                f"title: {title or 'none'} | text: {text}"
                for title, text in zip(titles, texts, strict=True)
            ]
        return texts

    def provenance(self):
        names = ["numpy"]
        if isinstance(self, LocalEmbedder):
            names += ["torch", "transformers", "tokenizers", "huggingface-hub"]
        elif isinstance(self, OnnxBGEEmbedder):
            names += ["onnxruntime", "tokenizers", "huggingface-hub"]
        packages = {package: importlib.metadata.version(package) for package in names}
        return {
            "adapter_version": "1",
            "candidate": self.name,
            **self.spec,
            "dimensions": self.dimensions,
            "normalization": "l2",
            "distance": "cosine",
            "precision": "float32",
            "packages": packages,
        }


class LocalEmbedder(BaseEmbedder):
    def __init__(self, name, dimensions=None, device="cpu", threads=4, cache_dir=None):
        super().__init__(name, dimensions)
        if self.spec["backend"] != "local":
            raise ValueError("Local adapter cannot call hosted APIs")
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch, self.device, self.threads = torch, device, threads
        self.cache_dir = cache_dir or ROOT / "data/models"
        kwargs = {
            "revision": self.spec["revision"],
            "cache_dir": str(self.cache_dir),
            "trust_remote_code": self.spec.get("trust_remote_code", False),
        }
        self.tokenizer = AutoTokenizer.from_pretrained(self.spec["model"], **kwargs)
        self.tokenizer.padding_side = "right"
        # Fail on incompatible remote code rather than silently loading vanilla BERT.
        self.model = (
            AutoModel.from_pretrained(
                self.spec["model"], use_safetensors=True, dtype=torch.float32, **kwargs
            )
            .to(device)
            .eval()
        )

    def provenance(self):
        return {
            **super().provenance(),
            "device": self.device,
            "threads": self.threads,
            "truncation": "disabled_error_on_overflow",
        }

    def embed(self, texts, kind="document", titles=None):
        formatted = self.format_texts(texts, kind, titles)
        encoded = self.tokenizer(
            formatted, padding=True, truncation=False, return_tensors="pt"
        )
        lengths = encoded["attention_mask"].sum(dim=1)
        if bool((lengths > self.spec["max_tokens"]).any()):
            raise EmbeddingError(
                "Complete formatted input exceeds model limit; no truncation performed"
            )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with self.torch.inference_mode():
            hidden = self.model(**encoded).last_hidden_state
            mask = encoded["attention_mask"]
            if self.spec["pooling"] == "cls":
                vectors = hidden[:, 0]
            elif self.spec["pooling"] == "last":
                # Our tokenizer uses right padding; index each last non-padding token.
                indices = mask.sum(dim=1) - 1
                vectors = hidden[
                    self.torch.arange(len(texts), device=self.device), indices
                ]
            else:
                expanded = mask.unsqueeze(-1).to(hidden.dtype)
                vectors = (hidden * expanded).sum(1) / expanded.sum(1).clamp(min=1)
            values = vectors.float().cpu().numpy()
        return normalize_vectors(values, self.dimensions, len(texts))


class OnnxBGEEmbedder(BaseEmbedder):
    """Explicitly versioned quantized BGE execution for constrained CPUs."""

    def __init__(
        self, name="bge", dimensions=None, device="cpu", threads=4, cache_dir=None
    ):
        if name != "bge" or device != "cpu":
            raise ValueError("The configured ONNX artifact supports BGE on CPU only")
        super().__init__(name, dimensions)
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from tokenizers import Tokenizer

        artifact = self.spec["onnx_artifact"]
        cache_dir = str(cache_dir or ROOT / "data/models")

        def cached_download(repository, filename, revision):
            try:
                return hf_hub_download(
                    repository,
                    filename,
                    revision=revision,
                    cache_dir=cache_dir,
                    local_files_only=True,
                )
            except LocalEntryNotFoundError:
                return hf_hub_download(
                    repository, filename, revision=revision, cache_dir=cache_dir
                )

        weights = cached_download(
            artifact["repository"], artifact["file"], artifact["revision"]
        )
        tokenizer_file = cached_download(
            self.spec["model"], "tokenizer.json", self.spec["revision"]
        )
        self.tokenizer = Tokenizer.from_file(tokenizer_file)
        self.tokenizer.no_truncation()
        self.tokenizer.enable_padding(
            pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]"
        )
        self.threads = threads
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(
            weights, sess_options=options, providers=["CPUExecutionProvider"]
        )
        digest = hashlib.sha256()
        with Path(weights).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        self.weights_sha256 = digest.hexdigest()

    def provenance(self):
        return {
            **super().provenance(),
            "runtime": "onnxruntime",
            "device": "cpu",
            "threads": self.threads,
            "precision": "Qdrant-quantized-ONNX-float32-output",
            "weights_sha256": self.weights_sha256,
            "truncation": "disabled_error_on_overflow",
        }

    def embed(self, texts, kind="document", titles=None):
        encoded = self.tokenizer.encode_batch(
            self.format_texts(texts, kind, titles), add_special_tokens=True
        )
        if any(sum(row.attention_mask) > self.spec["max_tokens"] for row in encoded):
            raise EmbeddingError(
                "Complete formatted input exceeds model limit; no truncation performed"
            )
        inputs = {
            "input_ids": np.array([row.ids for row in encoded], dtype=np.int64),
            "attention_mask": np.array(
                [row.attention_mask for row in encoded], dtype=np.int64
            ),
            "token_type_ids": np.array(
                [row.type_ids for row in encoded], dtype=np.int64
            ),
        }
        output = self.session.run(
            None,
            {entry.name: inputs[entry.name] for entry in self.session.get_inputs()},
        )[0]
        values = output[:, 0] if output.ndim == 3 else output
        return normalize_vectors(values, self.dimensions, len(texts))


class GeminiFreeEmbedder(BaseEmbedder):
    def __init__(
        self,
        dimensions=768,
        *,
        free_tier_confirmed=False,
        request_budget=100,
        requests_per_minute=15,
        api_key=None,
        opener=None,
        sleeper=time.sleep,
    ):
        super().__init__("gemini", dimensions)
        if not free_tier_confirmed:
            raise EmbeddingError(
                "Billing-disabled free-tier confirmation is required; no request made"
            )
        if request_budget < 1 or requests_per_minute < 1:
            raise ValueError("Positive request budget and rate limit are required")
        self._key = api_key or secret_from_env_file()
        self._opener = opener or urllib.request.urlopen
        self._sleep, self.budget, self.rpm = (
            sleeper,
            request_budget,
            requests_per_minute,
        )
        self.calls, self._last_call = 0, None

    def provenance(self):
        return {
            **super().provenance(),
            "free_tier_confirmed": True,
            "input_validation": "conservative_utf8_byte_bound_8000",
            "transport": "standard_sync_embedContent_or_batchEmbedContents",
            "hosted_revision_pinning": "unavailable; API model ID and run time recorded",
        }

    def embed(self, texts, kind="document", titles=None):
        formatted = self.format_texts(texts, kind, titles)
        if not 1 <= len(formatted) <= 100:
            raise EmbeddingError(
                "Standard Gemini synchronous requests require 1..100 inputs"
            )
        if any(len(text.encode("utf-8")) > 8000 for text in formatted):
            raise EmbeddingError(
                "Formatted Gemini input exceeds conservative byte bound; no request made"
            )
        requests = [
            {
                "model": "models/gemini-embedding-2",
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": self.dimensions,
            }
            for text in formatted
        ]
        batch = len(requests) > 1
        method = "batchEmbedContents" if batch else "embedContent"
        payload = {"requests": requests} if batch else requests[0]
        for attempt in range(3):
            if self.calls >= self.budget:
                raise EmbeddingError(
                    "Gemini request budget exhausted; resume with a new explicit budget"
                )
            if self._last_call is not None:
                self._sleep(
                    max(0, 60 / self.rpm - (time.monotonic() - self._last_call))
                )
            request = urllib.request.Request(
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:"
                + method,
                data=json.dumps(payload).encode(),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": self._key,
                },
            )
            self.calls += 1
            self._last_call = time.monotonic()
            try:
                with self._opener(request, timeout=60) as response:
                    body = json.load(response)
                values = (
                    [row["values"] for row in body["embeddings"]]
                    if batch
                    else [body["embedding"]["values"]]
                )
                return normalize_vectors(values, self.dimensions, len(texts))
            except urllib.error.HTTPError as error:
                status = error.code
                if status == 429:
                    raise EmbeddingError(
                        "Gemini quota/rate limit reached (HTTP 429); progress retained"
                    ) from None
                if status not in {500, 502, 503, 504} or attempt == 2:
                    raise EmbeddingError(
                        f"Gemini request failed (HTTP {status}); no provider fallback"
                    ) from None
                self._sleep(2**attempt)
            except (urllib.error.URLError, TimeoutError):
                if attempt == 2:
                    raise EmbeddingError(
                        "Gemini connection failed after bounded retries"
                    ) from None
                self._sleep(2**attempt)
            except (ValueError, KeyError, TypeError):
                raise EmbeddingError(
                    "Gemini returned an invalid embedding response"
                ) from None


def create_embedder(name, dimensions=None, runtime="torch", **kwargs):
    if name == "gemini":
        return GeminiFreeEmbedder(dimensions or 768, **kwargs)
    if runtime == "onnx":
        return OnnxBGEEmbedder(name, dimensions, **kwargs)
    return LocalEmbedder(name, dimensions, **kwargs)
