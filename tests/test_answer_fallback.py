"""Exercise the LiteLLM response boundary without external provider calls."""

import json
import unittest
from types import SimpleNamespace

import httpx
from openai import OpenAI
from tokenizers import Tokenizer, models, pre_tokenizers

from app.answer_flow import AnswerFlow


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        self.tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        self.hit = {
            "text": "Restart the service after updating the port.",
            "source_filename": "guide.txt",
            "title": "Service guide",
        }
        self.controls = {
            "query_head_tokens": 480, "candidate_chunks": 100,
            "max_candidate_chunks": 1000, "exact_search": True, "context_token_budget": 2048,
        }
        self.retriever = SimpleNamespace(search=lambda *args, **kwargs: {"hits": [self.hit]})
        self.answered = {
            "status": "answered",
            "claims": [{"text": self.hit["text"], "source": 1, "quote": self.hit["text"]}],
        }

    def flow(self, primary, fallback=None, enable_fallback=True):
        def handler(request):
            payload = json.loads(request.content)
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertEqual(payload["response_format"], {"type": "json_object"})
            self.calls.append(payload)
            result = primary if payload["model"] == "support-primary" else fallback
            if result == "timeout":
                raise httpx.ReadTimeout("simulated provider timeout", request=request)
            if isinstance(result, int):
                return httpx.Response(result, json={"error": {"message": "simulated provider error"}})
            return httpx.Response(200, json={
                "id": "fixture", "object": "chat.completion", "created": 0,
                "model": "gemini-3.5-flash-lite" if payload["model"] == "support-primary" else "qwen/qwen3.8-27b",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": json.dumps(result)}}],
            })
        client = OpenAI(
            base_url="http://fixture/v1", api_key="sk-fixture", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        self.addCleanup(client.close)
        return AnswerFlow(
            self.retriever, self.tokenizer, self.controls, client, "support-primary",
            "support-fallback" if enable_fallback else None,
        )

    def test_rate_limit_and_timeout_fall_back_once_with_same_evidence(self):
        for error, reason in ((429, "rate_limit"), ("timeout", "timeout"), (503, "http_503")):
            with self.subTest(error=error):
                self.calls.clear()
                answer = self.flow(error, self.answered).answer("What should I do?")
                self.assertEqual(answer.status, "answered")
                self.assertEqual(answer.fallback_reason, reason)
                self.assertEqual(answer.generation_model, "qwen/qwen3.8-27b")
                self.assertEqual(answer.citations[0].filename, "guide.txt")
                self.assertEqual([p["model"] for p in self.calls], ["support-primary", "support-fallback"])
                self.assertEqual(self.calls[0]["messages"], self.calls[1]["messages"])

    def test_primary_abstention_and_nonretryable_errors_remain_final(self):
        for result, status in ((self.answered, "answered"), ({"status": "abstained", "claims": []}, "abstained"),
                               (400, "service_error"), (401, "service_error"), (403, "service_error")):
            with self.subTest(result=result):
                self.calls.clear()
                answer = self.flow(result, self.answered).answer("What should I do?")
                self.assertEqual(answer.status, status)
                self.assertEqual(len(self.calls), 1)
                self.assertIsNone(answer.fallback_reason)

    def test_fallback_failure_does_not_loop(self):
        answer = self.flow(429, 503).answer("What should I do?")
        self.assertEqual(answer.status, "service_error")
        self.assertEqual(answer.fallback_reason, "rate_limit")
        self.assertEqual(len(self.calls), 2)

    def test_fixed_provider_evaluation_disables_fallback(self):
        answer = self.flow(429, self.answered, enable_fallback=False).answer("What should I do?")
        self.assertEqual(answer.status, "service_error")
        self.assertEqual(len(self.calls), 1)


if __name__ == "__main__":
    unittest.main()
