import unittest
from unittest.mock import patch

import httpx
import openai

from gui_agents.s2.core.engine import AzureOpenAIEmbeddingEngine, OpenAIEmbeddingEngine


class TestEmbeddingRetries(unittest.TestCase):
    def test_embedding_retry_policy(self):
        for engine in (
            OpenAIEmbeddingEngine(api_key="test"),
            AzureOpenAIEmbeddingEngine(
                api_key="test",
                api_version="2024-10-21",
                endpoint_url="https://example.invalid",
            ),
        ):
            for status, error in (
                (400, openai.BadRequestError),
                (401, openai.AuthenticationError),
                (503, openai.InternalServerError),
            ):
                with self.subTest(provider=type(engine).__name__, status=status):
                    attempts = []

                    def send(client, request, **kwargs):
                        attempts.append(request.url.path)
                        return httpx.Response(
                            status, request=request, json={"error": {"message": "test"}}
                        )

                    def bounded_sleep(seconds):
                        if len(attempts) >= 3:
                            self.fail("Embedding call exceeded the SDK retry budget")

                    with patch.object(httpx.Client, "send", send), patch(
                        "time.sleep", bounded_sleep
                    ):
                        with self.assertRaises(error):
                            engine.get_embeddings("example")
                    self.assertEqual(len(attempts), 3 if status == 503 else 1)
