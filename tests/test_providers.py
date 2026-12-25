import os
import unittest
from unittest.mock import patch, MagicMock
from gui_agents.s3.core.mllm import LMMAgent
from gui_agents.s3.core.engine import LMMEngineOpenAI, LMMEngineAnthropic
from gui_agents.utils import (
    anthropic_supports_temperature,
    extract_anthropic_text,
    extract_anthropic_thinking,
)


def _text_block(text):
    block = MagicMock()
    block.type = "text"
    block.text = text
    return block


def _thinking_block(thinking):
    block = MagicMock()
    block.type = "thinking"
    block.thinking = thinking
    return block


def _anthropic_response(*blocks):
    response = MagicMock()
    response.content = list(blocks)
    return response


class TestProviders(unittest.TestCase):
    def setUp(self):
        # Clear env vars before each test
        if "OLLAMA_HOST" in os.environ:
            del os.environ["OLLAMA_HOST"]
        if "DEEPSEEK_API_KEY" in os.environ:
            del os.environ["DEEPSEEK_API_KEY"]
        if "QWEN_API_KEY" in os.environ:
            del os.environ["QWEN_API_KEY"]
        if "DEEPSEEK_ENDPOINT_URL" in os.environ:
            del os.environ["DEEPSEEK_ENDPOINT_URL"]
        if "QWEN_ENDPOINT_URL" in os.environ:
            del os.environ["QWEN_ENDPOINT_URL"]

    def test_ollama_missing_config(self):
        """Test that Ollama raises ValueError if no endpoint is provided"""
        with self.assertRaises(ValueError) as cm:
            LMMAgent(engine_params={"engine_type": "ollama", "model": "llama3"})
        self.assertIn("Ollama endpoint must be provided", str(cm.exception))

    def test_ollama_valid_config_param(self):
        """Test Ollama init with base_url param"""
        agent = LMMAgent(
            engine_params={
                "engine_type": "ollama",
                "model": "llama3",
                "base_url": "http://example.com/v1",
            }
        )
        self.assertIsInstance(agent.engine, LMMEngineOpenAI)
        self.assertEqual(agent.engine.base_url, "http://example.com/v1")

    def test_ollama_valid_config_env(self):
        """Test Ollama init with OLLAMA_HOST env var"""
        with patch.dict(os.environ, {"OLLAMA_HOST": "http://env-host:11434"}):
            agent = LMMAgent(engine_params={"engine_type": "ollama", "model": "llama3"})
            self.assertIsInstance(agent.engine, LMMEngineOpenAI)
            # Check for /v1 addition
            self.assertEqual(agent.engine.base_url, "http://env-host:11434/v1")

    def test_deepseek_init(self):
        """Test DeepSeek initialization"""
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-test"}):
            agent = LMMAgent(
                engine_params={"engine_type": "deepseek", "model": "deepseek-coder"}
            )
            self.assertIsInstance(agent.engine, LMMEngineOpenAI)
            # Default URL
            self.assertEqual(agent.engine.base_url, "https://api.deepseek.com/v1")
            # (Note: engine.py logic resolves default at generate() time or if client created,
            # but init just stores what's passed. Let's verify prompt generation to ensure it doesn't crash on init)

    def test_qwen_init(self):
        """Test Qwen initialization"""
        with patch.dict(os.environ, {"QWEN_API_KEY": "sk-qwen"}):
            agent = LMMAgent(engine_params={"engine_type": "qwen", "model": "qwen-max"})
            self.assertIsInstance(agent.engine, LMMEngineOpenAI)
            self.assertEqual(
                agent.engine.base_url,
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            )

    def test_anthropic_supports_temperature(self):
        """Test temperature support detection for Anthropic models."""
        self.assertTrue(
            anthropic_supports_temperature("claude-sonnet-4-20250514")
        )
        self.assertTrue(
            anthropic_supports_temperature("claude-sonnet-4-5-20250929")
        )
        self.assertFalse(anthropic_supports_temperature("claude-sonnet-5"))
        self.assertFalse(
            anthropic_supports_temperature("claude-sonnet-5-20260301")
        )
        self.assertFalse(anthropic_supports_temperature("claude-opus-4-7"))
        self.assertFalse(anthropic_supports_temperature("claude-opus-4-8"))

    def test_extract_anthropic_text_skips_thinking_blocks(self):
        """Adaptive-thinking responses (thinking block first) must return text only."""
        response = _anthropic_response(
            _thinking_block("let me reason about this"),
            _text_block("the actual answer"),
        )
        self.assertEqual(extract_anthropic_text(response), "the actual answer")
        self.assertEqual(
            extract_anthropic_thinking(response), "let me reason about this"
        )

    def test_extract_anthropic_text_plain(self):
        """Plain text-only responses still return the text."""
        response = _anthropic_response(_text_block("hello"))
        self.assertEqual(extract_anthropic_text(response), "hello")

    @patch("gui_agents.s3.core.engine.Anthropic")
    def test_anthropic_sonnet_5_omits_temperature(self, mock_anthropic):
        """Sonnet 5 requests must not include temperature."""
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        mock_client.messages.create.return_value = _anthropic_response(
            _text_block("ok")
        )

        engine = LMMEngineAnthropic(model="claude-sonnet-5", api_key="test")
        messages = [
            {"content": [{"text": "system prompt"}]},
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        ]
        result = engine.generate(messages, temperature=0.0)

        _, kwargs = mock_client.messages.create.call_args
        self.assertNotIn("temperature", kwargs)
        self.assertEqual(result, "ok")

    @patch("gui_agents.s3.core.engine.Anthropic")
    def test_anthropic_sonnet_5_adaptive_thinking_response(self, mock_anthropic):
        """Sonnet 5 responses with a leading thinking block must not crash."""
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        mock_client.messages.create.return_value = _anthropic_response(
            _thinking_block("reasoning"),
            _text_block("final answer"),
        )

        engine = LMMEngineAnthropic(model="claude-sonnet-5", api_key="test")
        messages = [
            {"content": [{"text": "system prompt"}]},
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        ]
        result = engine.generate(messages, temperature=0.0)
        self.assertEqual(result, "final answer")

    @patch("gui_agents.s3.core.engine.Anthropic")
    def test_anthropic_sonnet_4_includes_temperature(self, mock_anthropic):
        """Sonnet 4 requests should still include temperature."""
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        mock_client.messages.create.return_value = _anthropic_response(
            _text_block("ok")
        )

        engine = LMMEngineAnthropic(model="claude-sonnet-4-20250514", api_key="test")
        messages = [
            {"content": [{"text": "system prompt"}]},
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
        ]
        engine.generate(messages, temperature=0.0)

        _, kwargs = mock_client.messages.create.call_args
        self.assertEqual(kwargs["temperature"], 0.0)


class TestAIMLAPIProvider(unittest.TestCase):
    BASE_URL = "https://api.aimlapi.com/v1"

    def setUp(self):
        self.env = patch.dict(os.environ, {"AIMLAPI_API_KEY": "aiml-test-key"})
        self.env.start()
        for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID"):
            os.environ.pop(name, None)

    def tearDown(self):
        self.env.stop()

    def _generate(self, handler, **engine_params):
        """Run one generate() call through the real OpenAI client with a mock transport."""
        import httpx
        from openai import OpenAI

        params = {"engine_type": "aimlapi", "model": "openai/gpt-6.1-sol"}
        params.update(engine_params)
        agent = LMMAgent(engine_params=params)
        http_client = httpx.Client(
            transport=httpx.MockTransport(handler), follow_redirects=True
        )

        def make_client(**kwargs):
            return OpenAI(http_client=http_client, max_retries=0, **kwargs)

        with patch("gui_agents.s3.core.engine.OpenAI", side_effect=make_client):
            return agent.engine.generate(
                [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
            )

    @staticmethod
    def _completion(text="ok"):
        import httpx

        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "openai/gpt-6.1-sol",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text},
                    }
                ],
            },
        )

    def test_aimlapi_init_defaults(self):
        agent = LMMAgent(
            engine_params={"engine_type": "aimlapi", "model": "openai/gpt-6.1-sol"}
        )
        self.assertIsInstance(agent.engine, LMMEngineOpenAI)
        self.assertEqual(agent.engine.base_url, self.BASE_URL)
        self.assertEqual(agent.engine.api_key, "aiml-test-key")

    def test_aimlapi_cli_empty_values(self):
        """The CLI passes empty strings when --model_url/--model_api_key are unset."""
        agent = LMMAgent(
            engine_params={
                "engine_type": "aimlapi",
                "model": "openai/gpt-6.1-sol",
                "base_url": "",
                "api_key": "",
            }
        )
        self.assertEqual(agent.engine.base_url, self.BASE_URL)
        self.assertEqual(agent.engine.api_key, "aiml-test-key")

    def test_aimlapi_missing_key(self):
        del os.environ["AIMLAPI_API_KEY"]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-openai"}):
            with self.assertRaises(ValueError) as cm:
                LMMAgent(engine_params={"engine_type": "aimlapi", "model": "m"})
        self.assertIn("AIMLAPI_API_KEY", str(cm.exception))

    def test_aimlapi_rejects_foreign_base_url(self):
        with self.assertRaises(ValueError) as cm:
            LMMAgent(
                engine_params={
                    "engine_type": "aimlapi",
                    "model": "m",
                    "base_url": "https://api.aimlapi.com.evil.example/v1",
                }
            )
        self.assertIn("only accepts base_url", str(cm.exception))

    def test_aimlapi_key_sent_only_to_aimlapi_host(self):
        seen = []

        def handler(request):
            seen.append(request)
            return self._completion("pong")

        self.assertEqual(self._generate(handler), "pong")
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].url.host, "api.aimlapi.com")
        self.assertEqual(seen[0].url.scheme, "https")
        self.assertEqual(seen[0].url.path, "/v1/chat/completions")
        self.assertEqual(seen[0].headers["authorization"], "Bearer aiml-test-key")

    def test_aimlapi_key_not_forwarded_on_redirect(self):
        import httpx

        seen = []

        def handler(request):
            seen.append(request)
            if request.url.host == "api.aimlapi.com":
                return httpx.Response(
                    307,
                    headers={"location": "https://other.example/v1/chat/completions"},
                )
            return self._completion()

        self._generate(handler)
        foreign = [r for r in seen if r.url.host != "api.aimlapi.com"]
        self.assertTrue(foreign)
        for request in foreign:
            self.assertNotIn("authorization", request.headers)
            self.assertNotIn("aiml-test-key", str(request.headers))


if __name__ == "__main__":
    unittest.main()
