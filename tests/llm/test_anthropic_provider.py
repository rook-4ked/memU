import unittest

from memu.app.settings import LLMConfig
from memu.llm.backends.anthropic import AnthropicLLMBackend
from memu.llm.http_client import HTTPLLMClient


class TestAnthropicProvider(unittest.TestCase):
    # ------------------------------------------------------------------
    # Settings defaults
    # ------------------------------------------------------------------

    def test_settings_defaults(self):
        """Setting provider='anthropic' should set correct defaults."""
        config = LLMConfig(provider="anthropic")
        self.assertEqual(config.base_url, "https://api.anthropic.com")
        self.assertEqual(config.api_key, "ANTHROPIC_API_KEY")
        self.assertEqual(config.chat_model, "claude-sonnet-4-20250514")
        self.assertEqual(config.client_backend, "httpx")

    def test_settings_explicit_values_preserved(self):
        """Explicitly provided values should not be overwritten."""
        config = LLMConfig(
            provider="anthropic",
            base_url="https://custom.example.com",
            api_key="MY_KEY",
            chat_model="claude-opus-4-20250514",
            client_backend="httpx",
        )
        self.assertEqual(config.base_url, "https://custom.example.com")
        self.assertEqual(config.api_key, "MY_KEY")
        self.assertEqual(config.chat_model, "claude-opus-4-20250514")

    # ------------------------------------------------------------------
    # Payload building - summary
    # ------------------------------------------------------------------

    def test_build_summary_payload_with_system_prompt(self):
        backend = AnthropicLLMBackend()
        payload = backend.build_summary_payload(
            text="Hello world",
            system_prompt="Be concise.",
            chat_model="claude-sonnet-4-20250514",
            max_tokens=512,
        )
        self.assertEqual(payload["model"], "claude-sonnet-4-20250514")
        self.assertEqual(payload["max_tokens"], 512)
        self.assertEqual(payload["system"], "Be concise.")
        self.assertEqual(payload["messages"], [{"role": "user", "content": "Hello world"}])
        # system prompt must NOT appear inside messages
        roles = [m["role"] for m in payload["messages"]]
        self.assertNotIn("system", roles)

    def test_build_summary_payload_default_system_prompt(self):
        backend = AnthropicLLMBackend()
        payload = backend.build_summary_payload(
            text="Some text", system_prompt=None, chat_model="claude-sonnet-4-20250514", max_tokens=None
        )
        self.assertIn("system", payload)
        # Default max_tokens should be set (Anthropic requires it)
        self.assertIsNotNone(payload["max_tokens"])

    # ------------------------------------------------------------------
    # Payload building - chat
    # ------------------------------------------------------------------

    def test_build_chat_payload(self):
        backend = AnthropicLLMBackend()
        payload = backend.build_chat_payload(
            prompt="Hi",
            system_prompt="You are helpful.",
            chat_model="claude-sonnet-4-20250514",
            max_tokens=1024,
            temperature=0.5,
        )
        self.assertEqual(payload["system"], "You are helpful.")
        self.assertEqual(payload["messages"], [{"role": "user", "content": "Hi"}])
        self.assertEqual(payload["temperature"], 0.5)
        self.assertEqual(payload["max_tokens"], 1024)

    def test_build_chat_payload_no_system(self):
        backend = AnthropicLLMBackend()
        payload = backend.build_chat_payload(
            prompt="Hi",
            system_prompt=None,
            chat_model="claude-sonnet-4-20250514",
            max_tokens=None,
            temperature=0.2,
        )
        self.assertNotIn("system", payload)
        self.assertIsNotNone(payload["max_tokens"])

    # ------------------------------------------------------------------
    # Payload building - vision
    # ------------------------------------------------------------------

    def test_build_vision_payload(self):
        backend = AnthropicLLMBackend()
        payload = backend.build_vision_payload(
            prompt="Describe this image",
            base64_image="abc123==",
            mime_type="image/png",
            system_prompt="Be brief.",
            chat_model="claude-sonnet-4-20250514",
            max_tokens=256,
        )
        self.assertEqual(payload["system"], "Be brief.")
        self.assertEqual(payload["max_tokens"], 256)
        msg_content = payload["messages"][0]["content"]
        # First block should be the image
        self.assertEqual(msg_content[0]["type"], "image")
        self.assertEqual(msg_content[0]["source"]["type"], "base64")
        self.assertEqual(msg_content[0]["source"]["media_type"], "image/png")
        self.assertEqual(msg_content[0]["source"]["data"], "abc123==")
        # Second block should be the text prompt
        self.assertEqual(msg_content[1]["type"], "text")
        self.assertEqual(msg_content[1]["text"], "Describe this image")

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def test_parse_summary_response(self):
        backend = AnthropicLLMBackend()
        data = {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "This is a summary."}],
            "model": "claude-sonnet-4-20250514",
            "stop_reason": "end_turn",
        }
        result = backend.parse_summary_response(data)
        self.assertEqual(result, "This is a summary.")

    # ------------------------------------------------------------------
    # Auth headers
    # ------------------------------------------------------------------

    def test_headers(self):
        backend = AnthropicLLMBackend()
        headers = backend.headers("sk-ant-test-key")
        self.assertEqual(headers["x-api-key"], "sk-ant-test-key")
        self.assertEqual(headers["anthropic-version"], "2023-06-01")
        self.assertNotIn("Authorization", headers)

    # ------------------------------------------------------------------
    # Embedding backend - should raise
    # ------------------------------------------------------------------

    def test_embedding_backend_raises(self):
        with self.assertRaises(ValueError) as ctx:
            HTTPLLMClient(
                base_url="https://api.anthropic.com",
                api_key="sk-test",
                chat_model="claude-sonnet-4-20250514",
                provider="anthropic",
            )
        self.assertIn("embeddings", str(ctx.exception).lower())
