from __future__ import annotations

from typing import Any


class LLMBackend:
    """Defines how to talk to a specific HTTP LLM provider."""

    name: str = "base"
    summary_endpoint: str = "/chat/completions"

    def build_summary_payload(
        self, *, text: str, system_prompt: str | None, chat_model: str, max_tokens: int | None
    ) -> dict[str, Any]:
        raise NotImplementedError

    def parse_summary_response(self, data: dict[str, Any]) -> str:
        raise NotImplementedError

    def build_vision_payload(
        self,
        *,
        prompt: str,
        base64_image: str,
        mime_type: str,
        system_prompt: str | None,
        chat_model: str,
        max_tokens: int | None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def build_chat_payload(
        self,
        *,
        prompt: str,
        system_prompt: str | None,
        chat_model: str,
        max_tokens: int | None,
        temperature: float,
    ) -> dict[str, Any]:
        """Build a generic chat completion payload.

        Default implementation produces OpenAI-compatible format.  Backends with
        a different wire format (e.g. Anthropic) should override this.
        """
        messages: list[dict[str, Any]] = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": chat_model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        return payload

    def headers(self, api_key: str) -> dict[str, str]:
        """Return HTTP headers for this provider.  Override for non-Bearer auth."""
        return {"Authorization": f"Bearer {api_key}"}
