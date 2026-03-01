from __future__ import annotations

from typing import Any, cast

from memu.llm.backends.base import LLMBackend

_DEFAULT_MAX_TOKENS = 4096


class AnthropicLLMBackend(LLMBackend):
    """Backend for the native Anthropic Messages API."""

    name = "anthropic"
    summary_endpoint = "/v1/messages"

    # ------------------------------------------------------------------
    # Payload builders
    # ------------------------------------------------------------------

    def build_summary_payload(
        self, *, text: str, system_prompt: str | None, chat_model: str, max_tokens: int | None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": chat_model,
            "max_tokens": max_tokens or _DEFAULT_MAX_TOKENS,
            "messages": [{"role": "user", "content": text}],
        }
        if system_prompt is not None:
            payload["system"] = system_prompt
        else:
            payload["system"] = "Summarize the text in one short paragraph."
        return payload

    def build_chat_payload(
        self,
        *,
        prompt: str,
        system_prompt: str | None,
        chat_model: str,
        max_tokens: int | None,
        temperature: float,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": chat_model,
            "max_tokens": max_tokens or _DEFAULT_MAX_TOKENS,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        if system_prompt is not None:
            payload["system"] = system_prompt
        return payload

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
        payload: dict[str, Any] = {
            "model": chat_model,
            "max_tokens": max_tokens or _DEFAULT_MAX_TOKENS,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": mime_type,
                                "data": base64_image,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        if system_prompt is not None:
            payload["system"] = system_prompt
        return payload

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def parse_summary_response(self, data: dict[str, Any]) -> str:
        return cast(str, data["content"][0]["text"])

    # ------------------------------------------------------------------
    # Auth headers
    # ------------------------------------------------------------------

    def headers(self, api_key: str) -> dict[str, str]:
        return {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
