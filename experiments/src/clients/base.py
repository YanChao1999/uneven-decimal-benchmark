"""Unified model client interface. Tools / function calling are always disabled."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class ChatMessage:
    role: str
    content: str


@dataclass
class ModelResponse:
    text: str
    model: str
    provider: str
    raw: dict[str, Any] | None = None
    # Hidden / side-channel reasoning some providers return alongside content
    # (e.g. DeepSeek reasoner ``reasoning_content``). Empty if none exposed.
    reasoning_text: str = ""
    message_keys: list[str] | None = None


class ModelClient(Protocol):
    name: str
    provider: str

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        seed: int | None = None,
    ) -> ModelResponse: ...


def build_client(spec: dict[str, Any]) -> ModelClient:
    provider = spec["provider"]
    model = spec["model"]
    if provider == "openai":
        from experiments.src.clients.openai_client import OpenAIClient

        return OpenAIClient(
            model=model,
            api_key_env=spec.get("api_key_env", "OPENAI_API_KEY"),
            base_url_env=spec.get("base_url_env", "OPENAI_BASE_URL"),
            default_base_url=spec.get("base_url", "https://api.openai.com/v1"),
            provider="openai",
            disable_tools=True,
        )
    if provider == "deepseek":
        from experiments.src.clients.openai_client import OpenAIClient

        return OpenAIClient(
            model=model,
            api_key_env=spec.get("api_key_env", "DEEPSEEK_API_KEY"),
            base_url_env=spec.get("base_url_env", "DEEPSEEK_BASE_URL"),
            default_base_url=spec.get("base_url", "https://api.deepseek.com"),
            provider="deepseek",
            disable_tools=True,
            timeout=float(spec.get("timeout", 600.0)),
            # Default OFF: benchmark answers are short FINAL_ANSWER lines;
            # hidden CoT burns tokens and confounds difficulty trends.
            thinking=spec.get("thinking", "disabled"),
            reasoning_effort=spec.get("reasoning_effort"),
        )
    if provider == "cursor":
        from experiments.src.clients.openai_client import OpenAIClient

        # Cursor OpenAI-compatible gateway — set CURSOR_API_KEY / CURSOR_BASE_URL yourself.
        return OpenAIClient(
            model=model,
            api_key_env=spec.get("api_key_env", "CURSOR_API_KEY"),
            base_url_env=spec.get("base_url_env", "CURSOR_BASE_URL"),
            default_base_url=spec.get("base_url", "https://api.cursor.com/v1"),
            provider="cursor",
            disable_tools=True,
        )
    if provider == "hf":
        from experiments.src.clients.hf_client import HuggingFaceClient

        return HuggingFaceClient(model=model)
    if provider == "ollama":
        from experiments.src.clients.ollama_client import OllamaClient

        return OllamaClient(model=model, base_url=spec.get("base_url"))
    if provider == "local_stub":
        from experiments.src.clients.local_stub import LocalStubClient

        return LocalStubClient(model=model)
    raise ValueError(f"Unknown provider: {provider}")
