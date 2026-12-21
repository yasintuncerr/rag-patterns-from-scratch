"""LLM provider protocol, Google Gemini implementation, and deterministic mock LLM."""

from __future__ import annotations

import os
from typing import Protocol


class LLMProvider(Protocol):
    """Minimal text generation contract for RAG pipelines and LLM-as-Judge evaluators."""

    @property
    def model_name(self) -> str: ...

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> str: ...


class GeminiLLM:
    """Google Gemini API provider using the official `google-genai` SDK."""

    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
    ) -> None:
        from google import genai

        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY is required for GeminiLLM. "
                "Set it in .env or use LLM_PROVIDER=mock for offline testing."
            )
        self._model_name = model_name
        self._client = genai.Client(api_key=resolved_key)

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
        )
        response = self._client.models.generate_content(
            model=self._model_name,
            contents=prompt,
            config=config,
        )
        return (response.text or "").strip()


class MockLLM:
    """Deterministic offline LLM stub for unit tests and zero-cost dry runs."""

    def __init__(self, model_name: str = "mock-extractive-v1") -> None:
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> str:
        marker = "[1]"
        idx = prompt.find(marker)
        if idx != -1:
            snippet = prompt[idx : idx + 320].replace("\n", " ").strip()
            return f"[MockLLM] Based on retrieved context: {snippet}..."
        return "[MockLLM] No context found in prompt."


def build_llm_provider(
    provider: str = "gemini",
    model_name: str = "gemini-3.5-flash-lite",
    api_key: str | None = None,
) -> LLMProvider:
    """Instantiate an LLM provider by name."""
    normalized = provider.strip().lower()
    if normalized == "gemini":
        return GeminiLLM(model_name=model_name, api_key=api_key)
    if normalized == "mock":
        return MockLLM()
    raise ValueError(f"Unsupported LLM provider: {provider!r}")
