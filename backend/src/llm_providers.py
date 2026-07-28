"""
Provider-agnostic LLM layer.

Each provider is a thin adapter exposing the same generate() interface,
so retrieval_graph.py / generate.py never need to know which LLM the
user picked in the plugin's settings. API keys are passed in per-request
(from the plugin), never stored server-side, and never logged.
"""

import logging
from typing import Any, Protocol

from config import MAX_OUTPUT_TOKENS

logger = logging.getLogger(__name__)


def _log_completion(
    provider: str,
    model: str,
    stop_reason: Any,
    input_tokens: Any,
    output_tokens: Any,
) -> None:
    """Log completion diagnostics without exposing prompts, answers, or API keys."""
    logger.info(
        "LLM completion provider=%s model=%s stop_reason=%s input_tokens=%s output_tokens=%s",
        provider,
        model,
        stop_reason,
        input_tokens,
        output_tokens,
    )


class LLMProvider(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


class ClaudeProvider:
    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-6",
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
    ):
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_output_tokens = max_output_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_output_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        usage = getattr(resp, "usage", None)
        _log_completion(
            "anthropic",
            self.model,
            getattr(resp, "stop_reason", None),
            getattr(usage, "input_tokens", None),
            getattr(usage, "output_tokens", None),
        )
        return resp.content[0].text


class OpenAIProvider:
    """Also used for GPT models directly via OpenAI's API."""

    def __init__(self, api_key: str, model: str = "gpt-5.6", max_output_tokens: int = MAX_OUTPUT_TOKENS):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.max_output_tokens = max_output_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            max_completion_tokens=self.max_output_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        usage = getattr(resp, "usage", None)
        _log_completion(
            "openai",
            self.model,
            getattr(resp.choices[0], "finish_reason", None),
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
        )
        return resp.choices[0].message.content


class GrokProvider:
    """xAI's API is OpenAI-compatible, so we reuse the openai client
    with a different base_url."""

    def __init__(self, api_key: str, model: str = "grok-4", max_output_tokens: int = MAX_OUTPUT_TOKENS):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url="https://api.x.ai/v1")
        self.model = model
        self.max_output_tokens = max_output_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_output_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        usage = getattr(resp, "usage", None)
        _log_completion(
            "xai",
            self.model,
            getattr(resp.choices[0], "finish_reason", None),
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
        )
        return resp.choices[0].message.content


class GeminiProvider:
    """Gemini adapter using Google's supported ``google-genai`` SDK."""

    def __init__(self, api_key: str, model: str = "gemini-flash-latest", max_output_tokens: int = MAX_OUTPUT_TOKENS):
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.max_output_tokens = max_output_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        from google.genai import types

        resp = self.client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                max_output_tokens=self.max_output_tokens,
            ),
        )
        usage = getattr(resp, "usage_metadata", None)
        candidate = (getattr(resp, "candidates", None) or [None])[0]
        _log_completion(
            "google",
            self.model,
            getattr(candidate, "finish_reason", None),
            getattr(usage, "prompt_token_count", None),
            getattr(usage, "candidates_token_count", None),
        )
        return resp.text


class LocalProvider:
    """Local provider using a local model server (Ollama, LM Studio, etc.) with OpenAI compatibility."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "llama3.1",
        base_url: str | None = None,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
    ):
        from openai import OpenAI

        self.base_url = base_url or "http://localhost:11434/v1"
        self.client = OpenAI(api_key=api_key or "local-no-key-required", base_url=self.base_url)
        self.model = model
        self.max_output_tokens = max_output_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_output_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        usage = getattr(resp, "usage", None)
        _log_completion(
            "local",
            self.model,
            getattr(resp.choices[0], "finish_reason", None),
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
        )
        return resp.choices[0].message.content


_PROVIDER_REGISTRY = {
    "claude": (ClaudeProvider, "claude-sonnet-4-6"),
    "openai": (OpenAIProvider, "gpt-5.6"),
    "gpt": (OpenAIProvider, "gpt-5.6"),
    "grok": (GrokProvider, "grok-4"),
    "gemini": (GeminiProvider, "gemini-flash-latest"),
    "local": (LocalProvider, "llama3.1"),
}


def get_provider(
    name: str,
    api_key: str | None,
    model: str | None = None,
    base_url: str | None = None,
    max_output_tokens: int | None = None,
) -> LLMProvider:
    """
    Factory: name is whatever the plugin's dropdown sends
    ("claude" | "openai" | "grok" | "gemini" | "local"), api_key is supplied by the
    user in their own plugin settings, model is optional override, base_url is optional
    local server override.
    """
    key = name.strip().lower()
    if key not in _PROVIDER_REGISTRY:
        raise ValueError(
            f"Unknown provider '{name}'. Supported: {list(_PROVIDER_REGISTRY)}"
        )
    if not api_key and key != "local":
        raise ValueError(f"No API key supplied for provider '{name}'.")

    provider_cls, default_model = _PROVIDER_REGISTRY[key]
    output_limit = max_output_tokens or MAX_OUTPUT_TOKENS
    if key == "local":
        return provider_cls(api_key, model or default_model, base_url, output_limit)
    return provider_cls(api_key, model or default_model, output_limit)
