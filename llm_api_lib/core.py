from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any

from dotenv import load_dotenv
from litellm import completion, embedding


@dataclass
class LLMConfig:
    provider: str
    model: str
    embedding_model: str
    api_key: str | None
    base_url: str | None
    temperature: float


def _resolve_provider_config(provider: str, temperature: float) -> LLMConfig:
    provider = provider.strip().lower()

    if provider == "openai":
        return LLMConfig(
            provider=provider,
            model=os.getenv("LLM_MODEL", "openai/gpt-4o-mini"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small"),
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
            temperature=temperature,
        )

    if provider in {"claude", "anthropic"}:
        return LLMConfig(
            provider=provider,
            model=os.getenv("LLM_MODEL", "anthropic/claude-3-5-sonnet-20241022"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small"),
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            base_url=None,
            temperature=temperature,
        )

    if provider in {"gemini", "google"}:
        return LLMConfig(
            provider=provider,
            model=os.getenv("LLM_MODEL", "gemini/gemini-1.5-flash"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "gemini/text-embedding-004"),
            api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
            base_url=None,
            temperature=temperature,
        )

    if provider == "local":
        return LLMConfig(
            provider=provider,
            model=os.getenv("LLM_MODEL", "openai/llama-3.1-8b-instruct"),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL",
                os.getenv("LLM_MODEL", "openai/llama-3.1-8b-instruct"),
            ),
            api_key=os.getenv("LOCAL_LLM_API_KEY", "dummy"),
            base_url=os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:8000/v1"),
            temperature=temperature,
        )

    raise ValueError("Unsupported LLM_PROVIDER. Use: openai, gemini, claude, local")


def load_config() -> LLMConfig:
    load_dotenv()

    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    return _resolve_provider_config(provider, temperature)


class LLMClient:
    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        provider: str | None = None,
        model: str | None = None,
        embedding_model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        load_env: bool = True,
    ) -> None:
        if config is not None:
            self.config = config
            return

        if load_env:
            load_dotenv()
            provider_name = (provider or os.getenv("LLM_PROVIDER", "openai")).strip().lower()
            temp = (
                temperature
                if temperature is not None
                else float(os.getenv("LLM_TEMPERATURE", "0.2"))
            )
        else:
            provider_name = (provider or "openai").strip().lower()
            temp = temperature if temperature is not None else 0.2

        cfg = _resolve_provider_config(provider_name, temp)
        self.config = replace(
            cfg,
            model=model if model is not None else cfg.model,
            embedding_model=(
                embedding_model if embedding_model is not None else cfg.embedding_model
            ),
            api_key=api_key if api_key is not None else cfg.api_key,
            base_url=base_url if base_url is not None else cfg.base_url,
            temperature=temp,
        )

    def chat(self, prompt: str) -> str:
        config = self.config
        if config.provider != "local" and not config.api_key:
            raise ValueError(
                f"Missing API key for provider '{config.provider}'. Set the appropriate env var."
            )

        kwargs: dict[str, str | float] = {
            "model": config.model,
            "temperature": config.temperature,
        }
        if config.api_key:
            kwargs["api_key"] = config.api_key
        if config.base_url:
            kwargs["base_url"] = config.base_url

        response = completion(
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        return response["choices"][0]["message"]["content"]

    def embed(self, text: str | list[str]) -> list[list[float]]:
        config = self.config
        if config.provider != "local" and not config.api_key:
            raise ValueError(
                f"Missing API key for provider '{config.provider}'. Set the appropriate env var."
            )

        kwargs: dict[str, str] = {"model": config.embedding_model}
        if config.api_key:
            kwargs["api_key"] = config.api_key
        if config.base_url:
            kwargs["base_url"] = config.base_url

        input_data: str | list[str] = text
        response = embedding(input=input_data, **kwargs)
        data: Any = response.get("data", [])
        return [item["embedding"] for item in data]
