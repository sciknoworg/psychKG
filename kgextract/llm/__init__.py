"""LLM backends, selected by ``llm.provider`` in the config."""

from __future__ import annotations

from .base import LLMClient, LLMResponse


def create_llm(cfg) -> LLMClient:
    """Return the backend for ``cfg.provider`` (cfg is an LLMConfig)."""
    if cfg.provider in ("kisski", "openai"):
        from .openai_compatible import OpenAICompatibleLLM

        return OpenAICompatibleLLM(cfg)
    if cfg.provider == "huggingface":
        from .huggingface import HuggingFaceLLM

        return HuggingFaceLLM(cfg)
    raise ValueError(f"Unknown llm.provider: {cfg.provider}")


__all__ = ["LLMClient", "LLMResponse", "create_llm"]
