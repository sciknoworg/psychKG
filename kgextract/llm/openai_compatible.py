"""Backend for OpenAI-compatible chat APIs: OpenAI and KISSKI / GWDG Chat AI.

Both speak the same ``/v1/chat/completions`` protocol; only ``base_url``,
the API key and a few parameter names differ, and those come from config.

Structured output modes (``llm.structured_output``):
    json_schema  response_format={"type": "json_schema", ...}; the server
                 constrains the answer to the schema (OpenAI, vLLM-based servers)
    json_object  response_format={"type": "json_object"}; valid JSON only
    none         no response_format; the prompt alone asks for JSON
"""

from __future__ import annotations

import time
from typing import Optional

from openai import OpenAI

from .base import LLMClient, LLMResponse


class OpenAICompatibleLLM(LLMClient):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.provider = cfg.provider
        self.client = OpenAI(api_key=cfg.api_key(), base_url=cfg.base_url,
                             timeout=cfg.timeout, max_retries=cfg.max_retries)

    def _params(self, json_schema: Optional[dict], schema_name: str,
                temperature: Optional[float] = None) -> dict:
        params: dict = {"model": self.cfg.model}
        if temperature is None:
            temperature = self.cfg.temperature
        if temperature is not None:
            params["temperature"] = temperature
        if self.cfg.max_output_tokens is not None:
            params[self.cfg.token_param] = self.cfg.max_output_tokens
        mode = self.cfg.structured_output
        if mode == "json_schema" and json_schema is not None:
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": json_schema, "strict": True},
            }
        elif mode == "json_object":
            params["response_format"] = {"type": "json_object"}
        params.update(self.cfg.extra_params)
        return params

    def generate(self, messages, json_schema=None, schema_name="extraction",
                 temperature=None) -> LLMResponse:
        params = self._params(json_schema, schema_name, temperature)
        start = time.perf_counter()
        completion = self.client.chat.completions.create(messages=messages, **params)
        latency = time.perf_counter() - start

        choice = completion.choices[0]
        usage = completion.usage.model_dump() if getattr(completion, "usage", None) else None
        logged = {k: v for k, v in params.items() if k != "response_format"}
        logged["response_format"] = (params.get("response_format") or {}).get("type")
        return LLMResponse(
            text=choice.message.content or "",
            model=getattr(completion, "model", None) or self.cfg.model,
            finish_reason=choice.finish_reason,
            usage=usage,
            latency_s=round(latency, 3),
            request_params=logged,
        )

    def describe(self):
        return {"provider": self.provider, "model": self.cfg.model, "base_url": self.cfg.base_url}
