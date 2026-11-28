"""Backend for a local Hugging Face ``transformers`` chat model.

The model is loaded once and reused for every paper. There is no
server-side schema enforcement here: the prompt asks for JSON and the
validation step parses and checks it (with one retry), as for the APIs.

Needs: pip install transformers torch accelerate
"""

from __future__ import annotations

import time

from .base import LLMClient, LLMResponse


class HuggingFaceLLM(LLMClient):
    provider = "huggingface"

    def __init__(self, cfg):
        super().__init__(cfg)
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise ImportError(
                "llm.provider=huggingface needs `pip install transformers torch accelerate`"
            ) from exc

        dtype = cfg.torch_dtype
        if dtype != "auto":
            dtype = getattr(torch, dtype)
        self.pipe = pipeline(
            "text-generation",
            model=cfg.model,
            device_map=cfg.device_map,
            torch_dtype=dtype,
            token=cfg.api_key(),
        )

    def generate(self, messages, json_schema=None, schema_name="extraction",
                 temperature=None) -> LLMResponse:
        if temperature is None:
            temperature = self.cfg.temperature
        temperature = temperature or 0.0
        params = {"max_new_tokens": self.cfg.max_output_tokens or 4096,
                  "do_sample": temperature > 0, "return_full_text": False}
        if temperature > 0:
            params["temperature"] = temperature
        params.update(self.cfg.extra_params)

        start = time.perf_counter()
        out = self.pipe(messages, **params)[0]["generated_text"]
        latency = time.perf_counter() - start
        if isinstance(out, list):  # some versions return the chat transcript
            out = out[-1]["content"]

        tokenizer = self.pipe.tokenizer
        n_out = len(tokenizer.encode(out, add_special_tokens=False))
        finish = "length" if n_out >= params["max_new_tokens"] else "stop"
        return LLMResponse(text=out, model=self.cfg.model, finish_reason=finish,
                           usage={"completion_tokens": n_out}, latency_s=round(latency, 3),
                           request_params=params)
