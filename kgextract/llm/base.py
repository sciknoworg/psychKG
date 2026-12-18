"""Common interface for all LLM backends.

Every backend takes chat messages (+ an optional JSON Schema for structured
output) and returns an :class:`LLMResponse` holding the raw text. Parsing and
validation are done elsewhere, so all backends are treated the same.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class LLMResponse:
    text: str
    model: str
    finish_reason: Optional[str] = None
    usage: Optional[dict] = None
    latency_s: float = 0.0
    request_params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class LLMClient(ABC):
    provider: str = "base"

    def __init__(self, cfg):
        self.cfg = cfg  # LLMConfig

    @abstractmethod
    def generate(self, messages: list[dict], json_schema: Optional[dict] = None,
                 schema_name: str = "extraction",
                 temperature: Optional[float] = None) -> LLMResponse:
        """Send ``messages`` and return the raw answer.

        ``temperature`` overrides the configured temperature for this call
        (used by retries); None keeps the configured value.
        """

    def describe(self) -> dict[str, Any]:
        return {"provider": self.provider, "model": self.cfg.model}
