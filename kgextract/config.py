"""Load and validate the pipeline configuration (YAML).

All behaviour that may change between runs or domains lives in the config:
which schema and prompt to use, where data lives, and which LLM backend to
call. The config is validated with Pydantic, so a typo fails at start-up
instead of 500 papers into a run.

Relative paths are resolved against ``project_root``, which is itself
relative to the config file (``..`` for ``configs/*.yaml``).

API keys are never stored in the config; the config names an environment
variable (``api_key_env``), which may be set in a ``.env`` file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Provider = Literal["kisski", "openai", "huggingface"]

# Defaults applied per provider when the config leaves a value unset.
PROVIDER_DEFAULTS: dict[str, dict[str, Any]] = {
    "kisski": {
        "base_url": "https://chat-ai.academiccloud.de/v1",
        "api_key_env": "KISSKI_API_KEY",
        "token_param": "max_tokens",
    },
    "openai": {
        "base_url": None,
        "api_key_env": "OPENAI_API_KEY",
        "token_param": "max_completion_tokens",
    },
    "huggingface": {
        "base_url": None,
        "api_key_env": "HF_TOKEN",
        "token_param": "max_new_tokens",
    },
}


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DomainConfig(_Section):
    name: str = Field(description="Short domain name, used in prompts and run metadata.")
    description: str = Field(description="One-line description of what is extracted.")
    record_schema: str = Field(description="Import path 'module:Class' of the record schema.")
    system_prompt: Path
    user_prompt: Path


class PathsConfig(_Section):
    tei_dir: Path
    papers_dir: Path
    runs_dir: Path


class LLMConfig(_Section):
    provider: Provider
    model: str
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None
    temperature: Optional[float] = Field(
        0.0, description="null = do not send (required for some reasoning models)."
    )
    max_output_tokens: Optional[int] = 4096
    token_param: Optional[str] = Field(
        None, description="Name of the output-token limit parameter sent to the API."
    )
    structured_output: Literal["json_schema", "json_object", "none"] = "json_schema"
    timeout: float = 300.0
    max_retries: int = Field(3, description="Transport-level retries (rate limits, timeouts).")
    extra_params: dict[str, Any] = Field(default_factory=dict)
    # Hugging Face only
    device_map: str = "auto"
    torch_dtype: str = "auto"

    @model_validator(mode="after")
    def _apply_provider_defaults(self) -> "LLMConfig":
        for key, value in PROVIDER_DEFAULTS[self.provider].items():
            if getattr(self, key) is None:
                setattr(self, key, value)
        return self

    def api_key(self) -> Optional[str]:
        """Read the API key from the environment (after loading .env)."""
        if not self.api_key_env:
            return None
        key = os.environ.get(self.api_key_env)
        if not key and self.provider != "huggingface":
            raise RuntimeError(
                f"Environment variable {self.api_key_env} is not set. "
                f"Add it to .env or export it before running."
            )
        return key


class PromptConfig(_Section):
    max_paper_chars: int = Field(130_000, description="Paper text is truncated beyond this.")
    include_tables: bool = True
    include_back_matter: bool = True


class ValidationConfig(_Section):
    max_retries: int = Field(1, description="Re-asks of the LLM after a schema failure.")
    retry_temperature: Optional[float] = Field(
        0.4, description="Temperature for retries, so a retry does not repeat the same answer "
                         "(at temperature 0 it would). null = use llm.temperature.",
    )
    grounding_threshold: float = Field(
        90.0, ge=0, le=100,
        description="Min fuzzy score (0-100) for a justification to count as found. 100 = exact.",
    )


class RunConfig(_Section):
    save_prompts: bool = False


class Config(_Section):
    project_root: Path = Path("..")
    domain: DomainConfig
    paths: PathsConfig
    llm: LLMConfig
    prompt: PromptConfig = PromptConfig()
    validation: ValidationConfig = ValidationConfig()
    run: RunConfig = RunConfig()

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else (self.project_root / path).resolve()


def _apply_override(data: dict, dotted_key: str, raw_value: str) -> None:
    """Apply one ``a.b.c=value`` override; the value is parsed as YAML."""
    *parents, leaf = dotted_key.split(".")
    node = data
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = yaml.safe_load(raw_value)


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """Load ``path``, apply ``key=value`` overrides and load ``.env``."""
    path = Path(path).resolve()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        key, value = item.split("=", 1)
        _apply_override(data, key.strip(), value)

    cfg = Config.model_validate(data)
    cfg.project_root = (path.parent / cfg.project_root).resolve()

    try:  # .env support is optional
        from dotenv import load_dotenv

        load_dotenv(cfg.project_root / ".env")
    except ImportError:
        pass
    return cfg
