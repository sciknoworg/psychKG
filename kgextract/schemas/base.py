"""Domain-independent base class for extraction records.

A domain schema subclasses :class:`ExtractionRecord` and declares its fields
with ``pydantic.Field(description=..., examples=[...])``. The descriptions
and examples are reused to write the prompt, and the JSON Schema sent to the
LLM is generated from the same class, so prompt, API and validation stay in
sync.

Fields that the LLM must NOT fill (e.g. values added by a later
post-processing step) are marked with ``json_schema_extra={"llm": False}``.
They are hidden from the prompt and from the LLM's JSON Schema, and are
stored as ``None`` until that later step fills them.

Every schema must have an evidence field (``evidence_field``, by default
``justification``) holding a verbatim quote; validation checks that the
quote occurs in the paper.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, create_model, model_validator

# Strings that models use to mean "not reported"; stored as None.
NULL_STRINGS = {"", "n/a", "na", "none", "null", "not reported", "not specified",
                "not stated", "not mentioned", "unknown", "-"}


class ExtractionRecord(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    evidence_field: ClassVar[str] = "justification"

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        if cls.evidence_field not in cls.model_fields:
            raise TypeError(
                f"{cls.__name__} must define the evidence field '{cls.evidence_field}'"
            )

    @model_validator(mode="before")
    @classmethod
    def _normalise_nulls(cls, data: Any) -> Any:
        """Turn 'N/A', 'not reported', '' etc. into None before validation."""
        if isinstance(data, dict):
            data = {
                k: (None if isinstance(v, str) and v.strip().lower() in NULL_STRINGS else v)
                for k, v in data.items()
            }
        return data

    # ---- LLM-facing view -------------------------------------------------
    @classmethod
    def llm_field_names(cls) -> list[str]:
        return [
            name for name, f in cls.model_fields.items()
            if not (isinstance(f.json_schema_extra, dict) and f.json_schema_extra.get("llm") is False)
        ]

    @classmethod
    def llm_model(cls) -> type[BaseModel]:
        """A copy of the schema containing only the fields the LLM fills."""
        fields = {n: (cls.model_fields[n].annotation, cls.model_fields[n])
                  for n in cls.llm_field_names()}
        return create_model(f"{cls.__name__}LLM", __config__=ConfigDict(extra="ignore"), **fields)

    @classmethod
    def from_llm(cls, item: dict) -> "ExtractionRecord":
        """Validate one LLM item; non-LLM fields start as None/default."""
        hidden = set(cls.model_fields) - set(cls.llm_field_names())
        clean = {k: v for k, v in item.items() if k not in hidden}
        return cls.model_validate(clean)

    def evidence(self) -> str:
        return getattr(self, self.evidence_field)
