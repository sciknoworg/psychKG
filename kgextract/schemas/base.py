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

For multi-stage extraction a schema also names its entity fields
(``entity_fields``): the fields whose values are knowledge-graph nodes
(e.g. ``construct`` and ``measured_by``). Every other LLM field except the
evidence field is a context field of the relation between those entities.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, create_model, model_validator

# Strings that models use to mean "not reported"; stored as None.
NULL_STRINGS = {"", "n/a", "na", "none", "null", "not reported", "not specified",
                "not stated", "not mentioned", "unknown", "-"}


def normalise_nulls(data: Any) -> Any:
    """Turn 'N/A', 'not reported', '' etc. into None (dicts only)."""
    if isinstance(data, dict):
        return {k: (None if isinstance(v, str) and v.strip().lower() in NULL_STRINGS else v)
                for k, v in data.items()}
    return data


class ExtractionRecord(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    evidence_field: ClassVar[str] = "justification"
    entity_fields: ClassVar[tuple[str, ...]] = ()   # needed only for multi-stage extraction

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        if cls.evidence_field not in cls.model_fields:
            raise TypeError(
                f"{cls.__name__} must define the evidence field '{cls.evidence_field}'"
            )
        unknown = [f for f in cls.entity_fields if f not in cls.model_fields]
        if unknown:
            raise TypeError(f"{cls.__name__}.entity_fields names unknown fields: {unknown}")

    @model_validator(mode="before")
    @classmethod
    def _normalise_nulls(cls, data: Any) -> Any:
        """Turn 'N/A', 'not reported', '' etc. into None before validation."""
        return normalise_nulls(data)

    # ---- LLM-facing view -------------------------------------------------
    @classmethod
    def llm_field_names(cls) -> list[str]:
        return [
            name for name, f in cls.model_fields.items()
            if not (isinstance(f.json_schema_extra, dict) and f.json_schema_extra.get("llm") is False)
        ]

    @classmethod
    def context_field_names(cls) -> list[str]:
        """LLM fields that are neither entities nor evidence (multi-stage, stage 2)."""
        return [n for n in cls.llm_field_names()
                if n not in cls.entity_fields and n != cls.evidence_field]

    @classmethod
    def llm_model(cls, fields: list[str] | None = None) -> type[BaseModel]:
        """A copy of the schema containing only the fields the LLM fills
        (or only ``fields``, a subset of them)."""
        names = fields if fields is not None else cls.llm_field_names()
        spec = {n: (cls.model_fields[n].annotation, cls.model_fields[n]) for n in names}
        suffix = "LLM" if fields is None else "Part"
        return create_model(f"{cls.__name__}{suffix}", __config__=ConfigDict(extra="ignore"), **spec)

    @classmethod
    def from_llm(cls, item: dict) -> "ExtractionRecord":
        """Validate one LLM item; non-LLM fields start as None/default."""
        hidden = set(cls.model_fields) - set(cls.llm_field_names())
        clean = {k: v for k, v in item.items() if k not in hidden}
        return cls.model_validate(clean)

    def evidence(self) -> str:
        return getattr(self, self.evidence_field)
