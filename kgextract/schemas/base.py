"""Domain-independent base class for extraction records.

A domain's record schema is a JSON Schema file (see ``schemas/`` and
:mod:`kgextract.schemas.json_schema`), turned into a subclass of
:class:`ExtractionRecord` at start-up. Field descriptions and examples are
reused to write the prompt, the same JSON Schema is sent to the LLM, and the
model validates the answer, so prompt, API and validation stay in sync.

Fields that the LLM must NOT fill (values added by a later step, e.g.
``normalized_construct``) carry ``"llm": false``. They are hidden from the
prompt and from the LLM's JSON Schema and stay ``None``.

Evidence (context) fields
-------------------------
Evidence is found by naming convention, so no extra configuration is needed:

* ``<name>_context`` is the verbatim evidence for field ``<name>``
  (``construct`` -> ``construct_context``). Pairs with other names are
  declared in the JSON Schema with ``"context_of"`` (study_context -> study_id).
* An array field whose items are objects with a ``context`` key (e.g.
  ``statistic: [{"value", "context"}]``) carries one piece of evidence per item.

Rule (checked at schema level, so a violation triggers the retry): when an
optional field that has a context field is filled, its context must be
filled too. A field marked ``"context_required": false`` in the JSON Schema
is exempt (``study_id``: the ID may be assigned rather than quoted).
Validation later checks every non-empty context against the paper text.
"""

from __future__ import annotations

from typing import Any, ClassVar, Optional

from pydantic import BaseModel, ConfigDict, create_model, model_validator

# Strings that models use to mean "not reported"; stored as None.
NULL_STRINGS = {"", "n/a", "na", "none", "null", "not reported", "not specified",
                "not stated", "not mentioned", "unknown", "-"}

CONTEXT_SUFFIX = "_context"
ITEM_CONTEXT_KEY = "context"


def _is_null(v: Any) -> bool:
    return v == [] or (isinstance(v, str) and v.strip().lower() in NULL_STRINGS)


def normalise_nulls(data: Any) -> Any:
    """Turn 'N/A', 'not reported', '', [] etc. into None (dicts only)."""
    if isinstance(data, dict):
        return {k: (None if _is_null(v) else v) for k, v in data.items()}
    return data


def is_filled(value: Any) -> bool:
    return value is not None and value != "" and value != []


class ExtractionRecord(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    # Set by the JSON Schema loader.
    source_schema: ClassVar[Optional[dict]] = None     # the JSON Schema file's content
    record_description: ClassVar[str] = ""             # its top-level "description"
    context_optional: ClassVar[frozenset[str]] = frozenset()
    record_key: ClassVar[tuple[str, ...]] = ()           # () = whole record is the key
    context_links: ClassVar[dict[str, str]] = {}         # value field -> context field (explicit)

    @model_validator(mode="before")
    @classmethod
    def _normalise_nulls(cls, data: Any) -> Any:
        """Turn 'N/A', 'not reported', '' etc. into None before validation."""
        return normalise_nulls(data)

    @model_validator(mode="after")
    def _context_for_every_value(self) -> "ExtractionRecord":
        """A filled field with a context field needs its context (evidence rule)."""
        missing = [(name, ctx) for name, ctx in self.context_pairs()
                   if name not in self.context_optional
                   and is_filled(getattr(self, name)) and not is_filled(getattr(self, ctx))]
        if missing:
            raise ValueError(
                "filled without supporting context: " +
                ", ".join(f"{n} is set but {c} is null" for n, c in missing) +
                ". Copy the supporting text verbatim into the context field, "
                "or set the value to null.")
        return self

    # ---- field groups -------------------------------------------------------
    @classmethod
    def llm_field_names(cls) -> list[str]:
        return [
            name for name, f in cls.model_fields.items()
            if not (isinstance(f.json_schema_extra, dict) and f.json_schema_extra.get("llm") is False)
        ]

    @classmethod
    def context_pairs(cls) -> list[tuple[str, str]]:
        """(value field, context field) pairs, e.g. ("setting", "setting_context");
        explicit ``context_links`` (e.g. study_id -> study_context) included."""
        names = cls.llm_field_names()
        pairs = []
        for n in names:
            ctx = cls.context_links.get(n, n + CONTEXT_SUFFIX)
            if ctx in names:
                pairs.append((n, ctx))
        return pairs

    @classmethod
    def context_field_names(cls) -> set[str]:
        return {ctx for _, ctx in cls.context_pairs()}

    @classmethod
    def is_required(cls, name: str) -> bool:
        return cls.model_fields[name].is_required()

    @classmethod
    def evidence(cls, data: dict) -> list[tuple[str, str, str]]:
        """Every non-empty context in a dumped record, as
        ``(value field, path, quote)``; ``path`` is ``"setting_context"`` or
        ``"statistic[1].context"``."""
        out = []
        for name, ctx in cls.context_pairs():
            if is_filled(data.get(ctx)):
                out.append((name, ctx, data[ctx]))
        for name in cls.llm_field_names():
            value = data.get(name)
            if isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, dict) and is_filled(item.get(ITEM_CONTEXT_KEY)):
                        out.append((name, f"{name}[{i}].{ITEM_CONTEXT_KEY}", item[ITEM_CONTEXT_KEY]))
        return out

    # ---- LLM-facing view ----------------------------------------------------
    @classmethod
    def llm_model(cls) -> type[BaseModel]:
        """A copy of the schema containing only the fields the LLM fills."""
        spec = {n: (cls.model_fields[n].annotation, cls.model_fields[n])
                for n in cls.llm_field_names()}
        return create_model(f"{cls.__name__}LLM", __config__=ConfigDict(extra="ignore"), **spec)

    @classmethod
    def llm_json_schema(cls) -> dict:
        """JSON Schema of one record as the LLM must return it (hidden fields
        removed). Uses the source JSON Schema file when there is one."""
        if cls.source_schema is None:
            return cls.llm_model().model_json_schema()
        src = cls.source_schema
        hidden = set(cls.model_fields) - set(cls.llm_field_names())
        return {
            "type": "object",
            **({"description": src["description"]} if src.get("description") else {}),
            "properties": {k: v for k, v in src["properties"].items() if k not in hidden},
            "required": [r for r in src.get("required", []) if r not in hidden],
        }

    @classmethod
    def from_llm(cls, item: dict) -> "ExtractionRecord":
        """Validate one LLM item; non-LLM fields start as None/default."""
        hidden = set(cls.model_fields) - set(cls.llm_field_names())
        clean = {k: v for k, v in item.items() if k not in hidden}
        return cls.model_validate(clean)
