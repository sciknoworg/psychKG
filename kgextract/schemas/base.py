"""Domain-independent building blocks for response models.

A domain defines its extraction schema as Pydantic classes (see
:mod:`kgextract.schemas.psychkg`), the only definition of the schema. The JSON
Schema in the system prompt, the structured-output format sent through
Instructor and the validation of the answer are all derived from them.

Every property is structurally required. A property that the article may not
report is nullable (``X | None`` without a default): the key must be present,
its value may be null. Unexpected properties are rejected.

Evidence (context) properties
-----------------------------
* ``<name>_context`` is the verbatim evidence for ``<name>``. Pairs with other
  names are listed in ``context_links`` (study_id -> study_context).
* A property that is an array of :class:`EvidenceItem` carries one piece of
  evidence per item.

Cross-field rules (a runtime validator, not visible in the JSON Schema): when a
property with a context property is filled, its context must be filled too
(properties in ``context_optional`` are exempt); and a filled context needs a
filled value. Whether a context occurs in the article is checked later, in
:mod:`kgextract.validation`.
"""

from __future__ import annotations

import types
import typing
from typing import Annotated, Any, ClassVar

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

# Strings that models use to mean "not reported"; read as null.
NULL_STRINGS = {"", "n/a", "na", "none", "null", "not reported", "not specified",
                "not stated", "not mentioned", "unknown", "-"}

CONTEXT_SUFFIX = "_context"
ITEM_CONTEXT_KEY = "context"

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def _is_null(v: Any) -> bool:
    return v == [] or (isinstance(v, str) and v.strip().lower() in NULL_STRINGS)


def is_filled(value: Any) -> bool:
    return value is not None and value != "" and value != []


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceItem(StrictModel):
    """Base of array items: one value with its own evidence. Subclasses
    define ``value`` and ``context`` with their descriptions."""


class BaseRecord(StrictModel):
    """Base of a domain's record model."""

    record_key: ClassVar[tuple[str, ...]] = ()             # properties that identify a record
    context_links: ClassVar[dict[str, str]] = {}           # value -> context, if not <name>_context
    context_optional: ClassVar[frozenset[str]] = frozenset()   # may be filled without context

    @model_validator(mode="before")
    @classmethod
    def _normalise_nulls(cls, data: Any) -> Any:
        """Read 'N/A', 'not reported', '', [] etc. as null. For a mandatory
        property the null is then a validation error."""
        if isinstance(data, dict):
            return {k: (None if _is_null(v) else v) for k, v in data.items()}
        return data

    @model_validator(mode="after")
    def _context_for_every_value(self) -> "BaseRecord":
        missing = [(name, ctx) for name, ctx in self.context_pairs()
                   if name not in self.context_optional
                   and is_filled(getattr(self, name)) and not is_filled(getattr(self, ctx))]
        if missing:
            raise ValueError(
                "filled without supporting context: " +
                ", ".join(f"{n} is set but {c} is null" for n, c in missing) +
                ". Copy the supporting text verbatim into the context field, "
                "or set the value to null.")
        orphaned = [(name, ctx) for name, ctx in self.context_pairs()
                    if is_filled(getattr(self, ctx)) and not is_filled(getattr(self, name))]
        if orphaned:
            raise ValueError(
                "context without a value: " +
                ", ".join(f"{c} is set but {n} is null" for n, c in orphaned) +
                ". Fill the value the context supports, or set both to null.")
        return self

    # ---- property groups ----------------------------------------------------
    @classmethod
    def field_names(cls) -> list[str]:
        return list(cls.model_fields)

    @classmethod
    def is_nullable(cls, name: str) -> bool:
        annotation = cls.model_fields[name].annotation
        return (typing.get_origin(annotation) in (typing.Union, types.UnionType)
                and type(None) in typing.get_args(annotation))

    @classmethod
    def is_array(cls, name: str) -> bool:
        def has_list(annotation) -> bool:
            return typing.get_origin(annotation) is list or any(
                has_list(a) for a in typing.get_args(annotation))
        return has_list(cls.model_fields[name].annotation)

    @classmethod
    def context_pairs(cls) -> list[tuple[str, str]]:
        """(value property, context property) pairs, e.g. ("population", "population_context")."""
        pairs = ((n, cls.context_links.get(n, n + CONTEXT_SUFFIX)) for n in cls.model_fields)
        return [(n, ctx) for n, ctx in pairs if ctx in cls.model_fields]

    @classmethod
    def evidence(cls, data: dict) -> list[tuple[str, str, str]]:
        """Every non-empty context in a dumped record, as
        ``(value property, path, quote)``; ``path`` is ``"population_context"``
        or ``"statistic[1].context"``."""
        out = [(name, ctx, data[ctx]) for name, ctx in cls.context_pairs() if is_filled(data.get(ctx))]
        for name in cls.model_fields:
            value = data.get(name)
            if isinstance(value, list):
                out += [(name, f"{name}[{i}].{ITEM_CONTEXT_KEY}", item[ITEM_CONTEXT_KEY])
                        for i, item in enumerate(value)]
        return out


class BaseResponse(StrictModel):
    """Base of a domain's response model; subclasses define ``records``."""

    @classmethod
    def record_model(cls) -> type[BaseRecord]:
        return typing.get_args(cls.model_fields["records"].annotation)[0]
