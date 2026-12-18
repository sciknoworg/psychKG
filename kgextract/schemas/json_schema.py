"""Build a record class (a Pydantic model) from a JSON Schema file.

Supported JSON Schema: an object whose properties are strings, numbers,
integers, booleans, arrays, or objects, optionally nullable via
``anyOf: [<type>, {"type": "null"}]`` (or ``"type": [<type>, "null"]``).
``minLength``/``maxLength``/``minItems``/``maxItems`` are enforced.

Non-standard keys read by the pipeline (and removed before the schema is
sent to the LLM):

    "llm": false                (property) the LLM does not fill this field
    "context_required": false   (property) the field may be filled without
                                its context (see schemas/base.py)
    "context_of": "<field>"     (property) this field is the context of
                                <field>, for pairs that do not follow the
                                <name>_context naming (study_context -> study_id)
    "record_key": [...]         (top level) fields that identify a record;
                                two accepted records with the same values
                                are duplicates

Properties not listed in ``required`` are optional and default to None.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Annotated, Any, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model

from .base import ExtractionRecord

_SCALARS = {"string": str, "integer": int, "number": float, "boolean": bool}


class _Item(BaseModel):
    """Base for nested objects (e.g. statistic items)."""
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


def _class_name(*parts: str) -> str:
    return "".join(p[:1].upper() + p[1:] for part in parts for p in re.split(r"[^A-Za-z0-9]+", part) if p)


def _split_nullable(prop: dict) -> tuple[dict, bool]:
    """Return (the non-null type schema, nullable)."""
    if "anyOf" in prop:
        options = [o for o in prop["anyOf"] if o.get("type") != "null"]
        if len(options) != 1:
            raise ValueError(f"anyOf must be one type plus null, got {prop['anyOf']}")
        return options[0], len(options) < len(prop["anyOf"])
    if isinstance(prop.get("type"), list):
        types = [t for t in prop["type"] if t != "null"]
        if len(types) != 1:
            raise ValueError(f"type list must be one type plus null, got {prop['type']}")
        return {**prop, "type": types[0]}, len(types) < len(prop["type"])
    return prop, False


def _field_kwargs(prop: dict) -> dict:
    kwargs: dict[str, Any] = {}
    for key in ("title", "description", "examples"):
        if key in prop:
            kwargs[key] = prop[key]
    return kwargs


def _annotation(prop: dict, name: str) -> Any:
    """Python type for one (non-null) JSON Schema type."""
    t = prop.get("type")
    if t in _SCALARS:
        limits = {k2: prop[k1] for k1, k2 in (("minLength", "min_length"), ("maxLength", "max_length"))
                  if k1 in prop and t == "string"}
        return Annotated[_SCALARS[t], Field(**limits)] if limits else _SCALARS[t]
    if t == "array":
        if "items" not in prop:
            raise ValueError(f"{name}: array needs 'items'")
        item_schema, item_nullable = _split_nullable(prop["items"])
        item = _annotation(item_schema, name + "Item")
        if item_nullable:
            item = Optional[item]
        limits = {k2: prop[k1] for k1, k2 in (("minItems", "min_length"), ("maxItems", "max_length"))
                  if k1 in prop}
        return Annotated[list[item], Field(**limits)] if limits else list[item]
    if t == "object":
        return _object_model(prop, name, _Item)
    raise ValueError(f"{name}: unsupported JSON Schema type {t!r}")


def _object_model(spec: dict, name: str, base: type[BaseModel]) -> type[BaseModel]:
    required = set(spec.get("required", []))
    fields: dict[str, Any] = {}
    for prop_name, prop in spec.get("properties", {}).items():
        inner, nullable = _split_nullable(prop)
        annotation = _annotation(inner, _class_name(name, prop_name))
        kwargs = _field_kwargs(prop)
        if "description" not in kwargs and "description" in inner:
            kwargs["description"] = inner["description"]
        if "examples" not in kwargs and "examples" in inner:
            kwargs["examples"] = inner["examples"]
        extra = {k: prop[k] for k in ("llm", "context_required", "context_of") if k in prop}
        if extra:
            kwargs["json_schema_extra"] = extra
        if prop_name in required:
            default = ...
            if nullable:
                annotation = Optional[annotation]
        else:
            default = prop.get("default")
            annotation = Optional[annotation]
        fields[prop_name] = (annotation, Field(default, **kwargs))
    with warnings.catch_warnings():
        # e.g. "construct" shadows pydantic's deprecated BaseModel.construct(); never used
        warnings.filterwarnings("ignore", message="Field name .* shadows an attribute",
                                category=UserWarning)
        return create_model(name, __base__=base, **fields)


def load_json_schema_model(path: str | Path) -> type[ExtractionRecord]:
    """Read a JSON Schema file and return the record class it describes."""
    path = Path(path)
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("type") != "object" or not isinstance(spec.get("properties"), dict):
        raise ValueError(f"{path}: the schema must be an object with 'properties'")
    links = {p["context_of"]: n for n, p in spec["properties"].items() if "context_of" in p}
    for key, names in (("required", spec.get("required", [])),
                       ("record_key", spec.get("record_key", [])), ("context_of", list(links))):
        unknown = [r for r in names if r not in spec["properties"]]
        if unknown:
            raise ValueError(f"{path}: '{key}' names unknown properties: {unknown}")

    model = _object_model(spec, _class_name(spec.get("title") or path.stem), ExtractionRecord)
    model.source_schema = spec
    model.record_description = spec.get("description", "")
    model.record_key = tuple(spec.get("record_key", ()))
    model.context_links = links
    model.context_optional = frozenset(
        n for n, p in spec["properties"].items() if p.get("context_required") is False)
    return model
