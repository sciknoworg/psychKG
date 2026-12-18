"""Record schemas. The config names the schema with ``domain.record_schema``:

* a JSON Schema file, e.g. ``schemas/psychkg_record.json`` (the usual case), or
* a Python class by import path, ``module:Class``, subclassing ExtractionRecord.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Optional

from .base import ExtractionRecord
from .json_schema import load_json_schema_model


def load_schema(ref: str, root: Optional[Path] = None) -> type[ExtractionRecord]:
    """Load the record class named by ``ref`` (relative paths resolved against ``root``)."""
    if ref.lower().endswith(".json"):
        path = Path(ref)
        if not path.is_absolute() and root is not None:
            path = root / path
        return load_json_schema_model(path)

    module_name, _, class_name = ref.partition(":")
    if not class_name:
        raise ValueError(f"record_schema must be a .json file or 'module:Class', got {ref!r}")
    cls = getattr(importlib.import_module(module_name), class_name)
    if not (isinstance(cls, type) and issubclass(cls, ExtractionRecord)):
        raise TypeError(f"{ref} is not a subclass of ExtractionRecord")
    return cls


__all__ = ["ExtractionRecord", "load_schema", "load_json_schema_model"]
