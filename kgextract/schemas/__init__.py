"""Record schemas. A config refers to a schema by import path, e.g.
``kgextract.schemas.psychology:PsychMeasurementRecord``, so a new domain only
needs a new module here (or anywhere importable) and a config entry."""

from __future__ import annotations

import importlib

from .base import ExtractionRecord


def load_schema(import_path: str) -> type[ExtractionRecord]:
    module_name, _, class_name = import_path.partition(":")
    if not class_name:
        raise ValueError(f"Schema path must look like 'module:Class', got {import_path!r}")
    cls = getattr(importlib.import_module(module_name), class_name)
    if not (isinstance(cls, type) and issubclass(cls, ExtractionRecord)):
        raise TypeError(f"{import_path} is not a subclass of ExtractionRecord")
    return cls


__all__ = ["ExtractionRecord", "load_schema"]
