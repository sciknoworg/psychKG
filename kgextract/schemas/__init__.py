"""Response models. The config names one with ``domain.response_model``, as an
import path ``module:Class``, e.g. ``kgextract.schemas.psychkg:ExtractionResponse``."""

from __future__ import annotations

import importlib

from .base import BaseRecord, BaseResponse, EvidenceItem


def load_response_model(ref: str) -> type[BaseResponse]:
    """Import the response model named by ``ref``."""
    module_name, _, class_name = ref.partition(":")
    if not class_name:
        raise ValueError(f"response_model must be 'module:Class', got {ref!r}")
    cls = getattr(importlib.import_module(module_name), class_name)
    if not (isinstance(cls, type) and issubclass(cls, BaseResponse)):
        raise TypeError(f"{ref} is not a subclass of BaseResponse")
    return cls


__all__ = ["BaseRecord", "BaseResponse", "EvidenceItem", "load_response_model"]
