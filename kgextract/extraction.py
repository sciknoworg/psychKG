"""LLM calls with structured output, with every raw answer saved in a dated
run folder. Used by both extraction modes: single pass (one call per paper,
see validation.py) and multi stage (three calls per paper, see multistage.py).

Run folder layout (``<runs_dir>/<YYYY-MM-DD_HHMMSS>_<provider>_<model>/``)::

    config.yaml           exact config used (for reproducibility)
    run_info.json         start time, backend, schema, mode, package version
    response_schema.json  JSON Schema(s) sent to the LLM (one per stage in multi-stage mode)
    raw/<paper_id>.attempt<N>.json           raw LLM answer + request metadata (single pass)
    raw/<paper_id>.<stage>.attempt<N>.json   same, per stage (multi stage)
    prompts/<paper_id>.json          full prompt (only if run.save_prompts)
    records/<paper_id>.json          accepted records          (validation)
    rejected/<paper_id>.json         rejected records + reason (validation)
    manifest.jsonl        one status line per processed paper
    summary.json          totals at the end of the run
    run.log               log output
"""

from __future__ import annotations

import copy
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml

from . import __version__
from .llm import LLMClient
from .schemas import ExtractionRecord


# ------------------------------------------------------- response schema ---
def _strictify(node: Any) -> Any:
    """Make a Pydantic JSON Schema valid for strict structured output:
    every object lists all properties as required, has
    additionalProperties=false, and carries no defaults/titles."""
    if isinstance(node, dict):
        node = {k: _strictify(v) for k, v in node.items() if k not in ("default", "title")}
        if node.get("type") == "object" and "properties" in node:
            node["required"] = list(node["properties"])
            node["additionalProperties"] = False
        return node
    if isinstance(node, list):
        return [_strictify(v) for v in node]
    return node


def list_json_schema(key: str, item: dict) -> dict:
    """Strict JSON Schema of an answer {key: [<item>, ...]}."""
    item = copy.deepcopy(item)
    item.pop("examples", None)
    for prop in item.get("properties", {}).values():
        prop.pop("examples", None)
    defs = item.pop("$defs", None)
    wrapper = {"type": "object", "properties": {key: {"type": "array", "items": item}}}
    if defs:
        wrapper["$defs"] = defs
    return _strictify(wrapper)


def response_json_schema(schema: type[ExtractionRecord],
                         fields: Optional[list[str]] = None) -> dict:
    """JSON Schema of the expected answer: {"records": [<record>, ...]}.

    Optional fields stay nullable (anyOf string/null) but are required keys,
    which is what strict mode expects. Hidden fields are not included;
    ``fields`` restricts the record to a subset of the LLM fields.
    """
    return list_json_schema("records", schema.llm_model(fields).model_json_schema())


# ------------------------------------------------------------ run folder ---
def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-")[:60]


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)  # atomic: no half-written files if the run is killed


class RunStore:
    """Creates and writes into one run folder."""

    SUBDIRS = ("raw", "records", "rejected", "prompts")

    def __init__(self, run_dir: Path):
        self.dir = run_dir
        for sub in self.SUBDIRS:
            (run_dir / sub).mkdir(parents=True, exist_ok=True)

    @classmethod
    def create(cls, runs_dir: Path, provider: str, model: str,
               name: Optional[str] = None) -> "RunStore":
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        folder = f"{stamp}_{_slug(name)}" if name else f"{stamp}_{provider}_{_slug(model)}"
        return cls(runs_dir / folder)

    # metadata --------------------------------------------------------------
    def write_run_info(self, cfg, llm: LLMClient, schema: type[ExtractionRecord],
                       response_schema: dict, extra: Optional[dict] = None) -> None:
        """``response_schema``: the answer schema, or {stage: schema} in multi-stage mode."""
        cfg_dump = cfg.model_dump(mode="json")
        (self.dir / "config.yaml").write_text(
            yaml.safe_dump(cfg_dump, sort_keys=False, allow_unicode=True), encoding="utf-8")
        info_path = self.dir / "run_info.json"
        info = json.loads(info_path.read_text()) if info_path.exists() else {}
        info.setdefault("started_at", datetime.now(timezone.utc).isoformat())
        info.update({
            "kgextract_version": __version__,
            "llm": llm.describe(),
            "domain": cfg.domain.name,
            "schema": cfg.domain.record_schema,
            "schema_fields": list(schema.model_fields),
            "llm_fields": schema.llm_field_names(),
            "extraction_mode": cfg.extraction.mode,
            "retrieval": cfg.retrieval.enabled,
            **(extra or {}),
        })
        _write_json(info_path, info)
        _write_json(self.dir / "response_schema.json", response_schema)

    # per-paper files ----------------------------------------------------------
    def save_raw(self, paper_id: str, attempt: int, data: dict,
                 stage: Optional[str] = None) -> Path:
        name = f"{paper_id}.{stage}.attempt{attempt}" if stage else f"{paper_id}.attempt{attempt}"
        path = self.dir / "raw" / f"{name}.json"
        _write_json(path, data)
        return path

    def save_prompt(self, paper_id: str, messages: list[dict]) -> None:
        _write_json(self.dir / "prompts" / f"{paper_id}.json", messages)

    def save_records(self, paper_id: str, records: list[dict]) -> None:
        _write_json(self.dir / "records" / f"{paper_id}.json", records)

    def save_rejected(self, paper_id: str, rejected: list[dict]) -> None:
        path = self.dir / "rejected" / f"{paper_id}.json"
        if rejected:
            _write_json(path, rejected)
        elif path.exists():
            path.unlink()

    def append_manifest(self, entry: dict) -> None:
        with open(self.dir / "manifest.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def read_manifest(self) -> dict[str, dict]:
        """Latest manifest entry per paper (used to resume a run)."""
        path = self.dir / "manifest.jsonl"
        entries: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    e = json.loads(line)
                    entries[e["paper_id"]] = e
        return entries

    def write_summary(self, summary: dict) -> None:
        _write_json(self.dir / "summary.json", summary)


# -------------------------------------------------------------- extractor ---
class Extractor:
    """Sends one prompt to the LLM and saves the raw answer."""

    def __init__(self, llm: LLMClient, schema: type[ExtractionRecord], store: RunStore):
        self.llm = llm
        self.store = store
        self.schema_name = schema.__name__
        self.response_schema = response_json_schema(schema)

    def call(self, paper_id: str, messages: list[dict], attempt: int = 1,
             temperature: Optional[float] = None, stage: Optional[str] = None,
             json_schema: Optional[dict] = None, schema_name: Optional[str] = None) -> dict:
        """Call the LLM once; returns (and stores) the raw answer record.

        ``temperature`` overrides the configured one (None = configured).
        ``stage``/``json_schema``/``schema_name`` are set by multi-stage
        extraction; by default the full record schema is used."""
        called_at = datetime.now(timezone.utc).isoformat()
        response = self.llm.generate(messages, json_schema or self.response_schema,
                                     schema_name or self.schema_name, temperature=temperature)
        raw = {
            "paper_id": paper_id,
            **({"stage": stage} if stage else {}),
            "attempt": attempt,
            "called_at": called_at,
            **response.to_dict(),
        }
        self.store.save_raw(paper_id, attempt, raw, stage)
        return raw
