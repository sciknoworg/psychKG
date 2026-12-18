"""Run statistics, written to ``summary.json`` (a file to share).

Computed from the whole run folder, so the numbers also cover resumed
sessions; for a paper processed more than once, its latest manifest entry
counts. ``build_summary`` returns:

    run          folder name, start and finish time, package version
    config       the settings that shape the results (model, prompt,
                 validation, retrieval), from the run's config.yaml
    papers       total, papers per status, papers by records accepted/rejected
    field_counts per LLM field (``field_counts`` below):
        filled    records in which the field is not null
        percent   filled / records_total * 100
        items     (array fields, e.g. statistic) total number of items
        papers    papers with at least one record that has the field
        values_removed  values removed during validation because their
                  context quote was not found in the paper (from ``rejected/``)

run_pipeline.py writes it at the end of every run. To rebuild it for an
existing run folder without calling the LLM:

    python -m kgextract.stats runs/<run-folder> --write
"""

from __future__ import annotations

import argparse
import json
import typing
from collections import Counter
from pathlib import Path
from typing import Optional

import yaml

from .schemas import ExtractionRecord
from .schemas.base import is_filled


def _is_array(annotation) -> bool:
    """True for list[...] inside Optional/Annotated."""
    if typing.get_origin(annotation) is list:
        return True
    return any(_is_array(a) for a in typing.get_args(annotation))


def field_counts(run_dir: Path, schema: type[ExtractionRecord]) -> dict:
    names = schema.llm_field_names()
    filled: Counter = Counter()
    items: Counter = Counter()
    papers: Counter = Counter()
    n_records = n_papers = 0

    for path in sorted((run_dir / "records").glob("*.json")):
        records = json.loads(path.read_text(encoding="utf-8"))
        if records:
            n_papers += 1
        seen_in_paper: set[str] = set()
        for rec in records:
            n_records += 1
            for name in names:
                value = rec.get(name)
                if is_filled(value):
                    filled[name] += 1
                    seen_in_paper.add(name)
                    if isinstance(value, list):
                        items[name] += len(value)
        papers.update(seen_in_paper)

    removed: Counter = Counter()
    for path in (run_dir / "rejected").glob("*.json"):
        for entry in json.loads(path.read_text(encoding="utf-8")):
            if entry.get("reason") == "value_removed_context_not_found":
                removed.update(d["field"] for d in entry["detail"])

    fields = {}
    for name in names:
        row = {"filled": filled[name],
               "percent": round(100 * filled[name] / n_records, 1) if n_records else 0.0,
               "papers": papers[name]}
        if _is_array(schema.model_fields[name].annotation):
            row["items"] = items[name]
        if removed[name]:
            row["values_removed"] = removed[name]
        fields[name] = row
    return {"records_total": n_records, "papers_with_records": n_papers, "fields": fields}


# ------------------------------------------------------------ run summary ---
def _read(path: Path, parse) -> dict:
    return parse(path.read_text(encoding="utf-8")) if path.exists() else {}


def read_manifest(run_dir: Path) -> dict[str, dict]:
    """Latest manifest entry per paper."""
    entries: dict[str, dict] = {}
    path = run_dir / "manifest.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                entries[e["paper_id"]] = e
    return entries


def _config_section(cfg: dict) -> dict:
    """The settings that shape the results (no paths, keys or connection details)."""
    llm, domain = cfg.get("llm", {}), cfg.get("domain", {})
    retrieval = dict(cfg.get("retrieval", {}))
    if retrieval.get("enabled"):
        retrieval.pop("index_dir", None)
        retrieval["queries"] = len(retrieval.get("queries") or [])
    else:
        retrieval = {"enabled": False}
    return {
        "llm": {k: llm.get(k) for k in ("provider", "model", "temperature",
                                       "max_output_tokens", "structured_output")},
        "schema": domain.get("record_schema"),
        "prompts": [domain.get("system_prompt"), domain.get("user_prompt")],
        "prompt": cfg.get("prompt", {}),
        "validation": cfg.get("validation", {}),
        "retrieval": retrieval,
    }


def build_summary(run_dir: Path, schema: type[ExtractionRecord],
                  finished_at: Optional[str] = None) -> dict:
    """The run's summary.json, computed from the whole run folder."""
    info = _read(run_dir / "run_info.json", json.loads)
    cfg = _read(run_dir / "config.yaml", yaml.safe_load)
    entries = list(read_manifest(run_dir).values())
    status = Counter(e["status"] for e in entries)
    ok = [e for e in entries if e["status"] == "ok"]
    finished = [e["finished_at"] for e in entries if e.get("finished_at")]

    def n(rule) -> int:
        return sum(1 for e in ok if rule(e["accepted"], e.get("rejected", 0)))

    return {
        "run": {
            "folder": run_dir.name,
            "started_at": info.get("started_at"),
            "finished_at": finished_at or (max(finished) if finished else None),
            "kgextract_version": info.get("kgextract_version"),
        },
        "config": _config_section(cfg),
        "papers": {
            "total": len(entries),
            "by_status": dict(status.most_common()),
            "with_records": {
                "multiple_accepted_none_rejected": n(lambda a, r: a >= 2 and r == 0),
                "one_accepted_none_rejected": n(lambda a, r: a == 1 and r == 0),
                "multiple_accepted_some_rejected": n(lambda a, r: a >= 2 and r >= 1),
                "one_accepted_some_rejected": n(lambda a, r: a == 1 and r >= 1),
            },
        },
        "field_counts": field_counts(run_dir, schema),
    }


def main() -> None:
    from .config import load_config
    from .schemas import load_schema

    ap = argparse.ArgumentParser(description="Statistics of a run folder (summary.json).")
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--config", help="Config for the schema (default: the run folder's config.yaml).")
    ap.add_argument("--write", action="store_true",
                    help="Rewrite the run's summary.json (keeps its finish time).")
    args = ap.parse_args()
    cfg = load_config(str(args.config or args.run_dir / "config.yaml"))
    schema = load_schema(cfg.domain.record_schema, cfg.project_root)
    path = args.run_dir / "summary.json"
    old = _read(path, json.loads)
    finished_at = (old.get("run") or {}).get("finished_at") or old.get("finished_at")
    summary = build_summary(args.run_dir, schema, finished_at)
    if args.write:
        path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
