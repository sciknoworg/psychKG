"""Multi-stage extraction: three LLM calls per paper instead of one.

    1. entities   Find the knowledge-graph entities, typed by the schema's
                  ``entity_fields`` (PsychKG: constructs and instruments).
    2. relations  Given that entity list, link the entities into records
                  (construct measured_by instrument) and fill the context
                  fields (population, setting, statistic, reliability).
    3. evidence   Given the numbered relations, copy one verbatim quote that
                  supports each relation.

The three answers are merged into ordinary records and judged by exactly the
same rules as single-pass output (schema check, dedupe, grounding; see
validation.py), so the two modes can be compared run against run.

Each stage has its own small JSON Schema (structured output), its own prompt
template (``domain.stage_prompts``), its own raw files
(``raw/<paper_id>.<stage>.attempt<N>.json``) and its own retry. A paper with
no entities stops after call 1; a paper with no relations stops after call 2.
All stages see the same paper context (full text or retrieved chunks), placed
first in the prompt so that servers with prefix caching can reuse it.

Switch on with ``extraction.mode: multi_stage`` in the config.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from pydantic import ValidationError

from .extraction import Extractor, list_json_schema, response_json_schema
from .prompt_builder import PaperContext, PromptBuilder, example_record, field_spec, field_values
from .schemas import ExtractionRecord
from .schemas.base import normalise_nulls
from .validation import (ResponseFormatError, ValidationOutcome, _format_errors,
                         call_with_retry, check_schema, ground_records, parse_list,
                         records_format_hint)

STAGES = ("entities", "relations", "evidence")


def _key(text: str) -> str:
    return " ".join(str(text).lower().split())


class MultiStageExtractor:
    def __init__(self, extractor: Extractor, builder: PromptBuilder,
                 schema: type[ExtractionRecord], max_retries: int = 1,
                 retry_temperature: Optional[float] = None,
                 grounding_threshold: float = 90.0, save_prompts: bool = False):
        if not schema.entity_fields:
            raise ValueError(f"{schema.__name__} defines no entity_fields; "
                             "multi-stage extraction needs them (see schemas/base.py)")
        self.extractor = extractor
        self.builder = builder
        self.schema = schema
        self.max_retries = max_retries
        self.retry_temperature = retry_temperature
        self.grounding_threshold = grounding_threshold
        self.save_prompts = save_prompts

        self.entity_types = list(schema.entity_fields)
        self.relation_fields = self.entity_types + schema.context_field_names()
        self.relation_model = schema.llm_model(self.relation_fields)
        ev = schema.evidence_field
        self.evidence_field = ev

        # JSON Schemas for structured output, one per stage
        self.json_schemas = {
            "entities": list_json_schema("entities", {
                "type": "object",
                "properties": {"type": {"type": "string", "enum": self.entity_types},
                               "name": {"type": "string"}},
            }),
            "relations": response_json_schema(schema, self.relation_fields),
            "evidence": list_json_schema("evidence", {
                "type": "object",
                "properties": {"relation_id": {"type": "integer"}, ev: {"type": "string"}},
            }),
        }

        # schema-derived prompt parts
        ent_example = [{"type": t, "name": schema.model_fields[t].examples[0]
                        if schema.model_fields[t].examples else "..."} for t in self.entity_types]
        self.values = {
            "entities": {
                "entity_spec": field_spec(schema, self.entity_types, labels=False),
                "entity_types": ", ".join(f"`{t}`" for t in self.entity_types),
                "output_example": json.dumps({"entities": ent_example}, ensure_ascii=False, indent=2),
            },
            "relations": {
                **field_values(schema, self.relation_fields),
                "output_example": json.dumps(
                    {"records": [example_record(schema, self.relation_fields)]},
                    ensure_ascii=False, indent=2),
            },
            "evidence": {
                "evidence_spec": field_spec(schema, [ev], labels=False),
                "output_example": json.dumps(
                    {"evidence": [{"relation_id": 0, **example_record(schema, [ev])}]},
                    ensure_ascii=False, indent=2),
            },
        }
        types = ", ".join(f'"{t}"' for t in self.entity_types)
        self.hints = {
            "entities": ('Return the complete, corrected answer as a single JSON object of the form '
                         '{"entities": [{"type": ..., "name": ...}]} where "type" is one of '
                         f"{types}. Return only the JSON."),
            "relations": records_format_hint(schema, self.relation_fields),
            "evidence": ('Return the complete, corrected answer as a single JSON object of the form '
                         f'{{"evidence": [{{"relation_id": <number>, "{ev}": "<verbatim quote>"}}]}} '
                         "using only relation_id values from the list. Return only the JSON."),
        }

    # ---- parsers (answer text -> (value, problem)) --------------------------
    def _parse_entities(self, text: str):
        items = parse_list(text, "entities")
        found: dict[tuple[str, str], dict] = {}
        bad = []
        for i, it in enumerate(items):
            if (isinstance(it, dict) and it.get("type") in self.entity_types
                    and isinstance(it.get("name"), str) and it["name"].strip()):
                name = it["name"].strip()
                found.setdefault((it["type"], _key(name)), {"type": it["type"], "name": name})
            else:
                bad.append(f"- entity {i}: needs \"type\" in {self.entity_types} and a non-empty "
                           f"\"name\", got {json.dumps(it, ensure_ascii=False)[:150]}")
        return list(found.values()), ("\n".join(bad[:20]) or None)

    def _parse_relations(self, text: str):
        items = parse_list(text, "records")
        valid, invalid = [], []
        for i, it in enumerate(items):
            if not isinstance(it, dict):
                invalid.append({"index": i, "record": it, "error": "record is not an object"})
                continue
            try:
                rel = self.relation_model.model_validate(normalise_nulls(it))
                valid.append({k: v.strip() if isinstance(v, str) else v
                              for k, v in rel.model_dump().items()})
            except ValidationError as err:
                invalid.append({"index": i, "record": it, "error": _format_errors(err)})
        problem = "\n".join(f"- record {e['index']}: {e['error']}"
                            for e in invalid[:20]) if invalid else None
        return (valid, invalid), problem

    def _parse_evidence(self, n_relations: int):
        def parse(text: str):
            items = parse_list(text, "evidence")
            quotes: dict[int, str] = {}
            bad = []
            for i, it in enumerate(items):
                rid = it.get("relation_id") if isinstance(it, dict) else None
                if isinstance(rid, str) and rid.strip().isdigit():
                    rid = int(rid)
                quote = it.get(self.evidence_field) if isinstance(it, dict) else None
                if isinstance(rid, int) and 0 <= rid < n_relations \
                        and isinstance(quote, str) and quote.strip():
                    quotes.setdefault(rid, quote.strip())
                else:
                    bad.append(f"- item {i}: needs a relation_id between 0 and {n_relations - 1} "
                               f"and a non-empty \"{self.evidence_field}\"")
            return quotes, ("\n".join(bad[:20]) or None)
        return parse

    # ---- one stage ------------------------------------------------------------
    def _call(self, out: ValidationOutcome, ctx: PaperContext, stage: str, parse,
              extra_values: Optional[dict] = None):
        messages = self.builder.stage_messages(ctx, stage, {**self.values[stage], **(extra_values or {})})
        if self.save_prompts:
            self.extractor.store.save_prompt(f"{ctx.paper_id}.{stage}", messages)
        result = call_with_retry(
            self.extractor, ctx.paper_id, messages, parse, self.hints[stage],
            self.max_retries, self.retry_temperature, stage=stage,
            json_schema=self.json_schemas[stage],
            schema_name=f"{self.schema.__name__}_{stage}")
        out.calls += result.attempts
        out.attempts = max(out.attempts, result.attempts)
        out.attempt_errors.extend(result.errors)
        if not result.ok:
            out.final_error = result.errors[-1] if result.errors else f"{stage}: no answer"
        return result

    # ---- all stages -------------------------------------------------------------
    def run(self, ctx: PaperContext) -> ValidationOutcome:
        out = ValidationOutcome()

        # 1. entities -------------------------------------------------------------
        r1 = self._call(out, ctx, "entities", self._parse_entities)
        if not r1.ok:
            return out
        entities: list[dict] = r1.value
        out.stages["entities"] = len(entities)
        if not entities:
            out.parse_ok = True
            return out

        # 2. relations + context --------------------------------------------------
        by_type = {t: [e["name"] for e in entities if e["type"] == t] for t in self.entity_types}
        r2 = self._call(out, ctx, "relations", self._parse_relations,
                        {"entities": json.dumps(by_type, ensure_ascii=False, indent=2)})
        if not r2.ok:
            return out
        relations, invalid = r2.value
        for e in invalid:
            out.rejected.append({"reason": "schema_invalid", "stage": "relations",
                                 "attempt": r2.attempt, "detail": e["error"], "record": e["record"]})
        unique, seen = [], set()
        for rel in relations:
            k = json.dumps({f: _key(rel[f]) if isinstance(rel.get(f), str) else rel.get(f)
                            for f in self.relation_fields}, sort_keys=True)
            if k in seen:
                out.rejected.append({"reason": "duplicate", "stage": "relations",
                                     "attempt": r2.attempt, "record": rel})
                continue
            seen.add(k)
            unique.append(rel)
        known = {(t, _key(n)) for t in self.entity_types for n in by_type[t]}
        out.stages["relations"] = len(unique)
        out.stages["relations_with_new_entities"] = sum(
            1 for rel in unique
            if any((t, _key(rel.get(t) or "")) not in known for t in self.entity_types))
        if not unique:
            out.parse_ok = True
            return out

        # 3. evidence -------------------------------------------------------------
        listing = [{"relation_id": i, **{t: rel.get(t) for t in self.entity_types}}
                   for i, rel in enumerate(unique)]
        r3 = self._call(out, ctx, "evidence", self._parse_evidence(len(unique)),
                        {"relations": json.dumps(listing, ensure_ascii=False, indent=2)})
        if not r3.ok:
            for rel in unique:
                out.rejected.append({"reason": "no_evidence", "stage": "evidence",
                                     "attempt": r3.attempts, "record": rel})
            return out
        quotes: dict[int, str] = r3.value
        out.stages["evidence"] = len(quotes)

        merged: list[dict[str, Any]] = []
        for i, rel in enumerate(unique):
            if i in quotes:
                merged.append({**rel, self.evidence_field: quotes[i]})
            else:
                out.rejected.append({"reason": "no_evidence", "stage": "evidence",
                                     "attempt": r3.attempt, "record": rel})

        # 4. same checks as single pass ------------------------------------------
        valid, invalid = check_schema(merged, self.schema)
        accepted, rejected = ground_records(valid, invalid, r3.attempt, ctx.full_text,
                                            self.grounding_threshold)
        out.parse_ok = True
        out.accepted = accepted
        out.rejected.extend(rejected)
        return out


__all__ = ["MultiStageExtractor", "STAGES", "ResponseFormatError"]
