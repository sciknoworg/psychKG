"""Validation of LLM answers.

1. Parse   - read the JSON object (tolerates ```json fences and text around it).
2. Schema  - validate every record with the Pydantic schema.
             If the answer cannot be parsed, or any record is invalid, the LLM
             is asked ONCE more (``validation.max_retries``), with the errors.
3. Ground  - reject records whose justification does not occur in the paper.
             Text is normalised (case, quotes, dashes, whitespace, punctuation)
             and compared exactly, then by fuzzy partial match
             (``validation.grounding_threshold``, 0-100).
4. Dedupe  - drop exact duplicate records.

Every rejected record is kept with its reason, so rejections can be audited.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Optional

from pydantic import ValidationError
from rapidfuzz import fuzz

from .extraction import Extractor
from .schemas import ExtractionRecord


class ResponseFormatError(ValueError):
    """The answer is not a JSON object/list of records."""


# ---------------------------------------------------------------- parse ---
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_response(text: str) -> list[Any]:
    """Return the list of raw record dicts from an answer.

    Accepts {"records": [...]}, a bare list, or a single record object.
    """
    if not text or not text.strip():
        raise ResponseFormatError("empty answer")
    cleaned = _FENCE.sub("", text.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as first_error:
        # Fall back to the outermost {...} or [...] in the text.
        starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i >= 0]
        if not starts:
            raise ResponseFormatError(f"not JSON: {first_error}") from None
        start = min(starts)
        end = max(cleaned.rfind("}"), cleaned.rfind("]"))
        try:
            data = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            raise ResponseFormatError(f"not JSON: {first_error}") from None

    if isinstance(data, dict):
        if "records" in data:
            data = data["records"]
        elif len(data) == 1 and isinstance(next(iter(data.values())), list):
            data = next(iter(data.values()))   # e.g. {"extractions": [...]}
        else:
            data = [data]
    if not isinstance(data, list):
        raise ResponseFormatError(f"expected a list of records, got {type(data).__name__}")
    return data


def _format_errors(err: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'record'}: {e['msg']}"
                     for e in err.errors())


def check_schema(items: list[Any], schema: type[ExtractionRecord]
                 ) -> tuple[list[ExtractionRecord], list[dict]]:
    valid, invalid = [], []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            invalid.append({"index": i, "record": item, "error": "record is not an object"})
            continue
        try:
            valid.append(schema.from_llm(item))
        except ValidationError as err:
            invalid.append({"index": i, "record": item, "error": _format_errors(err)})
    return valid, invalid


# ------------------------------------------------------------ grounding ---
_TRANSLATE = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
    "―": "-", "−": "-", "­": "",
})
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…|\[\.\.\.\]|\[…\])\s*")


def normalise(text: str) -> str:
    """Lower-case, unify quotes/dashes, drop punctuation, collapse spaces."""
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE).lower()
    text = re.sub(r"[^\w\s]", " ", text)       # keeps letters (incl. Greek), digits
    return " ".join(text.split())


class GroundingChecker:
    """Checks whether a quote occurs in one paper's text."""

    def __init__(self, paper_text: str, threshold: float = 90.0):
        self.text = normalise(paper_text)
        self.threshold = threshold

    def check(self, quote: str) -> dict:
        """Returns {"found": bool, "method": str, "score": float}."""
        q = normalise(quote)
        if not q:
            return {"found": False, "method": "empty", "score": 0.0}
        if q in self.text:
            return {"found": True, "method": "exact", "score": 100.0}

        # A quote may join pieces with "..."; each piece must then be found.
        pieces = [normalise(p) for p in _ELLIPSIS.split(quote)]
        pieces = [p for p in pieces if p]
        if len(pieces) > 1:
            scores = [100.0 if p in self.text else self._fuzzy(p) for p in pieces]
            score = min(scores)
            return {"found": score >= self.threshold, "method": "segments", "score": score}

        if self.threshold >= 100:
            return {"found": False, "method": "exact", "score": 0.0}
        score = self._fuzzy(q)
        return {"found": score >= self.threshold, "method": "fuzzy", "score": score}

    def _fuzzy(self, q: str) -> float:
        return round(fuzz.partial_ratio(q, self.text), 1)


# ------------------------------------------------------- full validation ---
@dataclass
class ValidationOutcome:
    accepted: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    attempts: int = 0
    parse_ok: bool = False
    final_error: Optional[str] = None     # set if no attempt could be parsed
    attempt_errors: list[str] = field(default_factory=list)


def _retry_message(problem: str, schema: type[ExtractionRecord]) -> str:
    fields = ", ".join(schema.llm_field_names())
    return (
        "Your previous answer could not be used:\n"
        f"{problem}\n\n"
        "Return the complete, corrected answer as a single JSON object of the form "
        '{"records": [...]} where each record has exactly these keys: '
        f"{fields}. Use null for unreported optional fields. Return only the JSON."
    )


_CUT_OFF_NOTE = (
    "\n\nIMPORTANT: a previous attempt at this task produced a repetitive answer that was "
    "cut off before it finished. List each construct-instrument pair only once, never "
    "repeat a record, and keep the answer concise."
)


def _fresh_retry(messages: list[dict]) -> list[dict]:
    """The original prompt with a warning appended to the last user message.

    Used after a cut-off answer: sending the cut-off answer back would add
    thousands of tokens and invite the model to continue the same loop.
    """
    retry = [dict(m) for m in messages]
    for m in reversed(retry):
        if m["role"] == "user":
            m["content"] += _CUT_OFF_NOTE
            break
    return retry


def validate_with_retry(extractor: Extractor, paper_id: str, messages: list[dict],
                        schema: type[ExtractionRecord], paper_text: str,
                        max_retries: int = 1, grounding_threshold: float = 90.0,
                        retry_temperature: Optional[float] = None
                        ) -> ValidationOutcome:
    """Call the LLM, validate, retry once on schema problems, then ground.

    Retries use ``retry_temperature`` (None = configured temperature), so a
    retry at temperature 0 does not reproduce the same answer. If the answer
    was cut off at the token limit, the retry resends the original prompt
    with a "do not repeat records" note; otherwise the faulty answer and the
    errors are shown to the model so it can correct them.
    """
    out = ValidationOutcome()
    best: Optional[tuple[list[ExtractionRecord], list[dict], int]] = None
    conversation = list(messages)

    for attempt in range(1, max_retries + 2):
        temperature = retry_temperature if attempt > 1 else None
        raw = extractor.call(paper_id, conversation, attempt, temperature=temperature)
        out.attempts = attempt
        cut_off = raw.get("finish_reason") == "length"
        problem = None
        try:
            items = parse_response(raw["text"])
            valid, invalid = check_schema(items, schema)
            best = (valid, invalid, attempt)   # later parseable attempts replace earlier
            if invalid:
                problem = "\n".join(f"- record {e['index']}: {e['error']}" for e in invalid[:20])
        except ResponseFormatError as err:
            problem = f"- {err}"
            if cut_off:
                problem += " (the answer was cut off at the output token limit)"

        if problem is None:
            break
        out.attempt_errors.append(f"attempt {attempt}: {problem}")
        if cut_off:
            conversation = _fresh_retry(messages)
        else:
            conversation = list(messages) + [
                {"role": "assistant", "content": raw["text"]},
                {"role": "user", "content": _retry_message(problem, schema)},
            ]

    if best is None:
        out.final_error = out.attempt_errors[-1] if out.attempt_errors else "no answer"
        return out

    valid, invalid, attempt = best
    out.parse_ok = True
    for e in invalid:
        out.rejected.append({"reason": "schema_invalid", "attempt": attempt,
                             "detail": e["error"], "record": e["record"]})

    checker = GroundingChecker(paper_text, grounding_threshold)
    seen: set[str] = set()
    for rec in valid:
        data = rec.model_dump()
        key = json.dumps(data, sort_keys=True, ensure_ascii=False)
        if key in seen:
            out.rejected.append({"reason": "duplicate", "attempt": attempt, "record": data})
            continue
        seen.add(key)
        grounding = checker.check(rec.evidence())
        if grounding["found"]:
            out.accepted.append(data)
        else:
            out.rejected.append({"reason": "justification_not_found", "attempt": attempt,
                                 "detail": grounding, "record": data})
    return out
