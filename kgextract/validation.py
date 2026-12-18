from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from pydantic import ValidationError
from rapidfuzz import fuzz

from .extraction import Extractor
from .schemas import ExtractionRecord


class ResponseFormatError(ValueError):
    """The answer is not a JSON object/list of records."""


# ---------------------------------------------------------------- parse ---
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_json(text: str) -> Any:
    """Parse a JSON answer (tolerates ```json fences and text around it)."""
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
    return data


def parse_list(text: str, key: str) -> list[Any]:
    """Return the list under ``key`` from an answer like {key: [...]}.

    Also accepts a bare list, an object with a single list value, or a
    single item object.
    """
    data = parse_json(text)
    if isinstance(data, dict):
        if key in data:
            data = data[key]
        elif len(data) == 1 and isinstance(next(iter(data.values())), list):
            data = next(iter(data.values()))   # e.g. {"extractions": [...]}
        else:
            data = [data]
    if data is None:
        data = []
    if not isinstance(data, list):
        raise ResponseFormatError(f"expected a list of {key}, got {type(data).__name__}")
    return data


def parse_response(text: str) -> list[Any]:
    """Return the list of raw record dicts from an answer.

    Accepts {"records": [...]}, a bare list, or a single record object.
    """
    return parse_list(text, "records")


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
    rejected: list[dict] = field(default_factory=list)   # whole records
    removed: list[dict] = field(default_factory=list)    # values removed from accepted records
    attempts: int = 0                     # LLM calls made for this paper
    calls: int = 0
    parse_ok: bool = False
    final_error: Optional[str] = None     # set if no attempt could be parsed
    attempt_errors: list[str] = field(default_factory=list)

    @property
    def n_removed_values(self) -> int:
        return sum(len(r["detail"]) for r in self.removed)


def records_format_hint(schema: type[ExtractionRecord]) -> str:
    names = ", ".join(schema.llm_field_names())
    return ('Return the complete, corrected answer (all records, not only the corrected ones) '
            'as a single JSON object of the form {"records": [...]} where each record has '
            f"exactly these keys: {names}. Use null for unreported optional fields. "
            "Return only the JSON.")


def _retry_message(problem: str, format_hint: str) -> str:
    return f"Your previous answer could not be used:\n{problem}\n\n{format_hint}"


_CUT_OFF_NOTE = (
    "\n\nIMPORTANT: a previous attempt at this task produced a repetitive answer that was "
    "cut off before it finished. List each item only once, never repeat an item, and keep "
    "the answer concise."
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
    result = call_with_retry(extractor, paper_id, messages, record_parser(schema),
                             records_format_hint(schema), max_retries, retry_temperature)
    out.attempts = out.calls = result.attempts
    out.attempt_errors = result.errors
    if not result.ok:
        out.final_error = result.errors[-1] if result.errors else "no answer"
        return out

    valid, invalid = result.value
    out.parse_ok = True
    out.accepted, out.rejected, out.removed = ground_records(
        valid, invalid, result.attempt, paper_text, grounding_threshold, schema)
    return out


# ------------------------------------------------------- reusable pieces ---
# A parser turns the answer text into (value, problem). ``problem`` is None
# when the answer is fully usable; otherwise it is shown to the model in the
# retry, and ``value`` is kept as the best partial result. A parser raises
# ResponseFormatError if nothing usable could be read.
Parser = Callable[[str], tuple[Any, Optional[str]]]


@dataclass
class CallResult:
    value: Any = None          # parsed value of the last parseable attempt
    attempt: int = 0           # attempt that produced ``value``
    attempts: int = 0          # attempts made
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.attempt > 0


def record_parser(schema: type[ExtractionRecord]) -> Parser:
    """Answer {"records": [...]} -> ((valid records, invalid items), problem)."""
    def parse(text: str):
        valid, invalid = check_schema(parse_response(text), schema)
        problem = "\n".join(f"- record {e['index']}: {e['error']}"
                            for e in invalid[:20]) if invalid else None
        return (valid, invalid), problem
    return parse


def call_with_retry(extractor: Extractor, paper_id: str, messages: list[dict],
                    parse: Parser, format_hint: str, max_retries: int = 1,
                    retry_temperature: Optional[float] = None) -> CallResult:
    """One LLM call, parsed by ``parse``; retried up to ``max_retries`` times
    if the answer is unusable (see :func:`validate_with_retry`)."""
    result = CallResult()
    conversation = list(messages) # The prompt message sent to the LLM
    for attempt in range(1, max_retries + 2):
        temperature = retry_temperature if attempt > 1 else None
        raw = extractor.call(paper_id, conversation, attempt, temperature=temperature)
        result.attempts = attempt
        cut_off = raw.get("finish_reason") == "length"
        try:
            value, problem = parse(raw["text"])
            result.value, result.attempt = value, attempt   # later attempts replace earlier
        except ResponseFormatError as err:
            problem = f"- {err}"
            if cut_off:
                problem += " (the answer was cut off at the output token limit)"

        if problem is None:
            break
        result.errors.append(f"attempt {attempt}: {problem}")
        if cut_off:
            conversation = _fresh_retry(messages)
        else:
            conversation = list(messages) + [
                {"role": "assistant", "content": raw["text"]}, #the model's previous answer
                {"role": "user", "content": _retry_message(problem, format_hint)},
            ]
    return result


_ITEM_PATH = re.compile(r"^(\w+)\[(\d+)\]\.")


def record_key(data: dict, schema: type[ExtractionRecord]) -> str:
    """Identity of a record for deduplication (normalised ``record_key`` values)."""
    if not schema.record_key:
        return json.dumps(data, sort_keys=True, ensure_ascii=False)
    return json.dumps([normalise(str(data.get(k) or "")) for k in schema.record_key])


def _remove_ungrounded(data: dict, failures: list[dict],
                       schema: type[ExtractionRecord]) -> list[dict]:
    """Remove the values whose context was not found (in place); returns what was removed."""
    removed = []
    items_to_drop: dict[str, set[int]] = {}
    for f in failures:
        m = _ITEM_PATH.match(f["path"])
        if m:                                      # one statistic/reliability item
            name, idx = m.group(1), int(m.group(2))
            items_to_drop.setdefault(name, set()).add(idx)
            removed.append({**f, "removed": data[name][idx]})
        elif f["field"] in schema.context_optional:  # keep the value, drop its quote
            removed.append({**f, "removed": {f["path"]: data[f["path"]]}})
            data[f["path"]] = None
        else:                                      # drop value and quote
            removed.append({**f, "removed": {f["field"]: data[f["field"]], f["path"]: data[f["path"]]}})
            data[f["field"]] = None
            data[f["path"]] = None
    for name, idxs in items_to_drop.items():
        kept = [it for i, it in enumerate(data[name]) if i not in idxs]
        data[name] = kept or None
    return removed


def ground_records(valid: list[ExtractionRecord], invalid: list[dict], attempt: int,
                   paper_text: str, grounding_threshold: float,
                   schema: type[ExtractionRecord]
                   ) -> tuple[list[dict], list[dict], list[dict]]:
    """Schema-checked records -> (accepted, rejected, removed).

    rejected: whole records (schema_invalid, context_not_found, duplicate).
    removed:  one entry per accepted record that lost optional values
              because their context was not found in ``paper_text``.
    """
    accepted: list[dict] = []
    rejected: list[dict] = [{"reason": "schema_invalid", "attempt": attempt,
                             "detail": e["error"], "record": e["record"]} for e in invalid]
    removed: list[dict] = []
    checker = GroundingChecker(paper_text, grounding_threshold)
    seen: set[str] = set()
    for rec in valid:
        data = rec.model_dump()
        failed_required, failed_optional = [], []
        for value_field, path, quote in schema.evidence(data):
            g = checker.check(quote)
            if not g["found"]:
                entry = {"field": value_field, "path": path, "quote": quote,
                         "method": g["method"], "score": g["score"]}
                (failed_required if schema.is_required(value_field) else failed_optional).append(entry)
        if failed_required:
            rejected.append({"reason": "context_not_found", "attempt": attempt,
                             "detail": failed_required + failed_optional, "record": data})
            continue

        lost = _remove_ungrounded(data, failed_optional, schema) if failed_optional else []
        key = record_key(data, schema)
        if key in seen:
            rejected.append({"reason": "duplicate", "attempt": attempt,
                             "detail": {k: data.get(k) for k in schema.record_key}, "record": data})
            continue
        seen.add(key)
        accepted.append(data)
        if lost:
            removed.append({"reason": "value_removed_context_not_found", "attempt": attempt,
                            "record_index": len(accepted) - 1,
                            "record_key": {k: data.get(k) for k in schema.record_key},
                            "detail": lost})
    return accepted, rejected, removed
