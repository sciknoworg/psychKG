from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import instructor
from instructor.core import IncompleteOutputException, InstructorRetryException
from instructor.core.hooks import Hooks
from openai import OpenAI, OpenAIError
from pydantic import ValidationError

from .schemas import BaseResponse

MODES = {
    "json_schema": instructor.Mode.JSON_SCHEMA,
    "tools": instructor.Mode.TOOLS,
    "json": instructor.Mode.JSON,
    "md_json": instructor.Mode.MD_JSON,
}

_CUT_OFF_NOTE = (
    "\n\nIMPORTANT: a previous attempt at this task was cut off before it finished, because it "
    "repeated itself or broke the JSON. List each record and each array item only once, and never "
    "write a plain double quote inside a value (use “ and ”). Do not merge or leave out records to save space."
)


@dataclass
class Attempt:
    """One LLM call and its outcome."""
    attempt: int
    called_at: str
    request: dict                          # everything sent, messages and schema included
    text: str = ""                         # raw answer
    model: Optional[str] = None
    finish_reason: Optional[str] = None
    usage: Optional[dict] = None
    latency_s: Optional[float] = None
    error: Optional[str] = None            # why the answer was not accepted; None = valid

    def to_dict(self) -> dict:
        """For the raw/ folder. The schema and the original prompt are stored
        once per run; only the messages added by a retry are kept here."""
        d = asdict(self)
        messages = d["request"].pop("messages", [])
        for key in ("response_format", "tools", "tool_choice"):
            if key in d["request"]:
                d["request"][key] = "see request_schema.json"
        d["request"]["retry_messages"] = messages[2:]
        return d


@dataclass
class LLMResult:
    response: Optional[BaseResponse]       # validated answer; None if no attempt was valid
    attempts: list[Attempt] = field(default_factory=list)


def _format_error(err: Exception) -> str:
    if isinstance(err, ValidationError):
        return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'answer'}: {e['msg']}" for e in err.errors())
    return f"{type(err).__name__}: {err}"


def _with_cut_off_note(messages: list[dict]) -> list[dict]:
    """The original prompt with a warning. Sending the cut-off answer back
    would add thousands of tokens and invite the same loop."""
    retry = [dict(m) for m in messages]
    retry[-1]["content"] += _CUT_OFF_NOTE
    return retry


class LLMClient:
    def __init__(self, cfg, client: Optional[OpenAI] = None):
        """``cfg`` is an LLMConfig; ``client`` replaces the OpenAI client in tests."""
        self.cfg = cfg
        client = client or OpenAI(api_key=cfg.api_key(), base_url=cfg.base_url,
                                  timeout=cfg.timeout, max_retries=cfg.max_retries)
        self.client = instructor.from_openai(client, mode=MODES[cfg.structured_output])

    def describe(self) -> dict[str, Any]:
        return {"provider": self.cfg.provider, "model": self.cfg.model, "base_url": self.cfg.base_url,
                "structured_output": self.cfg.structured_output, "strict": self.cfg.strict}

    def _params(self, temperature: Optional[float]) -> dict:
        params: dict = {"model": self.cfg.model}
        if temperature is not None:
            params["temperature"] = temperature
        if self.cfg.max_output_tokens is not None:
            params[self.cfg.token_param] = self.cfg.max_output_tokens
        params.update(self.cfg.extra_params)
        return params

    @staticmethod
    def _answer_text(message) -> str:
        if message.tool_calls:
            return message.tool_calls[0].function.arguments or ""
        return message.content or ""

    def extract(self, messages: list[dict], response_model: type[BaseResponse],
                max_retries: int = 1, cut_off_temperature: Optional[float] = None,
                on_attempt: Optional[Callable[[Attempt], None]] = None) -> LLMResult:
        """Ask for a ``response_model``; at most ``1 + max_retries`` LLM calls.

        Raises the OpenAI error if the API call itself fails. ``on_attempt``
        receives every answered attempt, also if a later call fails.
        """
        attempts: list[Attempt] = []
        started = 0.0

        def on_request(**kwargs):
            nonlocal started
            attempts.append(Attempt(len(attempts) + 1, datetime.now(timezone.utc).isoformat(),
                                    copy.deepcopy(kwargs)))
            started = time.perf_counter()

        def on_response(completion):
            a = attempts[-1]
            a.latency_s = round(time.perf_counter() - started, 3)
            a.model = getattr(completion, "model", None)
            a.usage = completion.usage.model_dump() if getattr(completion, "usage", None) else None
            if completion.choices:
                a.finish_reason = completion.choices[0].finish_reason
                a.text = self._answer_text(completion.choices[0].message)

        def on_parse_error(err):
            attempts[-1].error = _format_error(err)

        hooks = Hooks()
        hooks.on("completion:kwargs", on_request)
        hooks.on("completion:response", on_response)
        hooks.on("parse:error", on_parse_error)

        conversation, temperature = messages, self.cfg.temperature
        response = None
        try:
            while len(attempts) <= max_retries:
                n_before = len(attempts)
                try:
                    response = self.client.chat.completions.create(
                        messages=conversation, response_model=response_model,
                        max_retries=max_retries - len(attempts), strict=self.cfg.strict,
                        hooks=hooks, **self._params(temperature))
                    break
                except IncompleteOutputException:
                    if len(attempts) == n_before:      # not recorded: would loop forever
                        raise
                    attempts[-1].error = "the answer was cut off at the output token limit"
                    conversation = _with_cut_off_note(messages)
                    if cut_off_temperature is not None:
                        temperature = cut_off_temperature
                except InstructorRetryException as err:
                    if isinstance(err.__cause__, OpenAIError):
                        attempts.pop()                 # the call that failed has no answer
                        raise err.__cause__
                    if attempts and attempts[-1].error is None:
                        attempts[-1].error = _format_error(err.__cause__ or err)
                    break                              # retry budget used up
        finally:
            for a in attempts:
                if on_attempt:
                    on_attempt(a)
        return LLMResult(response, attempts)
