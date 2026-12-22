"""Prompt builder: paper.json + template + config -> chat messages.

Templates are plain text files using ``$name`` placeholders
(``string.Template``), so JSON braces in a template need no escaping.

System template (rendered once, identical for every paper of a run):

    $domain_name, $domain_description   from config.domain
    $extraction_schema                  complete JSON Schema of the answer,
                                        generated from the response model

User template (rendered per paper):

    $title                              paper title
    $paper_text                         paper text: the full (possibly truncated)
                                        text, or retrieved chunks when
                                        retrieval is enabled

A placeholder used in the wrong template raises a KeyError.

The property descriptions, types and examples reach the LLM only through
``$extraction_schema``, which is ``response_model.model_json_schema()``,
unmodified, so changing the Pydantic classes updates the prompt.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from string import Template
from typing import TYPE_CHECKING, Optional

from .config import Config
from .schemas import BaseResponse

if TYPE_CHECKING:
    from .retrieval import Chunk, Retriever


@dataclass
class PaperContext:
    """The paper text given to the LLM, plus what grounding needs."""
    paper_id: str
    title: str
    text: str                 # inserted as $paper_text
    full_text: str            # complete paper text, used for grounding checks
    truncated: bool           # full-text mode: text was cut to fit the limit
    n_chars: int              # length of the full paper text
    chunks: Optional[list["Chunk"]] = None   # retrieval mode: chunks in the prompt
    meta: dict = field(default_factory=dict) # "coverage": which sections/tables were given


@dataclass
class BuiltPrompt:
    """The prompt for one paper."""
    context: PaperContext
    messages: list[dict]
    meta: dict = field(default_factory=dict)

    @property
    def paper_id(self) -> str:
        return self.context.paper_id

    @property
    def paper_text(self) -> str:
        return self.context.text

    @property
    def full_text(self) -> str:
        return self.context.full_text

    @property
    def truncated(self) -> bool:
        return self.context.truncated

    @property
    def n_chars(self) -> int:
        return self.context.n_chars


def paper_parts(paper: dict, include_tables: bool = True,
                include_back_matter: bool = True) -> list[tuple[str, str, str]]:
    """The paper as (kind, label, text) parts in prompt order; kind is
    "abstract", "section" or "table" (tables and figures)."""
    parts: list[tuple[str, str, str]] = []
    if paper.get("abstract"):
        parts.append(("abstract", "Abstract", "## Abstract\n" + paper["abstract"]))
    for sec in paper.get("sections", []):
        if sec.get("part") == "back" and not include_back_matter:
            continue
        heading = sec.get("heading") or ("Appendix" if sec.get("part") == "back" else "Section")
        parts.append(("section", heading, f"## {heading}\n{sec['text']}"))
    if include_tables:
        for fig in paper.get("figures", []):
            title = " ".join(x for x in (fig.get("heading"), fig.get("label")) if x) \
                or fig.get("type", "figure").title()
            body = "\n".join(x for x in (fig.get("caption"), fig.get("content")) if x)
            parts.append(("table", title, f"## [{fig.get('type', 'figure').title()}] {title}\n{body}"))
    return parts


def render_paper_text(paper: dict, include_tables: bool = True,
                      include_back_matter: bool = True) -> str:
    """Flatten paper.json into readable text with markdown-style headings."""
    return "\n\n".join(t for _k, _l, t in paper_parts(paper, include_tables, include_back_matter))


def _typographic_quotes(text: str) -> str:
    """Replace plain double quotes by “ and ”. A model that copies a plain one
    into its answer without escaping it ends the JSON string; constrained
    decoding then only allows whitespace, which it repeats up to the token
    limit. The evidence check treats all kinds of double quotes as equal."""
    return re.sub(r'(^|[\s(\[{/\-–—])"', r"\1“", text).replace('"', "”")


def _truncate(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    cut = text.rfind("\n\n", 0, limit)          # end on a paragraph boundary
    if cut < limit * 0.8:
        cut = limit
    return text[:cut], True


def fit_parts(parts: list[tuple[str, str, str]], limit: int) -> tuple[str, dict]:
    """The paper text within ``limit`` characters, and what of it is given.

    Tables come last in the paper text but often hold the statistics, so
    when the paper is too long the text before them is cut first; tables
    are cut only if they alone exceed the limit. Coverage lists every part
    that was cut or left out."""
    sep = "\n\n"
    body = [p for p in parts if p[0] != "table"]
    tables = [p for p in parts if p[0] == "table"]
    table_text = sep.join(t for _k, _l, t in tables)
    body_text = sep.join(t for _k, _l, t in body)
    full = sep.join(x for x in (body_text, table_text) if x)
    if len(full) <= limit:
        given = full
    elif len(table_text) + len(sep) < limit * 0.5:          # keep all tables, cut the text
        given = sep.join(x for x in (_truncate(body_text, limit - len(table_text) - len(sep))[0],
                                     table_text) if x)
    else:                                                   # tables are too long themselves
        given = _truncate(full, limit)[0]
    def status(t: str) -> str:            # "cut": its heading line made it in, the rest not all
        return "full" if t in given else "cut" if t.split("\n", 1)[0] + "\n" in given else "omitted"
    given_parts = [(k, label, status(t)) for k, label, t in parts]
    coverage = {
        "chars_given": len(given), "chars_total": len(full),
        "sections": f"{sum(k != 'table' and s == 'full' for k, _l, s in given_parts)}/{len(body)}",
        "tables": f"{sum(k == 'table' and s == 'full' for k, _l, s in given_parts)}/{len(tables)}",
        "not_given_in_full": [{"kind": k, "label": label, "status": s}
                              for k, label, s in given_parts if s != "full"],
    }
    return given, coverage


class PromptBuilder:
    def __init__(self, cfg: Config, response_model: type[BaseResponse],
                 retriever: Optional["Retriever"] = None):
        self.cfg = cfg
        self.retriever = retriever
        self.user_template = self._load(cfg.domain.user_prompt)
        self.system_prompt = self._load(cfg.domain.system_prompt).substitute(
            domain_name=cfg.domain.name,
            domain_description=cfg.domain.description,
            extraction_schema=json.dumps(response_model.model_json_schema(),
                                         ensure_ascii=False, indent=2))

    def _load(self, path) -> Template:
        return Template(self.cfg.resolve(path).read_text(encoding="utf-8").strip())

    # ---- paper text --------------------------------------------------------
    def paper_char_limit(self) -> int:
        """``prompt.max_paper_chars``, lowered to fit ``llm.context_window``
        if one is set: the window minus the output tokens, the system prompt
        and the user template, at ``prompt.chars_per_token``."""
        limit = self.cfg.prompt.max_paper_chars
        window = self.cfg.llm.context_window
        if window:
            fixed = len(self.system_prompt) + len(self.user_template.template)
            tokens = window - (self.cfg.llm.max_output_tokens or 0) - 100   # chat formatting
            limit = min(limit, int(tokens * self.cfg.prompt.chars_per_token) - fixed)
            if limit <= 0:
                raise ValueError("llm.context_window leaves no room for the paper text")
        return limit

    def context(self, paper: dict) -> PaperContext:
        """Full text (cut to fit, see ``fit_parts``) or, with retrieval, the top chunks."""
        parts = paper_parts(paper, self.cfg.prompt.include_tables, self.cfg.prompt.include_back_matter)
        full_text = "\n\n".join(t for _k, _l, t in parts)
        title = (paper.get("metadata") or {}).get("title") or "(untitled)"
        if self.retriever is not None:
            got = self.retriever.retrieve(paper)
            return PaperContext(paper["paper_id"], title, got.text, full_text, False,
                                len(full_text), chunks=got.chunks, meta={"retrieval": got.meta})
        text, coverage = fit_parts(parts, self.paper_char_limit())
        return PaperContext(paper["paper_id"], title, text, full_text,
                            coverage["chars_given"] < coverage["chars_total"], len(full_text),
                            meta={"coverage": coverage})

    def build(self, paper: dict, ctx: Optional[PaperContext] = None) -> BuiltPrompt:
        ctx = ctx or self.context(paper)
        user_prompt = self.user_template.substitute(title=_typographic_quotes(ctx.title),
                                                    paper_text=_typographic_quotes(ctx.text))
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_prompt}]
        return BuiltPrompt(ctx, messages,
                           meta={"prompt_chars": sum(len(m["content"]) for m in messages)})
