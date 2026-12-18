"""Prompt builder: paper.json + template + config -> chat messages.

Templates are plain text files using ``$name`` placeholders
(``string.Template``), so JSON braces in a template need no escaping.
Available placeholders:

    $domain_name, $domain_description   from config.domain
    $record_description                  the schema's top-level description
                                         (what one record is)
    $required_fields                     bullet list of the schema's required fields
    $conditional_fields                  bullet list of the optional fields
    $field_spec                          both in one list, labelled (required)/(optional)
    $output_example                      JSON example generated from the schema
    $title                               paper title
    $paper_text                          paper text: the full (possibly truncated)
                                         text, or retrieved chunks when
                                         retrieval is enabled

The templates use XML-style sections (<Role>, <Task-Description>,
<Required-Fields>, <Conditional-Fields>, <Critical-Rules>, <Default>,
<Response-Format>, <Article>); the section names are only a convention of
the template files, the code does not parse them.

The field lists and ``$output_example`` come from the schema's field
descriptions and examples, so changing the schema updates the prompt; only
fields the LLM fills are included (``normalized_construct`` is not).
"""

from __future__ import annotations

import json
import typing
from dataclasses import dataclass, field
from string import Template
from typing import TYPE_CHECKING, Any, Optional

from pydantic import BaseModel

from .config import Config
from .schemas import ExtractionRecord
from .schemas.base import CONTEXT_SUFFIX, ITEM_CONTEXT_KEY

if TYPE_CHECKING:
    from .retrieval import Chunk, Retriever

QUOTE_PLACEHOLDER = "<verbatim text from the article>"


@dataclass
class PaperContext:
    """The paper text given to the LLM, plus what grounding needs."""
    paper_id: str
    title: str
    text: str                 # inserted as $paper_text
    full_text: str            # complete paper text, used for grounding checks
    truncated: bool           # full-text mode: text was cut at max_paper_chars
    n_chars: int              # length of the full paper text
    chunks: Optional[list["Chunk"]] = None   # retrieval mode: chunks in the prompt
    meta: dict = field(default_factory=dict)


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


def render_paper_text(paper: dict, include_tables: bool = True,
                      include_back_matter: bool = True) -> str:
    """Flatten paper.json into readable text with markdown-style headings."""
    parts: list[str] = []
    if paper.get("abstract"):
        parts.append("## Abstract\n" + paper["abstract"])
    for sec in paper.get("sections", []):
        if sec.get("part") == "back" and not include_back_matter:
            continue
        heading = sec.get("heading") or ("Appendix" if sec.get("part") == "back" else "Section")
        parts.append(f"## {heading}\n{sec['text']}")
    if include_tables:
        for fig in paper.get("figures", []):
            title = " ".join(x for x in (fig.get("heading"), fig.get("label")) if x) \
                or fig.get("type", "figure").title()
            body = "\n".join(x for x in (fig.get("caption"), fig.get("content")) if x)
            parts.append(f"## [{fig.get('type', 'figure').title()}] {title}\n{body}")
    return "\n\n".join(parts)


def _truncate(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    cut = text.rfind("\n\n", 0, limit)          # end on a paragraph boundary
    if cut < limit * 0.8:
        cut = limit
    return text[:cut], True


def field_spec(schema: type[ExtractionRecord], names: list[str],
               required: Optional[bool] = None, labels: bool = True) -> str:
    """Bullet list ``- name: description (e.g. "example")`` for the prompt.

    ``required=True/False`` keeps only required / optional fields (for the
    <Required-Fields> and <Conditional-Fields> sections); ``labels`` adds
    "(required)"/"(optional)" after the name for a single combined list.
    """
    lines = []
    for name in names:
        f = schema.model_fields[name]
        if required is not None and f.is_required() != required:
            continue
        tag = f" ({'required' if f.is_required() else 'optional'})" if labels else ""
        desc = f.description or ""
        if f.examples:
            desc += f" (e.g. {json.dumps(f.examples[0], ensure_ascii=False)})"
        lines.append(f"- {name}{tag}: {desc}".rstrip())
    return "\n".join(lines) or "- (none)"


def field_values(schema: type[ExtractionRecord], names: list[str]) -> dict:
    """Template values for a field list: $field_spec, $required_fields, $conditional_fields."""
    return {
        "field_spec": field_spec(schema, names),
        "required_fields": field_spec(schema, names, required=True, labels=False),
        "conditional_fields": field_spec(schema, names, required=False, labels=False),
    }


def _item_model(annotation: Any) -> Optional[type[BaseModel]]:
    """The object model inside ``Optional[list[Model]]``, if any."""
    for arg in typing.get_args(annotation):
        found = _item_model(arg)
        if found:
            return found
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    return None


def _item_example(model: type[BaseModel]) -> dict:
    return {n: (QUOTE_PLACEHOLDER if n == ITEM_CONTEXT_KEY
                else f.examples[0] if f.examples else "...")
            for n, f in model.model_fields.items()}


def example_record(schema: type[ExtractionRecord], names: list[str]) -> dict:
    """One example record: field examples where the schema has them; for an
    optional field without an example, null (and null for its context)."""
    example: dict[str, Any] = {}
    for name in names:
        f = schema.model_fields[name]
        item = _item_model(f.annotation)
        if f.examples:
            example[name] = f.examples[0]
        elif item is not None:
            example[name] = [_item_example(item)]
        elif name.endswith(CONTEXT_SUFFIX) and name[:-len(CONTEXT_SUFFIX)] in schema.model_fields:
            example[name] = None   # filled below if its value has an example
        else:
            example[name] = "..." if f.is_required() else None
    for value_field, ctx in schema.context_pairs():
        if example.get(value_field) is not None and ctx in example:
            example[ctx] = QUOTE_PLACEHOLDER
    return example


class PromptBuilder:
    def __init__(self, cfg: Config, schema: type[ExtractionRecord],
                 retriever: Optional["Retriever"] = None):
        self.cfg = cfg
        self.schema = schema
        self.retriever = retriever
        self.system_template = self._load(cfg.domain.system_prompt)
        self.user_template = self._load(cfg.domain.user_prompt)
        names = schema.llm_field_names()
        self.field_values = field_values(schema, names)
        self.output_example = json.dumps({"records": [example_record(schema, names)]},
                                         ensure_ascii=False, indent=2)

    def _load(self, path) -> Template:
        return Template(self.cfg.resolve(path).read_text(encoding="utf-8").strip())

    # ---- paper text --------------------------------------------------------
    def context(self, paper: dict) -> PaperContext:
        """Full text (cut at max_paper_chars) or, with retrieval, the top chunks."""
        full_text = render_paper_text(paper, self.cfg.prompt.include_tables,
                                      self.cfg.prompt.include_back_matter)
        title = (paper.get("metadata") or {}).get("title") or "(untitled)"
        if self.retriever is not None:
            got = self.retriever.retrieve(paper)
            return PaperContext(paper["paper_id"], title, got.text, full_text, False,
                                len(full_text), chunks=got.chunks, meta={"retrieval": got.meta})
        text, truncated = _truncate(full_text, self.cfg.prompt.max_paper_chars)
        return PaperContext(paper["paper_id"], title, text, full_text, truncated, len(full_text))

    def _base_values(self, ctx: PaperContext) -> dict:
        return {
            "domain_name": self.cfg.domain.name,
            "domain_description": self.cfg.domain.description,
            "record_description": self.schema.record_description,
            "title": ctx.title,
            "paper_text": ctx.text,
        }

    def build(self, paper: dict, ctx: Optional[PaperContext] = None) -> BuiltPrompt:
        ctx = ctx or self.context(paper)
        values = {**self._base_values(ctx), **self.field_values,
                  "output_example": self.output_example}
        messages = [{"role": "system", "content": self.system_template.substitute(values)},
                    {"role": "user", "content": self.user_template.substitute(values)}]
        return BuiltPrompt(ctx, messages,
                           meta={"prompt_chars": sum(len(m["content"]) for m in messages)})
