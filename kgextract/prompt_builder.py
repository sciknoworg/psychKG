"""Prompt builder: paper.json + template + config -> chat messages.

Templates are plain text files using ``$name`` placeholders
(``string.Template``), so JSON braces in a template need no escaping.
Available placeholders:

    $domain_name, $domain_description   from config.domain
    $field_spec                          bullet list generated from the schema
    $output_example                      JSON example generated from the schema
    $title                               paper title
    $paper_text                          full paper text (see render_paper_text)

``$field_spec`` and ``$output_example`` come from the schema's field
descriptions and examples, so changing the schema updates the prompt; only
fields the LLM fills are included (``normalized_construct`` is not).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from string import Template
from typing import Optional

from .config import Config
from .schemas import ExtractionRecord


@dataclass
class BuiltPrompt:
    paper_id: str
    messages: list[dict]
    paper_text: str           # text inserted into the prompt (possibly truncated)
    full_text: str            # complete paper text, used for grounding checks
    truncated: bool
    n_chars: int              # length of the full paper text
    meta: dict = field(default_factory=dict)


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


class PromptBuilder:
    def __init__(self, cfg: Config, schema: type[ExtractionRecord]):
        self.cfg = cfg
        self.schema = schema
        self.system_template = Template(
            cfg.resolve(cfg.domain.system_prompt).read_text(encoding="utf-8").strip())
        self.user_template = Template(
            cfg.resolve(cfg.domain.user_prompt).read_text(encoding="utf-8").strip())
        self.field_spec = self._field_spec()
        self.output_example = self._output_example()

    # ---- schema-derived prompt parts ------------------------------------
    def _field_spec(self) -> str:
        lines = []
        for name in self.schema.llm_field_names():
            f = self.schema.model_fields[name]
            req = "required" if f.is_required() else "optional"
            lines.append(f"- `{name}` ({req}): {f.description or ''}".rstrip())
        return "\n".join(lines)

    def _output_example(self) -> str:
        example = {}
        for name in self.schema.llm_field_names():
            f = self.schema.model_fields[name]
            example[name] = f.examples[0] if f.examples else "..."
        return json.dumps({"records": [example]}, ensure_ascii=False, indent=2)

    # ---- public API -----------------------------------------------------
    def build(self, paper: dict) -> BuiltPrompt:
        full_text = render_paper_text(paper, self.cfg.prompt.include_tables,
                                      self.cfg.prompt.include_back_matter)
        text, truncated = _truncate(full_text, self.cfg.prompt.max_paper_chars)
        values = {
            "domain_name": self.cfg.domain.name,
            "domain_description": self.cfg.domain.description,
            "field_spec": self.field_spec,
            "output_example": self.output_example,
            "title": (paper.get("metadata") or {}).get("title") or "(untitled)",
            "paper_text": text,
        }
        messages = [
            {"role": "system", "content": self.system_template.substitute(values)},
            {"role": "user", "content": self.user_template.substitute(values)},
        ]
        return BuiltPrompt(
            paper_id=paper["paper_id"], messages=messages, paper_text=text,
            full_text=full_text, truncated=truncated, n_chars=len(full_text),
            meta={"prompt_chars": sum(len(m["content"]) for m in messages)},
        )
