"""Ingestion: turn GROBID TEI XML into one ``paper.json`` per paper.

Output (``<papers_dir>/<paper_id>.json``)::

    {
      "paper_id": "jvs7u",
      "source_file": "data/papers_input_tei_xml/jvs7u.tei.xml",
      "metadata": {"title", "authors": [{"forename", "surname"}], "journal",
                   "year", "doi", "keywords": [...], "language"},
      "abstract": "...",
      "sections": [{"index", "part": "body"|"back", "heading", "text"}],
      "figures":  [{"id", "type": "figure"|"table", "label", "heading",
                    "caption", "content"}],
      "stats": {"n_sections", "n_figures", "n_chars"},
      "parser_version": "..."
    }

The reference list is dropped: it is long, and cited instruments in it are
not instruments used in the study. Nothing here is domain-specific.

Run on its own:  python -m kgextract.ingestion --config configs/psychkg.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Iterable, Optional

from lxml import etree

log = logging.getLogger(__name__)

PARSER_VERSION = "tei-1.0"
NS = {"tei": "http://www.tei-c.org/ns/1.0"}
T = "{http://www.tei-c.org/ns/1.0}"


# ------------------------------------------------------------- helpers ---
def _clean(text: Optional[str]) -> str:
    """Collapse all whitespace (GROBID keeps layout line breaks)."""
    return " ".join(text.split()) if text else ""


def _text(el) -> str:
    return _clean("".join(el.itertext())) if el is not None else ""


def _first(root, xpath: str):
    found = root.xpath(xpath, namespaces=NS)
    return found[0] if found else None


def paper_id_from_path(path: Path) -> str:
    """'jvs7u.tei.xml' -> 'jvs7u'."""
    name = path.name
    for suffix in (".tei.xml", ".xml"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


# ------------------------------------------------------------ metadata ---
def _metadata(header) -> dict:
    bibl = _first(header, "tei:fileDesc/tei:sourceDesc/tei:biblStruct")
    title = _text(_first(header, "tei:fileDesc/tei:titleStmt/tei:title[@type='main']")) \
        or _text(_first(header, "tei:fileDesc/tei:titleStmt/tei:title"))

    authors = []
    if bibl is not None:
        for pers in bibl.xpath("tei:analytic/tei:author/tei:persName", namespaces=NS):
            forename = " ".join(_text(f) for f in pers.xpath("tei:forename", namespaces=NS))
            surname = _text(_first(pers, "tei:surname"))
            if forename or surname:
                authors.append({"forename": forename or None, "surname": surname or None})

    journal = year = doi = None
    if bibl is not None:
        journal = _text(_first(bibl, "tei:monogr/tei:title[@level='j']")) or None
        # Prefer the 'published' date; use its @when, else its text.
        dates = sorted(bibl.xpath("tei:monogr/tei:imprint/tei:date", namespaces=NS),
                       key=lambda d: d.get("type") != "published")
        for date in dates:
            match = re.search(r"(1[89]|20)\d\d", date.get("when") or _text(date))
            if match:
                year = match.group(0)
                break
        doi = _text(_first(bibl, ".//tei:idno[@type='DOI']")) or None

    keywords = []
    kw = _first(header, "tei:profileDesc/tei:textClass/tei:keywords")
    if kw is not None:
        terms = kw.xpath("tei:term", namespaces=NS)
        keywords = [_text(t) for t in terms if _text(t)] if terms else \
            [k.strip() for k in _text(kw).replace(";", ",").split(",") if k.strip()]

    return {
        "title": title or None,
        "authors": authors,
        "journal": journal,
        "year": year,
        "doi": doi,
        "keywords": keywords,
        "language": header.get("{http://www.w3.org/XML/1998/namespace}lang"),
    }


# ------------------------------------------------------------- content ---
def _div_text(div) -> str:
    """Text of a div's own paragraphs (not its nested divs, head or figures)."""
    parts = []
    for child in div:
        if not isinstance(child.tag, str):  # comments / processing instructions
            continue
        if child.tag in (T + "head", T + "div", T + "figure"):
            continue
        text = _text(child)
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def _sections(root, part: str, start: int) -> list[dict]:
    sections = []
    for div in root.iter(T + "div"):
        if div.get("type") == "references":
            continue
        if any(a.get("type") == "references" for a in div.iterancestors(T + "div")):
            continue
        heading = _text(_first(div, "tei:head"))
        text = _div_text(div)
        if not text:
            continue
        sections.append({"index": start + len(sections), "part": part,
                         "heading": heading or None, "text": text})
    return sections


def _figures(text_el) -> list[dict]:
    figures = []
    for fig in text_el.iter(T + "figure"):
        rows = []
        for row in fig.iter(T + "row"):
            cells = [_text(c) for c in row.xpath("tei:cell", namespaces=NS)]
            if any(cells):
                rows.append(" | ".join(cells))
        caption = _text(_first(fig, "tei:figDesc"))
        content = "\n".join(rows)
        if not (caption or content):
            continue
        figures.append({
            "id": fig.get("{http://www.w3.org/XML/1998/namespace}id"),
            "type": "table" if fig.get("type") == "table" else "figure",
            "label": _text(_first(fig, "tei:label")) or None,
            "heading": _text(_first(fig, "tei:head")) or None,
            "caption": caption or None,
            "content": content or None,
        })
    return figures


# ---------------------------------------------------------------- main ---
def parse_tei(path: str | Path, project_root: Optional[Path] = None) -> dict:
    """Parse one TEI XML file into the paper dict described above."""
    path = Path(path)
    tree = etree.parse(str(path), etree.XMLParser(recover=True, huge_tree=True))
    root = tree.getroot()
    header = _first(root, "tei:teiHeader")
    text_el = _first(root, "tei:text")
    if header is None or text_el is None:
        raise ValueError("missing teiHeader or text element")

    abstract_el = _first(header, "tei:profileDesc/tei:abstract")
    abstract = ""
    if abstract_el is not None:
        paras = [_text(p) for p in abstract_el.iter(T + "p")]
        abstract = "\n\n".join(p for p in paras if p) or _text(abstract_el)

    body = _first(text_el, "tei:body")
    back = _first(text_el, "tei:back")
    sections = _sections(body, "body", 0) if body is not None else []
    if back is not None:
        sections += _sections(back, "back", len(sections))
    figures = _figures(text_el)

    source = path.resolve()
    if project_root is not None:
        try:
            source = source.relative_to(project_root)
        except ValueError:
            pass

    n_chars = len(abstract) + sum(len(s["text"]) for s in sections) \
        + sum(len(f["caption"] or "") + len(f["content"] or "") for f in figures)
    return {
        "paper_id": paper_id_from_path(path),
        "source_file": str(source),
        "metadata": _metadata(header),
        "abstract": abstract or None,
        "sections": sections,
        "figures": figures,
        "stats": {"n_sections": len(sections), "n_figures": len(figures), "n_chars": n_chars},
        "parser_version": PARSER_VERSION,
    }


def ingest_dir(tei_dir: Path, out_dir: Path, overwrite: bool = False,
               project_root: Optional[Path] = None,
               only: Optional[Iterable[str]] = None) -> dict:
    """Parse every TEI file in ``tei_dir`` into ``out_dir``. Returns counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    only = set(only) if only else None
    stats = {"parsed": 0, "skipped_existing": 0, "empty": 0, "failed": 0, "failures": {}}
    for path in sorted(tei_dir.glob("*.xml")):
        pid = paper_id_from_path(path)
        if only and pid not in only:
            continue
        out = out_dir / f"{pid}.json"
        if out.exists() and not overwrite:
            stats["skipped_existing"] += 1
            continue
        try:
            paper = parse_tei(path, project_root)
        except Exception as exc:  # malformed XML etc.: record and continue
            stats["failed"] += 1
            stats["failures"][pid] = str(exc)
            log.warning("Could not parse %s: %s", path.name, exc)
            continue
        if not paper["sections"] and not paper["abstract"]:
            stats["empty"] += 1
            log.warning("%s has no body text or abstract", path.name)
        out.write_text(json.dumps(paper, ensure_ascii=False, indent=2), encoding="utf-8")
        stats["parsed"] += 1
    return stats


def main() -> None:
    from .config import load_config

    ap = argparse.ArgumentParser(description="Parse TEI XML into paper.json files.")
    ap.add_argument("--config", default="configs/psychkg.yaml")
    ap.add_argument("--overwrite", action="store_true", help="Re-parse existing papers.")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    stats = ingest_dir(cfg.resolve(cfg.paths.tei_dir), cfg.resolve(cfg.paths.papers_dir),
                       args.overwrite, cfg.project_root)
    print(json.dumps({k: v for k, v in stats.items() if k != "failures"}, indent=2))
    if stats["failures"]:
        print("Failures:", json.dumps(stats["failures"], indent=2))


if __name__ == "__main__":
    main()
