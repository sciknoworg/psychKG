#!/usr/bin/env python
"""Run the full extraction pipeline.

    ingestion -> [retrieval] -> prompt builder -> extraction -> validation

    One LLM call per paper (plus one retry if the answer breaks the schema).
    retrieval.enabled: pass the top-ranked chunks of each paper instead of
    the whole text.

Examples:
    # whole corpus with the backend set in the config
    python run_pipeline.py --config configs/psychkg.yaml

    # try 5 papers first
    python run_pipeline.py --limit 5

    # switch backend without editing the config
    python run_pipeline.py --set llm.provider=openai --set llm.model=gpt-4.1

    # build prompts only, no LLM calls (checks sizes / truncation; builds the
    # retrieval index when retrieval is enabled)
    python run_pipeline.py --dry-run

    # retrieval of the most relevant chunks instead of the full text
    python run_pipeline.py --set retrieval.enabled=true

    # continue an interrupted run (finished papers are skipped, errors retried)
    python run_pipeline.py --resume runs/2026-11-26_101500_kisski_meta-llama-3.1-8b-instruct
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from kgextract.config import load_config
from kgextract.extraction import Extractor, RunStore
from kgextract.ingestion import ingest_dir
from kgextract.llm import create_llm
from kgextract.prompt_builder import PromptBuilder
from kgextract.retrieval import Retriever, attach_chunk_ids
from kgextract.schemas import load_schema
from kgextract.stats import build_summary
from kgextract.validation import validate_with_retry

log = logging.getLogger("kgextract")
DONE_STATUSES = {"ok", "no_records", "skipped_empty"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/psychkg.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="Override a config value, e.g. llm.model=gpt-4.1 (repeatable).")
    ap.add_argument("--papers", help="Comma-separated paper ids to process (default: all).")
    ap.add_argument("--limit", type=int, help="Process at most N papers.")
    ap.add_argument("--resume", type=Path, help="Existing run folder to continue.")
    ap.add_argument("--run-name", help="Name for the run folder instead of provider_model.")
    ap.add_argument("--reingest", action="store_true", help="Re-parse TEI files that are already ingested.")
    ap.add_argument("--dry-run", action="store_true", help="Build prompts only; no LLM calls.")
    return ap.parse_args()


def setup_logging(log_file: Path | None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "urllib3"):  # one line per HTTP request otherwise
        logging.getLogger(noisy).setLevel(logging.WARNING)


def select_papers(papers_dir: Path, ids: str | None, limit: int | None) -> list[Path]:
    paths = sorted(papers_dir.glob("*.json"))
    if ids:
        wanted = {i.strip() for i in ids.split(",") if i.strip()}
        paths = [p for p in paths if p.stem in wanted]
        missing = wanted - {p.stem for p in paths}
        if missing:
            log.warning("Unknown paper ids (not ingested): %s", ", ".join(sorted(missing)))
    return paths[:limit] if limit else paths


def main() -> int:
    args = parse_args()
    setup_logging(None)
    cfg = load_config(args.config, args.overrides)
    schema = load_schema(cfg.domain.record_schema, cfg.project_root)

    # 1. Ingestion ------------------------------------------------------------
    papers_dir = cfg.resolve(cfg.paths.papers_dir)
    stats = ingest_dir(cfg.resolve(cfg.paths.tei_dir), papers_dir, args.reingest, cfg.project_root,
                       only=args.papers.split(",") if args.papers else None)
    log.info("Ingestion: %d parsed, %d already ingested, %d failed",
             stats["parsed"], stats["skipped_existing"], stats["failed"])

    paper_paths = select_papers(papers_dir, args.papers, None)
    retriever = None
    if cfg.retrieval.enabled:
        retriever = Retriever(cfg.retrieval, cfg.resolve(cfg.retrieval.index_dir),
                              cfg.prompt.include_tables, cfg.prompt.include_back_matter)
    builder = PromptBuilder(cfg, schema, retriever)
    log.info("Schema: %s (%d LLM fields); retrieval: %s", cfg.domain.record_schema,
             len(schema.llm_field_names()), "on" if retriever else "off (full text)")

    if args.dry_run:  # 2. prompts only ---------------------------------------
        if args.limit:
            paper_paths = paper_paths[:args.limit]
        truncated, sizes, ctx_sizes, chunk_counts = [], [], [], []
        for path in tqdm(paper_paths, desc="Building prompts", unit="paper"):
            paper = json.loads(path.read_text(encoding="utf-8"))
            if not paper.get("sections") and not paper.get("abstract"):
                continue
            built = builder.build(paper)
            sizes.append(built.meta["prompt_chars"])
            ctx_sizes.append(len(built.context.text))
            if built.context.chunks is not None:
                chunk_counts.append(len(built.context.chunks))
            if built.truncated:
                truncated.append(built.paper_id)

        def describe(xs):
            return {"min": min(xs, default=0), "max": max(xs, default=0),
                    "mean": round(sum(xs) / max(len(xs), 1))}
        report = {
            "papers": len(sizes),
            "retrieval": bool(retriever),
            "prompt_chars": describe(sizes),
            "paper_context_chars": describe(ctx_sizes),
            "approx_input_tokens_total": sum(sizes) // 4,
            "truncated": len(truncated), "truncated_ids": truncated,
        }
        if retriever:
            report["chunks_per_prompt"] = describe(chunk_counts)
            report["index_dir"] = str(retriever.index_dir)
        print(json.dumps(report, indent=2))
        return 0

    # 3. Run folder + backend ----------------------------------------------------
    runs_dir = cfg.resolve(cfg.paths.runs_dir)
    store = RunStore(args.resume.resolve()) if args.resume else \
        RunStore.create(runs_dir, cfg.llm.provider, cfg.llm.model, args.run_name)
    setup_logging(store.dir / "run.log")
    log.info("Run folder: %s", store.dir)

    llm = create_llm(cfg.llm)
    extractor = Extractor(llm, schema, store)
    store.write_run_info(cfg, llm, schema, extractor.response_schema,
                         {"ingestion": {k: v for k, v in stats.items() if k != "failures"}})

    done = {pid for pid, e in store.read_manifest().items() if e["status"] in DONE_STATUSES}
    todo = [p for p in paper_paths if p.stem not in done]
    if args.limit:
        todo = todo[:args.limit]
    log.info("%d papers to process (%d already done in this run)", len(todo), len(done))

    # 4. Extraction + validation per paper --------------------------------------
    for path in tqdm(todo, desc="Extracting", unit="paper"):
        paper = json.loads(path.read_text(encoding="utf-8"))
        pid = paper["paper_id"]
        started = time.perf_counter()
        entry = {"paper_id": pid, "finished_at": None}
        try:
            if not paper.get("sections") and not paper.get("abstract"):
                entry.update(status="skipped_empty")
                continue
            ctx = builder.context(paper)
            if ctx.truncated:
                log.warning("%s: paper text truncated from %d to %d chars",
                            pid, ctx.n_chars, len(ctx.text))

            built = builder.build(paper, ctx)
            if cfg.run.save_prompts:
                store.save_prompt(pid, built.messages)
            outcome = validate_with_retry(
                extractor, pid, built.messages, schema, ctx.full_text,
                cfg.validation.max_retries, cfg.validation.grounding_threshold,
                cfg.validation.retry_temperature)
            if ctx.chunks is not None:
                attach_chunk_ids(outcome.accepted, ctx.chunks, schema)

            store.save_records(pid, outcome.accepted)
            store.save_rejected(pid, outcome.rejected + outcome.removed)
            if not outcome.parse_ok:
                status = "invalid_response"
                log.warning("%s: no valid answer after %d attempts: %s",
                            pid, outcome.attempts, outcome.final_error)
            else:
                status = "ok" if outcome.accepted else "no_records"
            entry.update(status=status, attempts=outcome.attempts, calls=outcome.calls,
                         accepted=len(outcome.accepted), rejected=len(outcome.rejected),
                         values_removed=outcome.n_removed_values,
                         truncated=ctx.truncated, errors=outcome.attempt_errors)
            if "retrieval" in ctx.meta:
                entry["retrieval"] = ctx.meta["retrieval"]
        except KeyboardInterrupt:
            log.warning("Interrupted. Resume with: --resume %s", store.dir)
            raise
        except Exception as exc:  # API failure after transport retries, etc.
            entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
            log.error("%s: %s", pid, entry["error"])
        finally:
            if "status" in entry:
                entry["finished_at"] = datetime.now(timezone.utc).isoformat()
                entry["seconds"] = round(time.perf_counter() - started, 2)
                store.append_manifest(entry)

    # 5. Summary (over the whole run folder, including resumed parts) -----------
    summary = build_summary(store.dir, schema, finished_at=datetime.now(timezone.utc).isoformat())
    store.write_summary(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    n_errors = summary["papers"]["by_status"].get("error", 0)
    if n_errors:
        log.warning("%d papers failed with errors; rerun with --resume %s to retry them.",
                    n_errors, store.dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
