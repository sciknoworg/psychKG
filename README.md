<p align="center">
  <img src="docs/assets/logo_psych_kg.png" alt="psychKG logo" width="220">
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+">
</p>

**psychKG** extracts structured, evidence-grounded records from psychology research papers with large language models (LLMs). Each record links a psychological construct to the instrument used to measure it, together with the study, population, setting, statistics and reliability estimates, and a verbatim quote from the paper for every extracted value. The records form the basis of a knowledge graph of psychological constructs and their measures.

```
PDF ──GROBID──▶ TEI XML ──ingestion──▶ paper.json ──[retrieval]──▶ prompt ──LLM──▶ records ──validation──▶ runs/<run>/records/
```

### Key features

- **Evidence-grounded extraction.** Every extracted value carries a verbatim quote, which is checked against the paper text. Unsupported values are rejected or removed, and every rejection is logged with its reason.
- **Schema-driven.** A single JSON Schema file defines the record, the prompt's field descriptions, the LLM's structured-output format and the validation model.
- **Multiple LLM backends.** KISSKI / GWDG Chat AI (default), OpenAI, any OpenAI-compatible server, or a local Hugging Face model.
- **Reproducible runs.** Each run is stored in its own folder with its configuration, raw LLM answers and statistics, and interrupted runs can be resumed.

---

## Contents

1. [Requirements](#1-requirements)
2. [Installation](#2-installation)
3. [Quick start](#3-quick-start)
4. [Pipeline overview](#4-pipeline-overview)
5. [Configuration](#5-configuration)
6. [Output](#6-output)
7. [Command-line reference](#7-command-line-reference)
8. [Project structure](#8-project-structure)
9. [Citation](#9-citation)
10. [License and contact](#10-license-and-contact)

---

## 1. Requirements

| Requirement | Notes |
|---|---|
| Python 3.10 or newer | Check with `python --version`. |
| An LLM backend | A **KISSKI / GWDG Chat AI** API key (default), an **OpenAI** API key, or a GPU for a local **Hugging Face** model. |
| TEI XML of the papers | Produced from PDFs by [GROBID](https://github.com/kermitt2/grobid). The PsychKG corpus of 1,618 papers is included in `data/papers_input_tei_xml/`. |

**KISSKI access.** API keys can be requested via the [KISSKI LLM service page](https://kisski.gwdg.de/en/leistungen/2-02-llm-service/). Available models are listed in the [Chat AI model catalog](https://docs.ai.gwdg.de/en/services/chat-ai/usage/models/index.html).

---

## 2. Installation

```bash
git clone https://github.com/sciknoworg/psychKG-pilot.git
cd psychKG-pilot

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add the API key for your backend (`KISSKI_API_KEY` or `OPENAI_API_KEY`).

Verify the installation without calling an LLM:

```bash
python run_pipeline.py --dry-run --limit 5
```

---

## 3. Quick start

```bash
python run_pipeline.py --limit 5                        # test run on 5 papers
python run_pipeline.py                                  # full corpus
python run_pipeline.py --resume runs/<run-folder>       # continue an interrupted run
```

Each run creates a folder in `runs/`. The accepted records are written to its `records/` folder, one JSON file per paper, and the run statistics to `summary.json`.

---

## 4. Pipeline overview

| Step | Module | Description |
|---|---|---|
| 1. Ingestion | `kgextract/ingestion.py` | TEI XML → `paper.json` (title, abstract, sections, tables) |
| 2. Retrieval *(optional, off by default)* | `kgextract/retrieval.py` | Selects the most relevant passages of the paper with a BM25 index |
| 3. Prompt construction | `kgextract/prompt_builder.py` | Paper text + prompt templates + schema → chat messages |
| 4. Extraction | `kgextract/extraction.py` | One LLM call per paper with structured output (JSON Schema) |
| 5. Validation | `kgextract/validation.py` | Schema check (one retry with the errors), grounding of every quote, deduplication |

### Record schema

The record is defined in `schemas/psychkg_record.json`. One record is created per unique combination of construct, instrument, study and population.

| Field | Required | Description |
|---|---|---|
| `study_id` / `study_context` | No | Study label (`Study 1`, `Experiment 2`, …) and the quote naming the study |
| `construct` / `construct_context` | **Yes** | The construct, e.g. `self-esteem`, and its quote |
| `construct_description` | No | The authors' definition of the construct |
| `measured_by` / `measured_by_context` | **Yes** | The instrument, e.g. `Rosenberg Self-Esteem Scale`, and its quote |
| `measured_by_description` | No | Items, subscales, response format and scoring |
| `experimental_task` / `experimental_task_context` | No | Task or paradigm performed by participants |
| `non_psychological_predictor` / `non_psychological_predictor_context` | No | A non-psychological predictor, e.g. age or income |
| `population` / `population_context` | No | The sample |
| `setting` / `setting_context` | No | Where and how the data were collected |
| `statistic` | No | List of `{"value": "r = .52", "context": "<quote>"}` |
| `reliability` | No | List of `{"value": "α = .88", "context": "<quote>"}` |
| `justification` | **Yes** | A short explanation in the model's own words |

### Validation

- **Schema check and retry.** If the answer cannot be parsed or a record breaks the schema, the LLM is asked once more with the errors.
- **Grounding.** Every quote must occur in the paper (exact match or a fuzzy match score of at least `grounding_threshold`, default 90). If the quote for `construct` or `measured_by` is not found, the record is rejected; if another quote is not found, only that value is removed.
- **Deduplication.** Records with the same construct, instrument, study and population are kept once.

Rejected records and removed values are written to `rejected/<paper_id>.json` with the reason.

---

## 5. Configuration

All settings are in `configs/psychkg.yaml`. Any value can be overridden on the command line with `--set section.key=value`. The most important settings:

| Setting | Default | Description |
|---|---|---|
| `llm.provider` | `kisski` | `kisski`, `openai` or `huggingface` |
| `llm.model` | `qwen3.6-35b-a3b` | Model name at the provider |
| `llm.max_output_tokens` | `32000` | Includes the model's reasoning tokens |
| `retrieval.enabled` | `false` | Use retrieved passages instead of the full text |
| `validation.grounding_threshold` | `90` | Minimum fuzzy match score (0–100) for a quote |

```bash
python run_pipeline.py --set llm.provider=openai --set llm.model=gpt-4.1
python run_pipeline.py --set retrieval.enabled=true
```

---

## 6. Output

```
runs/<run-folder>/
├── config.yaml            configuration used, including overrides
├── records/<id>.json      accepted records (the result)
├── rejected/<id>.json     rejected records and removed values, with reasons
├── raw/                   raw LLM answers
├── manifest.jsonl         one line per paper: status, record counts, errors
├── summary.json           run statistics
└── run.log                warnings and errors
```

| Paper status | Meaning |
|---|---|
| `ok` | At least one record accepted |
| `no_records` | Valid answer, but no record accepted |
| `skipped_empty` | No text after ingestion |
| `invalid_response` | No usable answer after the retry |
| `error` | API or network failure; retried by `--resume` |

`summary.json` contains the run information, configuration, paper counts and field counts. It can be rebuilt for an existing run without LLM calls:

```bash
python -m kgextract.stats runs/<run-folder> --write
```

---

## 7. Command-line reference

```
python run_pipeline.py [options]

--config PATH         configuration file (default: configs/psychkg.yaml)
--set KEY=VALUE       override a configuration value; repeatable
--papers ID,ID,...    process only these paper IDs
--limit N             process at most N papers
--run-name NAME       custom run folder name
--resume RUN_DIR      continue a run: finished papers are skipped, failed papers are retried
--reingest            re-parse TEI files that have already been ingested
--dry-run             build prompts only; no LLM calls
```

When resuming, use the same configuration and `--set` overrides that started the run.

---

## 8. Project structure

```
configs/                  run configuration
schemas/                  record schema (JSON Schema)
prompts/                  system and user prompt templates
kgextract/                extraction pipeline
run_pipeline.py           command-line entry point
scripts/                  standalone helpers: GROBID conversion (grobid/), ORKG upload (orkg/)
tests/                    unit tests (python -m unittest discover -s tests)
data/papers_input_tei_xml/  input corpus (TEI XML)
runs/                     one folder per run (git-ignored)
```

---

## 9. Citation

If you use this repository in your work, please cite:

> D'Souza, J., & Wulff, D. (2025). *psychKG-pilot: A Minimal Knowledge Graph for Psychology via LLM-based Structured Extraction* (Version 0.1.0) [Computer software]. TIB & MPIB. https://github.com/sciknoworg/psychKG-pilot

```bibtex
@software{dsouza2025psychkg,
  author       = {D'Souza, Jennifer and Wulff, Dirk},
  title        = {psychKG-pilot: A Minimal Knowledge Graph for Psychology via LLM-based Structured Extraction},
  year         = 2025,
  version      = {0.1.0},
  publisher    = {TIB & MPIB},
  url          = {https://github.com/sciknoworg/psychKG-pilot}
}
```

---

## 10. License and contact

This project is licensed under the [MIT License](./LICENSE). For questions, feedback or ideas, please open an issue on GitHub.
