"""Tests for the JSON-Schema-driven record schema, validation and retry.

Run:  python -m unittest discover -s tests -v
No LLM is called: a fake extractor returns canned answers.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kgextract.config import load_config  # noqa: E402
from kgextract.extraction import response_json_schema  # noqa: E402
from kgextract.prompt_builder import PromptBuilder  # noqa: E402
from kgextract.retrieval import Chunk, attach_chunk_ids  # noqa: E402
from kgextract.schemas import load_schema  # noqa: E402
from kgextract.validation import ground_records, validate_with_retry  # noqa: E402

SCHEMA_FILE = ROOT / "schemas" / "psychkg_record.json"

PAPER = (
    "Study 1 examined students. Participants were 120 undergraduate students (60 women). "
    "Self-esteem was assessed using the Rosenberg Self-Esteem Scale. "
    "The scale showed good internal consistency (α = .88). "
    "Self-esteem correlated with life satisfaction, r = .52, p < .001. "
    "Data were collected with an online survey."
)


def record(**overrides) -> dict:
    base = {
        "study_id": "Study 1",
        "study_context": "Study 1 examined students.",
        "construct": "self-esteem",
        "construct_context": "Self-esteem was assessed using the Rosenberg Self-Esteem Scale.",
        "construct_description": None,
        "measured_by": "Rosenberg Self-Esteem Scale",
        "measured_by_context": "Self-esteem was assessed using the Rosenberg Self-Esteem Scale.",
        "measured_by_description": None,
        "experimental_task": None,
        "experimental_task_context": None,
        "non_psychological_predictor": None,
        "non_psychological_predictor_context": None,
        "population": "120 undergraduate students",
        "population_context": "Participants were 120 undergraduate students (60 women).",
        "setting": "online survey",
        "setting_context": "Data were collected with an online survey.",
        "statistic": [{"value": "r = .52, p < .001",
                       "context": "Self-esteem correlated with life satisfaction, r = .52, p < .001."}],
        "reliability": [{"value": "α = .88",
                         "context": "The scale showed good internal consistency (α = .88)."}],
        "justification": "The Method section names the RSES as the self-esteem measure.",
    }
    base.update(overrides)
    return base


class FakeExtractor:
    """Returns the queued answers in order and remembers every conversation."""

    def __init__(self, answers: list[str]):
        self.answers = list(answers)
        self.calls: list[dict] = []

    def call(self, paper_id, messages, attempt=1, temperature=None):
        self.calls.append({"messages": [dict(m) for m in messages], "attempt": attempt,
                           "temperature": temperature})
        return {"text": self.answers.pop(0), "finish_reason": "stop"}


class SchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.S = load_schema(str(SCHEMA_FILE))

    def test_fields(self):
        names = self.S.llm_field_names()
        self.assertNotIn("normalized_construct", names)          # "llm": false
        self.assertIn("normalized_construct", self.S.model_fields)
        self.assertEqual({n for n in self.S.model_fields if self.S.is_required(n)},
                         {"construct", "construct_context", "measured_by",
                          "measured_by_context", "justification"})
        self.assertEqual(self.S.context_optional, frozenset({"study_id"}))
        self.assertEqual(self.S.context_pairs(), [
            ("study_id", "study_context"), ("construct", "construct_context"),
            ("measured_by", "measured_by_context"), ("experimental_task", "experimental_task_context"),
            ("non_psychological_predictor", "non_psychological_predictor_context"),
            ("population", "population_context"), ("setting", "setting_context")])
        self.assertEqual(self.S.record_key, ("construct", "measured_by", "study_id", "population"))

    def test_valid_record(self):
        rec = self.S.from_llm(record())
        self.assertEqual(rec.statistic[0].value, "r = .52, p < .001")
        paths = [p for _, p, _ in self.S.evidence(rec.model_dump())]
        self.assertIn("statistic[0].context", paths)
        self.assertIn("reliability[0].context", paths)
        self.assertIn("population_context", paths)

    def test_value_without_context_is_schema_error(self):
        with self.assertRaises(ValidationError) as cm:
            self.S.from_llm(record(population_context=None))
        self.assertIn("population is set but population_context is null", str(cm.exception))

    def test_study_id_may_lack_context(self):
        self.S.from_llm(record(study_context=None))

    def test_stat_item_needs_context(self):
        with self.assertRaises(ValidationError):
            self.S.from_llm(record(statistic=[{"value": "r = .52"}]))

    def test_nulls_and_empty_list(self):
        rec = self.S.from_llm(record(statistic=[], setting="N/A", setting_context="not reported"))
        self.assertIsNone(rec.statistic)
        self.assertIsNone(rec.setting)

    def test_missing_required(self):
        with self.assertRaises(ValidationError):
            self.S.from_llm(record(construct_context=None))

    def test_response_schema_is_strict(self):
        rs = response_json_schema(self.S)
        item = rs["properties"]["records"]["items"]
        self.assertNotIn("normalized_construct", item["properties"])
        self.assertEqual(set(item["required"]), set(item["properties"]))
        self.assertFalse(item["additionalProperties"])
        stat_obj = item["properties"]["statistic"]["anyOf"][0]["items"]
        self.assertEqual(stat_obj["required"], ["value", "context"])
        text = json.dumps(rs)
        for key in ('"examples"', '"llm"', '"context_required"', '"context_of"', '"minLength"',
                    '"default"', '"record_key"'):
            self.assertNotIn(key, text)


class GroundingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.S = load_schema(str(SCHEMA_FILE))

    def ground(self, *recs):
        valid = [self.S.from_llm(r) for r in recs]
        return ground_records(valid, [], 1, PAPER, 90, self.S)

    def test_all_grounded(self):
        acc, rej, rem = self.ground(record())
        self.assertEqual((len(acc), len(rej), len(rem)), (1, 0, 0))

    def test_required_context_not_found_rejects_record(self):
        acc, rej, _ = self.ground(record(construct_context="Self-worth was measured by a novel inventory."))
        self.assertEqual(len(acc), 0)
        self.assertEqual(rej[0]["reason"], "context_not_found")
        self.assertEqual(rej[0]["detail"][0]["path"], "construct_context")

    def test_optional_context_not_found_removes_value(self):
        acc, rej, rem = self.ground(record(setting_context="Testing took place in a quiet laboratory room."))
        self.assertEqual(len(rej), 0)
        self.assertIsNone(acc[0]["setting"])
        self.assertIsNone(acc[0]["setting_context"])
        self.assertEqual(acc[0]["population"], "120 undergraduate students")   # others kept
        self.assertEqual(rem[0]["detail"][0]["removed"]["setting"], "online survey")

    def test_bad_stat_item_removed_others_kept(self):
        stats = [record()["statistic"][0],
                 {"value": "d = 0.9", "context": "The effect size was very large, d = 0.9."}]
        acc, _, rem = self.ground(record(statistic=stats))
        self.assertEqual([s["value"] for s in acc[0]["statistic"]], ["r = .52, p < .001"])
        self.assertEqual(rem[0]["detail"][0]["path"], "statistic[1].context")

    def test_only_stat_item_removed_gives_null(self):
        acc, _, _ = self.ground(record(statistic=[{"value": "d = 0.9",
                                                  "context": "The effect size was very large, d = 0.9."}]))
        self.assertIsNone(acc[0]["statistic"])

    def test_study_context_not_found_keeps_study_id(self):
        acc, _, rem = self.ground(record(study_context="In Experiment 4 we recruited children."))
        self.assertEqual(acc[0]["study_id"], "Study 1")
        self.assertIsNone(acc[0]["study_context"])
        self.assertEqual(len(rem), 1)

    def test_duplicate_combination(self):
        acc, rej, _ = self.ground(record(), record(justification="Same pair, other wording.",
                                                   construct="Self-Esteem"))
        self.assertEqual(len(acc), 1)
        self.assertEqual(rej[0]["reason"], "duplicate")

    def test_other_population_is_not_duplicate(self):
        other = record(population=None, population_context=None)
        acc, rej, _ = self.ground(record(), other)
        self.assertEqual((len(acc), len(rej)), (2, 0))

    def test_chunk_ids(self):
        acc, _, _ = self.ground(record())
        chunks = [Chunk("c000", "Method", "text", PAPER[:150]), Chunk("c001", "Results", "text", PAPER[150:])]
        attach_chunk_ids(acc, chunks, self.S)
        self.assertEqual(acc[0]["chunk_ids"]["population_context"], "c000")
        self.assertEqual(acc[0]["chunk_ids"]["setting_context"], "c001")


class RetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.S = load_schema(str(SCHEMA_FILE))

    def test_retry_sends_answer_and_errors(self):
        bad = json.dumps({"records": [record(), record(construct="life satisfaction",
                                                       population_context=None)]})
        good = json.dumps({"records": [record()]})
        fake = FakeExtractor([bad, good])
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
        out = validate_with_retry(fake, "p1", messages, self.S, PAPER, max_retries=1,
                                  grounding_threshold=90, retry_temperature=0.4)
        self.assertEqual(out.attempts, 2)
        retry = fake.calls[1]
        self.assertEqual(retry["temperature"], 0.4)
        roles = [m["role"] for m in retry["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "user"])
        self.assertEqual(retry["messages"][2]["content"], bad)            # the whole faulty answer
        feedback = retry["messages"][3]["content"]
        self.assertIn("record 1:", feedback)
        self.assertIn("population_context is null", feedback)
        self.assertNotIn("record 0:", feedback)                           # valid records not listed
        self.assertEqual(len(out.accepted), 1)

    def test_no_retry_when_valid(self):
        fake = FakeExtractor([json.dumps({"records": [record()]})])
        out = validate_with_retry(fake, "p1", [{"role": "user", "content": "t"}], self.S, PAPER)
        self.assertEqual((out.attempts, len(out.accepted)), (1, 1))

    def test_still_invalid_after_retry(self):
        bad = json.dumps({"records": [record(setting_context=None)]})
        fake = FakeExtractor([bad, bad])
        out = validate_with_retry(fake, "p1", [{"role": "user", "content": "t"}], self.S, PAPER)
        self.assertEqual(out.attempts, 2)
        self.assertEqual(out.rejected[0]["reason"], "schema_invalid")
        self.assertEqual(out.rejected[0]["attempt"], 2)


class FieldCountTests(unittest.TestCase):
    def test_counts(self):
        import tempfile
        from kgextract.stats import field_counts
        S = load_schema(str(SCHEMA_FILE))
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "records").mkdir()
            (run / "rejected").mkdir()
            two_stats = record()["statistic"] * 2
            (run / "records" / "p1.json").write_text(json.dumps(
                [record(statistic=two_stats), record(setting=None, setting_context=None, statistic=None)]))
            (run / "records" / "p2.json").write_text("[]")
            (run / "rejected" / "p1.json").write_text(json.dumps([
                {"reason": "value_removed_context_not_found",
                 "detail": [{"field": "population", "path": "population_context"}]},
                {"reason": "context_not_found", "detail": [{"field": "construct"}], "record": {}}]))
            out = field_counts(run, S)
        f = out["fields"]
        self.assertEqual((out["records_total"], out["papers_with_records"]), (2, 1))
        self.assertEqual(f["construct"], {"filled": 2, "percent": 100.0, "papers": 1})
        self.assertEqual(f["setting"]["filled"], 1)
        self.assertEqual((f["statistic"]["filled"], f["statistic"]["items"]), (1, 2))
        self.assertEqual(f["reliability"]["items"], 2)
        self.assertEqual(f["experimental_task"]["filled"], 0)
        self.assertEqual(f["population"]["values_removed"], 1)
        self.assertNotIn("items", f["construct"])
        self.assertNotIn("normalized_construct", f)

    def test_build_summary(self):
        import tempfile
        from kgextract.stats import build_summary
        S = load_schema(str(SCHEMA_FILE))
        manifest = [
            {"paper_id": "p1", "status": "error", "error": "APIConnectionError: x"},
            {"paper_id": "p1", "status": "ok", "accepted": 2, "rejected": 1,
             "finished_at": "2026-01-01T00:00:00"},
            {"paper_id": "p2", "status": "ok", "accepted": 1, "rejected": 0,
             "finished_at": "2026-01-02T00:00:00"},
            {"paper_id": "p3", "status": "error", "error": "InternalServerError: y"},
        ]
        config = {"llm": {"provider": "kisski", "model": "m", "api_key_env": "SECRET_ENV"},
                  "domain": {"record_schema": "s.json"}, "validation": {"grounding_threshold": 90},
                  "retrieval": {"enabled": False, "queries": ["q"]}}
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for sub in ("records", "rejected"):
                (run / sub).mkdir()
            (run / "manifest.jsonl").write_text("\n".join(json.dumps(e) for e in manifest))
            (run / "config.yaml").write_text(json.dumps(config))   # JSON is valid YAML
            (run / "records" / "p1.json").write_text(json.dumps([record(), record()]))
            (run / "records" / "p2.json").write_text(json.dumps([record()]))
            out = build_summary(run, S)
        self.assertEqual(list(out), ["run", "config", "papers", "field_counts"])
        self.assertEqual(out["run"]["finished_at"], "2026-01-02T00:00:00")
        self.assertEqual(out["config"]["llm"]["model"], "m")
        self.assertNotIn("api_key_env", out["config"]["llm"])
        self.assertEqual(out["config"]["retrieval"], {"enabled": False})
        p = out["papers"]
        self.assertEqual(p["total"], 3)                      # latest manifest entry per paper
        self.assertEqual(p["by_status"], {"ok": 2, "error": 1})
        self.assertEqual(p["with_records"]["multiple_accepted_some_rejected"], 1)
        self.assertEqual(p["with_records"]["one_accepted_none_rejected"], 1)
        self.assertEqual(out["field_counts"]["records_total"], 3)


class PromptTests(unittest.TestCase):
    def test_prompt_builds_from_config(self):
        cfg = load_config(ROOT / "configs" / "psychkg.yaml")
        S = load_schema(cfg.domain.record_schema, cfg.project_root)
        builder = PromptBuilder(cfg, S)
        paper = {"paper_id": "x", "metadata": {"title": "T"}, "abstract": "A.",
                 "sections": [{"heading": "Method", "part": "body", "text": PAPER}], "figures": []}
        user = builder.build(paper).messages[1]["content"]
        self.assertIn("unique combination of a psychological construct", user)   # $record_description
        self.assertIn("- construct_context:", user)
        self.assertIn("- statistic:", user)
        self.assertNotIn("normalized_construct", user)
        self.assertNotIn("$", user.replace("$$", ""))                      # all placeholders filled
        example = json.loads(user.split("exactly this format:\n", 1)[1].split("\n</Response-Format>")[0])
        rec = example["records"][0]
        self.assertEqual(set(rec), set(S.llm_field_names()))
        self.assertEqual(rec["statistic"][0]["value"], "r = 0.52")
        self.assertIsNotNone(rec["population_context"])
        self.assertIsNone(rec["experimental_task_context"])


if __name__ == "__main__":
    unittest.main()
