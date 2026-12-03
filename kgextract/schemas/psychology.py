"""PsychKG record schema: one psychological construct measured by one instrument.

8 fields. ``normalized_construct`` is NOT extracted by the LLM; it is filled
later by embedding-based clustering of similar constructs.
"""

from __future__ import annotations

import warnings
from typing import Optional

from pydantic import Field

from .base import ExtractionRecord

# The field name "construct" shadows pydantic's deprecated BaseModel.construct()
# (replaced by model_construct()); it is never used, so the warning is silenced.
warnings.filterwarnings("ignore", message='Field name "construct"', category=UserWarning)


class PsychMeasurementRecord(ExtractionRecord):
    # Multi-stage extraction: stage 1 finds these entities, stage 2 links them
    # and fills population/setting/statistic/reliability, stage 3 quotes evidence.
    entity_fields = ("construct", "measured_by")

    construct: str = Field(
        description="The psychological construct, trait, state or topic that was measured, "
                    "as a short noun phrase.",
        examples=["self-esteem"],
    )
    normalized_construct: Optional[str] = Field(
        default=None,
        description="Canonical construct label assigned after extraction by embedding-based "
                    "clustering of similar constructs.",
        json_schema_extra={"llm": False},
    )
    measured_by: str = Field(
        description="The instrument, scale, questionnaire, task or procedure used to measure "
                    "the construct, using its name as written in the article.",
        examples=["Rosenberg Self-Esteem Scale"],
    )
    population: Optional[str] = Field(
        default=None,
        description="The sample in which the construct was measured, as a short phrase. "
                    "null if not reported.",
        examples=["undergraduate students"],
    )
    setting: Optional[str] = Field(
        default=None,
        description="How or where the measurement was administered (e.g. self-report survey, "
                    "online questionnaire, laboratory task, clinical interview). null if not reported.",
        examples=["self-report survey"],
    )
    statistic: Optional[str] = Field(
        default=None,
        description="The main quantitative result reported for this construct (e.g. a "
                    "correlation, effect size, mean and SD), copied as written. null if none.",
        examples=["r = 0.52"],
    )
    reliability: Optional[str] = Field(
        default=None,
        description="Reliability of the instrument in this sample (e.g. Cronbach's alpha, "
                    "omega, test-retest), copied as written. null if not reported.",
        examples=["Cronbach's alpha = 0.88"],
    )
    justification: str = Field(
        description="1-3 consecutive sentences copied verbatim from the article that show "
                    "the construct was measured with this instrument.",
        examples=["Self-esteem was assessed using the Rosenberg Self-Esteem Scale (α = .88)."],
    )
