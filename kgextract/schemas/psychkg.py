import json
import warnings
from typing import Annotated, ClassVar

from pydantic import ConfigDict, Field

from .base import BaseRecord, BaseResponse, EvidenceItem, NonEmptyStr


class StatisticItem(EvidenceItem):
    value: NonEmptyStr = Field(
        description="The reported statistical result, including its associated details.",
        examples=["r = 0.52"])
    context: NonEmptyStr = Field(
        description="The verbatim text from the paper supporting the corresponding statistical "
                    "result.")


class ReliabilityItem(EvidenceItem):
    value: NonEmptyStr = Field(
        description="The reported reliability estimate, including its associated details.",
        examples=["Cronbach's alpha = 0.88"])
    context: NonEmptyStr = Field(
        description="The verbatim text from the paper supporting the corresponding reliability "
                    "estimate.")


class ExperimentalTaskItem(EvidenceItem):
    value: NonEmptyStr = Field(
        description="The name of one experimental task, as reported by the authors.")
    context: NonEmptyStr = Field(
        description="The verbatim text from the paper from which the experimental task name was "
                    "extracted.")


class NonPsychologicalPredictorItem(EvidenceItem):
    value: NonEmptyStr = Field(
        description="The name of one non-psychological predictor, as reported by the authors.")
    context: NonEmptyStr = Field(
        description="The verbatim text from the paper from which the non-psychological predictor "
                    "name was extracted.")


class SettingItem(EvidenceItem):
    value: NonEmptyStr = Field(
        description="One aspect of the setting, e.g. the physical environment, the location or the"
                    " data collection method.",
        examples=["self-report survey"])
    context: NonEmptyStr = Field(
        description="The verbatim text from the paper from which the setting was extracted.")


with warnings.catch_warnings():
    # "construct" shadows pydantic's deprecated BaseModel.construct(), which is never used
    warnings.filterwarnings("ignore", message="Field name .* shadows an attribute",
                            category=UserWarning)

    class ExtractionRecord(BaseRecord):
        model_config = ConfigDict(json_schema_extra={
            "description": "A single extraction record represents a unique combination of a "
                           "psychological construct, measurement instrument, study, and "
                           "population, as explicitly reported in the paper. Generate a separate "
                           "record for each supported combination. All remaining properties must "
                           "correspond to that specific combination. If multiple relevant values "
                           "are reported for an additional property, capture them within the same "
                           "record. Do not generate unsupported combinations or duplicate records "
                           "based on repeated mentions of the same combination."})

        record_key: ClassVar[tuple[str, ...]] = ("construct", "measured_by", "study_id", "population")
        context_links: ClassVar[dict[str, str]] = {"study_id": "study_context"}
        # an ID assigned by the LLM has no passage to quote
        context_optional: ClassVar[frozenset[str]] = frozenset({"study_id"})

        study_id: NonEmptyStr = Field(
            title="Study ID",
            description="An identifier used to distinguish individual studies reported within the "
                        "same paper. Extract the study identifier as explicitly reported by the "
                        "authors, where available (e.g., Study 1, Study 2, Experiment 1). If no "
                        "explicit identifier is reported, assign a sequential identifier based on "
                        "the order of the studies in the paper. For papers reporting a single "
                        "study without an explicit identifier, use Study 1. Ensure that the same "
                        "identifier is used consistently across all extraction records belonging "
                        "to the same study.",
            examples=["Study 1", "Study 2", "Experiment 1"])
        study_context: NonEmptyStr | None = Field(
            title="Study Context",
            description="The verbatim text from the paper identifying or distinguishing the study "
                        "associated with the corresponding extraction record.")
        construct: NonEmptyStr = Field(
            title="Construct",
            description="The psychological concept, trait, state, cognitive process, or phenomenon"
                        " measured or investigated in the paper. Extract the construct label as "
                        "explicitly reported by the authors, preserving its original terminology "
                        "and conceptual specificity.",
            examples=["self-esteem"])
        construct_context: NonEmptyStr = Field(
            title="Construct Context",
            description="The verbatim text from the paper from which the construct label name was "
                        "extracted.")
        construct_description: NonEmptyStr | None = Field(
            title="Construct Description",
            description="The conceptual, theoretical, or operational definition of the "
                        "psychological construct, including its characteristics as described by "
                        "the authors. Capture its defining attributes, underlying theoretical "
                        "framework, dimensions, facets, and operationalisation, where explicitly "
                        "reported in the paper. Ensure that the description accurately reflects "
                        "the meaning and conceptual scope of the corresponding construct "
                        "identified in the paper. Include only information supported by the paper,"
                        " without introducing external definitions, interpretations, or "
                        "assumptions.")
        measured_by: NonEmptyStr = Field(
            title="Measured By",
            description="The measurement instrument, scale, questionnaire, assessment, task, or "
                        "procedure used to measure the psychological construct. Extract the name "
                        "or label as reported by the authors, including its version, adaptation, "
                        "or subscale, where applicable. Ensure that the measurement relationship "
                        "with the corresponding psychological construct is explicitly supported by"
                        " the paper.",
            examples=["Rosenberg Self-Esteem Scale"])
        measured_by_context: NonEmptyStr = Field(
            title="Measured By Context",
            description="The verbatim text from the paper from which the measurement instrument "
                        "name was extracted.")
        measured_by_description: NonEmptyStr | None = Field(
            title="Measured By Description",
            description="A description of the measurement instrument, including its purpose, "
                        "structure, number of items, subscales, response format, or scoring "
                        "procedure as described by the authors. Capture relevant methodological "
                        "characteristics, including the dimensions assessed, method of "
                        "administration, response scale, scoring criteria, and any modifications "
                        "or adaptations implemented in the study, where explicitly reported. "
                        "Ensure that the description corresponds to the specific measurement "
                        "instrument, version, or subscale identified in measured_by. Preserve the "
                        "methodological details and specifications reported by the authors without"
                        " introducing external information, assumptions, or unreported instrument "
                        "characteristics.")
        experimental_task: Annotated[list[ExperimentalTaskItem], Field(min_length=1)] | None = Field(
            title="Experimental Task",
            description="The experimental task, paradigm, or structured activity performed by "
                        "participants to investigate a psychological construct. Extract the task "
                        "name as reported by the authors, including its version or adaptation, "
                        "where applicable. An experimental task is an activity performed by "
                        "participants, whereas a measurement instrument is used to measure or "
                        "assess a construct. If a task serves both purposes, it may be included in"
                        " both properties. Do not include routine study procedures or general data"
                        " collection activities as experimental tasks. If several tasks are "
                        "reported for the same extraction record, represent each as a separate "
                        "object in the array, where each object contains a `value` field storing "
                        "the task name, and a `context` field storing the verbatim text from the "
                        "paper supporting that specific task. If no experimental task is reported,"
                        " return null.")
        non_psychological_predictor: Annotated[list[NonPsychologicalPredictorItem], Field(min_length=1)] | None = Field(
            title="Non Psychological Predictor",
            description="A non-psychological variable investigated as a predictor or explanatory "
                        "factor of a psychological construct or outcome (e.g., age, income, "
                        "cortisol levels, environmental conditions). Extract the variable as "
                        "reported by the authors. Include only variables whose relationship with "
                        "the psychological construct is explicitly investigated as a predictor or "
                        "explanatory factor. Exclude variables used solely to describe the "
                        "participants or control for other factors in the analysis. Do not assume "
                        "that a variable is a predictor simply because it is mentioned in the "
                        "paper. If several predictors are reported for the same extraction record,"
                        " represent each as a separate object in the array, where each object "
                        "contains a `value` field storing the predictor, and a `context` field "
                        "storing the verbatim text from the paper supporting that specific "
                        "predictor. If no non-psychological predictor is reported, return null.")
        population: NonEmptyStr | None = Field(
            title="Population",
            description="The participant group or sample in which the psychological construct was "
                        "investigated. Capture the population type, sample size, age range, "
                        "demographic characteristics, and participant inclusion or exclusion "
                        "criteria, where explicitly reported. If the paper investigates multiple "
                        "populations, extract only the information relevant to the population "
                        "associated with the corresponding construct and measurement instrument. "
                        "Do not combine information from different populations or infer unreported"
                        " characteristics.",
            examples=["undergraduate students"])
        population_context: NonEmptyStr | None = Field(
            title="Population Context",
            description="The verbatim text from the paper from which the information about the "
                        "population was extracted.")
        setting: Annotated[list[SettingItem], Field(min_length=1)] | None = Field(
            title="Setting",
            description="The environment in which data collection or experimentation was "
                        "conducted. Capture the physical environment, geographical location, "
                        "institutional setting, and data collection method, where explicitly "
                        "reported (e.g., laboratory, university, hospital, online survey). Ensure "
                        "that the extracted setting corresponds to the relevant study and "
                        "population. Do not infer the setting from information such as the "
                        "authors' institutional affiliations. Represent each distinct aspect of "
                        "the setting as a separate object in the array, where each object contains"
                        " a `value` field storing that aspect, and a `context` field storing the "
                        "verbatim text from the paper supporting that specific aspect. If no "
                        "setting is reported, return null.")
        statistic: Annotated[list[StatisticItem], Field(min_length=1)] | None = Field(
            title="Statistic",
            description="A collection of reported quantitative results associated with the "
                        "psychological construct, its measurement, or its relationship with other "
                        "variables (e.g., correlation, effect size, regression coefficient). "
                        "Extract the statistical measure, numerical value, associated variables, "
                        "comparison groups, confidence intervals, and significance values, where "
                        "explicitly reported. Represent the extracted results as an array of "
                        "objects, where each object contains a `value` field storing the "
                        "statistical result and its associated details, and a `context` field "
                        "storing the verbatim text from the paper supporting that specific result."
                        " Capture all relevant results associated with the corresponding "
                        "extraction record, including significant and non-significant findings. "
                        "Exclude unrelated statistics and do not calculate or infer unreported "
                        "values. If no relevant statistical result is reported, return null.")
        reliability: Annotated[list[ReliabilityItem], Field(min_length=1)] | None = Field(
            title="Reliability",
            description="A collection of reported indicators of the consistency or stability of "
                        "the measurement instrument (e.g., Cronbach's alpha, McDonald's omega, "
                        "test-retest reliability). Extract the reliability measure and its "
                        "numerical value, including the associated instrument, subscale, or "
                        "population, where explicitly reported. Represent the extracted estimates "
                        "as an array of objects, where each object contains a `value` field "
                        "storing the reliability estimate and its associated details, and a "
                        "`context` field storing the verbatim text from the paper supporting that "
                        "specific estimate. Include only reliability estimates calculated using "
                        "data from the current study, rather than estimates cited from previous "
                        "studies. Capture all relevant reliability estimates associated with the "
                        "corresponding extraction record. If no current-study reliability estimate"
                        " is reported, return null.")
        justification: NonEmptyStr = Field(
            title="Justification",
            description="A brief explanation in your own words of why the extracted values were "
                        "selected, identifying the specific parts of the paper that support the "
                        "extraction.")

    class NormalizedRecord(ExtractionRecord):
        """An accepted record after construct normalization, a separate
        downstream stage. Never shown to the LLM."""

        normalized_construct: NonEmptyStr | None = Field(
            default=None,
            title="Normalized Construct",
            description="A standardized representation of the psychological construct used to "
                        "align synonymous and semantically equivalent concepts across papers.")


class ExtractionResponse(BaseResponse):
    records: list[ExtractionRecord] = Field(
        description="All extraction records supported by the paper. Empty if the paper's own "
                    "studies measure no psychological construct.")


if __name__ == "__main__":
    print(json.dumps(ExtractionResponse.model_json_schema(), ensure_ascii=False, indent=2))

