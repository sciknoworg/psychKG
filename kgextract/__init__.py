"""kgextract: a config-driven pipeline that extracts knowledge-graph records
from scholarly papers (TEI XML) with an LLM.

The pipeline is domain-agnostic. A domain (e.g. psychology / PsychKG) is
defined entirely by a config file, a record schema and a prompt template.

Steps:
    ingestion       TEI XML  -> paper.json
    prompt_builder  paper.json + template + config -> chat messages
    extraction      messages -> LLM -> raw answer saved in a dated run folder
    validation      raw answer -> schema check (+1 retry) -> grounding check
"""

__version__ = "0.2.0"
