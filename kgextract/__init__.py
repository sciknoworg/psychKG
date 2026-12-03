"""kgextract: a config-driven pipeline that extracts knowledge-graph records
from scholarly papers (TEI XML) with an LLM.

The pipeline is domain-agnostic. A domain (e.g. psychology / PsychKG) is
defined entirely by a config file, a record schema and a prompt template.

Steps:
    ingestion       TEI XML  -> paper.json
    retrieval       (optional) paper.json -> chunks -> BM25 index -> top chunks
    prompt_builder  paper.json / chunks + template + config -> chat messages
    extraction      messages -> LLM -> raw answer saved in a dated run folder
                    (single_pass: 1 call; multistage: entities, relations, evidence)
    validation      raw answer -> schema check (+1 retry) -> grounding check
"""

__version__ = "0.3.0"
