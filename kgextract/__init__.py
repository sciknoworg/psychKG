"""kgextract: a config-driven pipeline that extracts knowledge-graph records
from scholarly papers (TEI XML) with an LLM.

The pipeline is domain-agnostic. A domain (e.g. psychology / PsychKG) is
defined entirely by a config file, a JSON Schema of one record and a prompt
template.

Steps:
    ingestion       TEI XML  -> paper.json
    retrieval       (optional) paper.json -> chunks -> BM25 index -> top chunks
    prompt_builder  paper.json / chunks + template + schema -> chat messages
    extraction      messages -> LLM (one call per paper) -> raw answer saved in a run folder
    validation      raw answer -> schema check (+1 retry) -> grounding of every context quote
"""

__version__ = "0.4.0"
