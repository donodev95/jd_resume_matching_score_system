import json
from pathlib import Path
from pprint import pprint
from typing import Any
from app.ai.state import AgentState
from app.utils.docling_doc_to_block import convert_raw_pdf_to_blocks


def _extract_keywords_from_blocks(blocks: dict[str, Any]):
    keywords_set = set()
    for block in blocks["blocks"]:
        keywords_set.update(block["semantic_metadata"]["keywords"])
    return keywords_set


def parse_input_node(state: AgentState):
    # resume_blocks = convert_raw_pdf_to_blocks(
    #     doc_name=state["resume"]["file_name"],
    #     doc_bytes=state["resume"]["file_bytes"],
    #     is_jd=False,
    # )
    # jd_blocks = convert_raw_pdf_to_blocks(
    #     doc_name=state["jd"]["file_name"],
    #     doc_bytes=state["jd"]["file_bytes"],
    #     is_jd=True,
    # )

    # Import preprocessed blocks for Testing and Debugging:
    with open(
        f"{Path.cwd()}/data/jds/processed/full-stack-developer_processed.json", "r"
    ) as f:
        jd_blocks = json.load(f)
    jd_keywords = _extract_keywords_from_blocks(jd_blocks)
    print("=========== JD Keywords ===========")
    print(jd_keywords)

    with open(f"{Path.cwd()}/data/resumes/processed/grad_processed.json", "r") as f:
        resume_blocks = json.load(f)
    resume_keywords = _extract_keywords_from_blocks(resume_blocks)
    print("=========== Resume Keywords ===========")
    print(resume_keywords)
