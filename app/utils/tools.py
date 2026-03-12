from typing import Literal, Dict
from pydantic import BaseModel
from app.models.pdf_components_model import SectionHeaderMapping
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
import re


def normalize_text(value: str) -> str:
    return value.strip().lower()


def remove_special_characters(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return cleaned.lower()


def merge_blocks_by_section_header(blocks: list[dict]) -> list[dict]:
    if not blocks:
        return []

    merged_blocks = []
    current_header = blocks[0].get("section_header_content", "") or ""
    current_texts = [blocks[0].get("data", "")]

    for block in blocks[1:]:
        header = block.get("section_header_content", "") or ""
        text = block.get("data", "")

        if header == current_header:
            current_texts.append(text)
        else:
            merged_blocks.append(
                {
                    "section_header_content": current_header,
                    "data": "\n\n".join(t for t in current_texts if t.strip()),
                }
            )
            current_header = header
            current_texts = [text]

    merged_blocks.append(
        {
            "section_header_content": current_header,
            "data": "\n\n".join(t for t in current_texts if t.strip()),
        }
    )

    return merged_blocks
