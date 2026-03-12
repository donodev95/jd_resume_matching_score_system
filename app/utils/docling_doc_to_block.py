import json
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.datamodel.base_models import DocumentStream, InputFormat
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import (
    DocumentConverter,
    MarkdownFormatOption,
    PdfFormatOption,
    WordFormatOption,
)
from docling_core.types.doc.document import DoclingDocument
from app.ai.state import AgentState
from app.models.block_model import (
    DOCLING_GROUP_BLOCK_TYPE,
    DOCLING_REF_NODE,
    DOCLING_TEXT_BLOCK_TYPE,
    Block,
    BlockGroup,
    BlockGroupChildren,
    BlocksContainer,
    BlockType,
    CitationMetadata,
    DataFormat,
    GroupType,
    Point,
    SemanticMetadata,
)
from app.utils.bbox import normalize_corner_coordinates, transform_bbox_to_corners
from app.utils.logger import create_logger
from app.utils.semantic_analyzing_helper import get_paragraph_summary
from langchain_ollama import ChatOllama
from app.utils.tools import remove_special_characters

import re


def clean_text(text: str) -> str:
    # remove isolated single characters like " r " or " f "
    text = re.sub(r"\b[a-zA-Z]\b", "", text)

    # normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


class DoclingDocToBlocksConverter:
    def __init__(self, logger) -> None:
        self.logger = logger

    def _process_content_in_order(
        self, doc: DoclingDocument, page_number: int = None
    ) -> BlocksContainer | bool:
        """
        Process document content in proper reading order by following references.

        Args:
            doc_dict (dict): The document dictionary from Docling

        Returns:
            list: Ordered list of text items with their context
        """
        block_groups = []
        blocks = []
        processed_refs = set()  # check by block_source_id
        curr_section_header_content = ""
        section_headers = set()

        def _enrich_metadata(
            block: Block | BlockGroup,
            item: dict,
            doc_dict: dict,
            default_page_number: int = None,
        ) -> None:
            nonlocal curr_section_header_content
            page_metadata = doc_dict.get("pages", {})
            if "prov" in item:
                prov = item["prov"]
                if isinstance(prov, list) and len(prov) > 0:
                    # Take the first page number from the prov list
                    page_no = prov[0].get("page_no")
                    if page_no:
                        block.citation_metadata = CitationMetadata(page_number=page_no)
                        page_size = page_metadata[str(page_no)].get("size", {})
                        page_width = page_size.get("width", 0)
                        page_height = page_size.get("height", 0)
                        page_bbox = prov[0].get("bbox", {})

                        if page_bbox and page_width > 0 and page_height > 0:
                            try:
                                page_corners = transform_bbox_to_corners(page_bbox)
                                normalized_corners = normalize_corner_coordinates(
                                    page_corners, page_width, page_height
                                )
                                # Convert normalized corners to Point objects
                                bounding_boxes = [
                                    Point(x=corner[0], y=corner[1])
                                    for corner in normalized_corners
                                ]
                                block.citation_metadata.bounding_boxes = bounding_boxes
                            except Exception as e:
                                self.logger.warning(
                                    f"Failed to process bounding boxes: {e}"
                                )
                                # Don't set bounding_boxes if processing fails
                elif isinstance(prov, dict) and DOCLING_REF_NODE in prov:
                    # Handle legacy reference format if needed
                    page_path = prov[DOCLING_REF_NODE]
                    page_index = int(page_path.split("/")[-1])
                    pages = doc_dict.get("pages", [])
                    if page_index < len(pages):
                        page_no = pages[page_index].get("page_no")
                        if page_no:
                            block.citation_metadata = CitationMetadata(
                                page_number=page_no
                            )

            # Fallback: use default_page_number if no citation_metadata was set from prov
            if default_page_number is not None:
                if block.citation_metadata is None:
                    block.citation_metadata = CitationMetadata(
                        page_number=default_page_number
                    )
                else:
                    block.citation_metadata.page_number = default_page_number

        def _handle_text_block(
            item: dict,
            doc_dict: dict,
            parent_index: int,
            ref_path: str,
            level: int,
            doc: DoclingDocument,
        ) -> Optional[Block]:
            nonlocal curr_section_header_content
            block = None
            data = item.get("text", "")
            cleaned_data = clean_text(data)
            if item.get("text") != "":
                block = Block(
                    id=str(uuid.uuid4()),
                    index=len(blocks),
                    type=BlockType.TEXT,
                    section_header_content=curr_section_header_content,
                    format=DataFormat.TXT,
                    data=cleaned_data,
                    comments=[],
                    source_creation_date=None,
                    source_update_date=None,
                    source_id=ref_path,
                    source_name=None,
                    source_type=None,
                    parent_index=parent_index,
                )
                _enrich_metadata(block, item, doc_dict, default_page_number=page_number)
                blocks.append(block)
            children = item.get("children", [])
            for child in children:
                _process_children(child, doc, level + 1)

            return block

        def _handle_group_block(
            item: dict,
            doc_dict: dict,
            parent_index: int,
            level: int,
            doc: DoclingDocument,
        ) -> BlockGroup:
            # For groups, process children and return their blocks
            label = item.get("label", "")
            block_group = None
            if label in [
                "form_area",
                "inline",
                "key_value_area",
                "list",
                "ordered_list",
            ]:
                block_group = BlockGroup(
                    index=len(block_groups),
                    type=GroupType(label),
                    parent_index=parent_index,
                )
                block_groups.append(block_group)

            children = item.get("children", [])
            child_block_indices = []
            child_block_group_indices = []

            for child in children:
                result = _process_children(
                    child, doc, level + 1, block_group.index if block_group else None
                )
                if result:
                    if isinstance(result, Block):
                        child_block_indices.append(result.index)
                    elif isinstance(result, BlockGroup):
                        child_block_group_indices.append(result.index)

            if block_group:
                block_group.children = BlockGroupChildren.from_indices(
                    block_indices=child_block_indices,
                    block_group_indices=child_block_group_indices,
                )

            return block_group

        def _process_children(
            ref, doc: DoclingDocument, level=0, parent_index=None
        ) -> None:
            """Recursively process items following references and return a BlockContainer"""
            # e.g. {"$ref": "#/texts/0"}
            nonlocal curr_section_header_content
            nonlocal section_headers
            if isinstance(ref, dict):
                ref_path = ref.get(DOCLING_REF_NODE, "")
            else:
                ref_path = ref

            if not ref_path or ref_path in processed_refs:
                return None

            processed_refs.add(ref_path)

            if not ref_path.startswith("#/"):
                return None

            path_parts = ref_path[2:].split("/")
            item_type = path_parts[0]  # 'texts', 'groups', etc.
            try:
                item_index = int(path_parts[1])
            except (IndexError, ValueError):
                return None

            # Get the list of items with extracted type (Eg: texts)
            items = doc_dict.get(item_type, [])
            if item_index >= len(items):
                return None

            # get specific item with provided index from ref in the item list
            item = items[item_index]
            if item["label"] == "section_header":
                curr_section_header_content = str(item["text"])
                section_headers.add(remove_special_characters(str(item["text"])))

            if (
                not item
                or not isinstance(item, dict)
                or item_type
                not in [
                    DOCLING_TEXT_BLOCK_TYPE,
                    DOCLING_GROUP_BLOCK_TYPE,
                ]
            ):
                self.logger.error(f"Invalid item type: {item_type} {item}")
                return None
            self.logger.debug(f"Processing item: {item_type} {ref_path}")

            # Create block
            result = None
            if item_type == DOCLING_TEXT_BLOCK_TYPE:
                result = _handle_text_block(
                    item, doc_dict, parent_index, ref_path, level, doc
                )

            elif item_type == DOCLING_GROUP_BLOCK_TYPE:
                result = _handle_group_block(item, doc_dict, parent_index, level, doc)

            else:
                self.logger.error(f"❌ Unknown item type: {item_type} {item}")
                return None

            return result

        # Start processing from body
        doc_dict = doc.export_to_dict()
        body = doc_dict.get("body", {})
        for child in body.get("children", []):
            _process_children(child, doc)

        self.logger.debug(f"Processed {len(blocks)} items in order")
        return BlocksContainer(
            blocks=blocks, section_headers=section_headers, block_groups=block_groups
        )

    def convert(
        self, doc: DoclingDocument, page_number: int = None
    ) -> BlocksContainer | bool:
        block_containers = self._process_content_in_order(doc, page_number=page_number)
        return block_containers


def convert_with_docling(
    converter: DocumentConverter, source: DocumentStream
) -> ConversionResult:
    return converter.convert(source)


def to_jsonable(obj):
    """Convert common model/container objects into JSON-serializable data."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")  # Pydantic v2
    if hasattr(obj, "dict"):
        return obj.dict()  # Pydantic v1
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _persist_blocks(doc_name: str, payload: dict[str, Any] | Any, is_jd: bool = True):
    root = Path.cwd()
    sub_dir = "jds" if is_jd else "resumes"
    # Save blocks
    doc_stem = Path(doc_name).stem
    out_doc = root / "data" / sub_dir / "processed" / f"{doc_stem}_processed.json"
    out_doc.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def convert_raw_pdf_to_blocks(doc_name: str, doc_bytes: bytes, is_jd: bool = True):
    source = DocumentStream(name=doc_name, stream=BytesIO(doc_bytes))

    pipeline_options = PdfPipelineOptions()
    pipeline_options.generate_picture_images = True
    pipeline_options.do_ocr = False

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pipeline_options,
                backend=PyPdfiumDocumentBackend,
            ),
            InputFormat.DOCX: WordFormatOption(),
            InputFormat.MD: MarkdownFormatOption(),
        }
    )

    docling_doc_raw = convert_with_docling(converter, source)
    docling_doc_dict = docling_doc_raw.document

    # Convert Docling document -> BlocksContainer
    logger = create_logger("TEST")
    doc_to_blocks_converter = DoclingDocToBlocksConverter(logger=logger)
    blocks_container = doc_to_blocks_converter.convert(doc=docling_doc_dict)

    # Create Blocks
    payload = to_jsonable(blocks_container)

    # Save Blocks
    _persist_blocks(doc_name, payload, is_jd)
    return payload
