import asyncio
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, Field, HttpUrl, field_validator

SUCCESS_STATUS = "success"
DOCLING_TEXT_BLOCK_TYPE = "texts"
DOCLING_GROUP_BLOCK_TYPE = "groups"
DOCLING_REF_NODE = "$ref"


class GroupType(str, Enum):
    TEXT_SECTION = "text_section"
    LIST = "list"
    TABLE = "table"
    SHEET = "sheet"
    FORM_AREA = "form_area"
    INLINE = "inline"
    KEY_VALUE_AREA = "key_value_area"
    ORDERED_LIST = "ordered_list"
    COLUMN = "column"
    COLUMN_LIST = "column_list"

    # Do not use these types as currently not supported
    CODE = "code"
    MEDIA = "media"


class GroupSubType(str, Enum):
    MILESTONE = "milestone"  # Milestone block group
    UPDATE = "update"  # Update block group
    CHILD_RECORD = "child_record"  # Child record reference block group
    CONTENT = "content"  # Content block group
    RECORD = "record"  # Record block group
    COMMENT_THREAD = (
        "comment_thread"  # Comment thread block group (used for comments in a thread)
    )
    COMMENT = "comment"  # Comment block group
    PROJECT_CONTENT = "project_content"
    ISSUE_CONTENT = "issue_content"
    TOGGLE = "toggle"
    CALLOUT = "callout"
    QUOTE = "quote"
    SYNCED_BLOCK = "synced_block"
    NESTED_BLOCK = "nested_block"  # Generic wrapper for blocks with children


class Point(BaseModel):
    x: float
    y: float


class IndexRange(BaseModel):
    """Represents a range of indices (inclusive)"""

    start: int = Field(description="Starting index (inclusive)")
    end: int = Field(description="Ending index (inclusive)")


class BlockType(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    TABLE_ROW = "table_row"


class BlockSubType(str, Enum):
    CHILD_RECORD = "child_record"
    COMMENT = "comment"
    PARAGRAPH = "paragraph"
    HEADING = "heading"
    QUOTE = "quote"
    LIST_ITEM = "list_item"
    CODE = "code"
    EQUATION = "equation"
    DIVIDER = "divider"
    LINK = "link"


class DataFormat(str, Enum):
    TXT = "txt"
    BIN = "bin"
    MARKDOWN = "markdown"
    HTML = "html"
    JSON = "json"
    XML = "xml"
    CSV = "csv"
    YAML = "yaml"
    BASE64 = "base64"
    UTF8 = "utf8"


class ChildType(str, Enum):
    """Type of child reference"""

    RECORD = "record"
    USER = "user"


class ChildRecord(BaseModel):
    """Metadata for child references (records, users, or other types)"""

    child_type: ChildType = Field(description="Type of child: 'record', 'user', etc.")
    child_id: str = Field(
        description="ID of the child (ArangoDB record ID, user ID, etc.)"
    )
    child_name: Optional[str] = Field(
        default=None, description="Name/title of the child"
    )


class ListMetadata(BaseModel):
    """Metadata specific to list blocks"""

    list_style: Optional[Literal["bullet", "numbered", "checkbox", "dash"]] = None
    indent_level: int = 0
    parent_list_id: Optional[str] = None
    item_count: Optional[int] = None


class FileMetadata(BaseModel):
    """Metadata specific to file blocks"""

    file_name: Optional[str] = None
    file_size_bytes: Optional[int] = None
    mime_type: Optional[str] = None
    file_extension: Optional[str] = None
    file_path: Optional[str] = None


class LinkMetadata(BaseModel):
    """Metadata specific to link blocks"""

    link_text: Optional[str] = None
    link_url: Optional[HttpUrl] = None
    link_type: Optional[Literal["internal", "external"]] = None
    link_target: Optional[str] = None


class CitationMetadata(BaseModel):
    """Citation-specific metadata for referencing source locations"""

    # All File formatsspecific
    section_title: Optional[str] = None

    # PDF specific
    page_number: Optional[int] = None
    has_more_pages: Optional[bool] = None
    more_page_numbers: Optional[List[int]] = None
    bounding_boxes: Optional[List[Point]] = None
    more_page_bounding_boxes: Optional[List[List[Point]]] = None

    # PDF/Word/Text specific
    line_number: Optional[int] = None
    paragraph_number: Optional[int] = None

    # Excel specific
    sheet_number: Optional[int] = None
    sheet_name: Optional[str] = None
    cell_reference: Optional[str] = None  # e.g., "A1", "B5"

    # Excel/CSV specific
    row_number: Optional[int] = None
    column_number: Optional[int] = None

    # Slide specific
    slide_number: Optional[int] = None

    # Video/Audio specific
    start_timestamp: Optional[str] = None  # For video/audio content
    end_timestamp: Optional[str] = None  # For video/audio content
    duration_ms: Optional[int] = None  # For video/audio

    @field_validator("bounding_boxes")
    @classmethod
    def validate_bounding_boxes(cls, v: List[Point]) -> List[Point]:
        """Validate that the bounding boxes contain exactly 4 points"""
        COORDINATE_COUNT = 4
        if len(v) != COORDINATE_COUNT:
            raise ValueError(
                f"bounding_boxes must contain exactly {COORDINATE_COUNT} points"
            )
        return v


class CommentAttachment(BaseModel):
    """Attachment model for comments"""

    name: str = Field(description="Name of the attachment")
    id: str = Field(description="ID of the attachment")


class Confidence(str, Enum):
    VERY_HIGH = "very_high"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SemanticMetadata(BaseModel):
    section_numbers: Optional[List[str]] = None
    departments: Optional[List[str]] = None
    languages: Optional[List[str]] = None
    topics: Optional[List[str]] = None
    record_id: Optional[str] = None
    categories: Optional[List[str]] = Field(default_factory=list)
    sub_category_level_1: Optional[str] = None
    sub_category_level_2: Optional[str] = None
    sub_category_level_3: Optional[str] = None
    confidence: Optional[Confidence] = None
    entities: Optional[List[Dict[str, Any]]] = None

    summary: str = Field("", description="Summary of the Chunk")
    keywords: List[str] = Field([])


class BlockGroupChildren(BaseModel):
    """Container for child block and block group references using ranges"""

    block_ranges: List[IndexRange] = Field(
        default_factory=list, description="Ranges of block indices"
    )
    block_group_ranges: List[IndexRange] = Field(
        default_factory=list, description="Ranges of block group indices"
    )

    def add_block_index(self, index: int) -> None:
        """Add a block index, merging into existing ranges if contiguous"""
        if not self.block_ranges:
            self.block_ranges.append(IndexRange(start=index, end=index))
            return

        # Try to merge with existing ranges
        for range_obj in self.block_ranges:
            if index == range_obj.end + 1:
                range_obj.end = index
                return
            elif index == range_obj.start - 1:
                range_obj.start = index
                return
            elif range_obj.start <= index <= range_obj.end:
                # Already in range
                return

        # Add new range and sort
        self.block_ranges.append(IndexRange(start=index, end=index))
        self.block_ranges.sort(key=lambda r: r.start)

    def add_block_group_index(self, index: int) -> None:
        """Add a block group index, merging into existing ranges if contiguous"""
        if not self.block_group_ranges:
            self.block_group_ranges.append(IndexRange(start=index, end=index))
            return

        # Try to merge with existing ranges
        for range_obj in self.block_group_ranges:
            if index == range_obj.end + 1:
                range_obj.end = index
                return
            elif index == range_obj.start - 1:
                range_obj.start = index
                return
            elif range_obj.start <= index <= range_obj.end:
                # Already in range
                return

        # Add new range and sort
        self.block_group_ranges.append(IndexRange(start=index, end=index))
        self.block_group_ranges.sort(key=lambda r: r.start)

    @staticmethod
    def from_indices(
        block_indices: Optional[List[int]] = None,
        block_group_indices: Optional[List[int]] = None,
    ) -> "BlockGroupChildren":
        """Create BlockGroupChildren from lists of indices by grouping into ranges"""

        def indices_to_ranges(indices: List[int]) -> List[IndexRange]:
            if not indices:
                return []

            # Sort and remove duplicates
            sorted_indices = sorted(set(indices))
            ranges = []
            start = sorted_indices[0]
            end = sorted_indices[0]

            for i in range(1, len(sorted_indices)):
                if sorted_indices[i] == end + 1:
                    # Contiguous, extend current range
                    end = sorted_indices[i]
                else:
                    # Gap found, save current range and start new one
                    ranges.append(IndexRange(start=start, end=end))
                    start = sorted_indices[i]
                    end = sorted_indices[i]

            # Add the last range
            ranges.append(IndexRange(start=start, end=end))
            return ranges

        block_ranges = indices_to_ranges(block_indices or [])
        block_group_ranges = indices_to_ranges(block_group_indices or [])

        return BlockGroupChildren(
            block_ranges=block_ranges, block_group_ranges=block_group_ranges
        )


class BlockGroup(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    index: int = None
    name: Optional[str] = Field(description="Name of the block group", default=None)
    type: GroupType = Field(description="Type of the block group")
    sub_type: Optional[GroupSubType] = Field(
        default=None,
        description="Subtype of the block group (e.g., milestone, update, project_content)",
    )
    parent_index: Optional[int] = Field(
        description="Index of the parent block group", default=None
    )
    description: Optional[str] = Field(
        description="Description of the block group", default=None
    )
    source_group_id: Optional[str] = Field(
        description="Source group identifier", default=None
    )
    requires_processing: bool = Field(
        default=False,
        description="Indicates if further processing is needed for this block group",
    )
    citation_metadata: Optional[CitationMetadata] = None
    list_metadata: Optional[ListMetadata] = None
    file_metadata: Optional[FileMetadata] = None
    link_metadata: Optional[LinkMetadata] = None
    semantic_metadata: Optional[SemanticMetadata] = None
    children_records: Optional[List[ChildRecord]] = Field(
        default=None,
        description="List of child records associated with this block group",
    )
    children: Optional[BlockGroupChildren] = None
    data: Optional[Any] = None

    @field_validator("children", mode="before")
    @classmethod
    def convert_children_format(
        cls, v: Optional[BlockGroupChildren | dict | list]
    ) -> Optional[BlockGroupChildren | dict | list]:
        """Convert old List[BlockContainerIndex] format to new BlockGroupChildren format"""
        if v is None:
            return None

        # If it's already a BlockGroupChildren instance or dict with the new format, return as-is
        if isinstance(v, BlockGroupChildren):
            return v
        if isinstance(v, dict) and ("block_ranges" in v or "block_group_ranges" in v):
            return v

        # If it's a list, it's the old format (List[BlockContainerIndex])
        if isinstance(v, list):
            block_indices = []
            block_group_indices = []

            for item in v:
                if isinstance(item, dict):
                    if item.get("block_index") is not None:
                        block_indices.append(item["block_index"])
                    if item.get("block_group_index") is not None:
                        block_group_indices.append(item["block_group_index"])
                elif hasattr(item, "block_index") or hasattr(item, "block_group_index"):
                    if hasattr(item, "block_index") and item.block_index is not None:
                        block_indices.append(item.block_index)
                    if (
                        hasattr(item, "block_group_index")
                        and item.block_group_index is not None
                    ):
                        block_group_indices.append(item.block_group_index)

            return BlockGroupChildren.from_indices(block_indices, block_group_indices)
        return v

    format: Optional[DataFormat] = None
    weburl: Optional[HttpUrl] = Field(
        default=None,
        description="Web URL for the original source context (e.g., Linear project page). This will be used as primary webUrl in citations for all generated blocks",
    )


class Block(BaseModel):
    # Core block properties
    id: str = Field(default_factory=lambda: str(uuid4()))
    index: int = None
    parent_index: Optional[int] = Field(
        default=None, description="Index of the parent block group"
    )
    section_header_content: str = ""
    type: BlockType
    sub_type: Optional[BlockSubType] = None
    name: Optional[str] = None
    format: DataFormat = None

    source_creation_date: Optional[datetime] = None
    source_update_date: Optional[datetime] = None
    source_id: Optional[str] = None
    source_name: Optional[str] = None
    source_type: Optional[str] = None
    # Content and links
    data: Optional[Any] = None
    links: Optional[List[str]] = None
    weburl: Optional[HttpUrl] = None
    public_data_link: Optional[HttpUrl] = None
    public_data_link_expiration_epoch_time_in_ms: Optional[int] = None
    citation_metadata: Optional[CitationMetadata] = None
    list_metadata: Optional[ListMetadata] = None
    file_metadata: Optional[FileMetadata] = None
    link_metadata: Optional[LinkMetadata] = None
    semantic_metadata: Optional[SemanticMetadata] = None
    children_records: Optional[List[ChildRecord]] = Field(
        default=None, description="List of child records associated with this block"
    )


class BlocksContainer(BaseModel):
    block_groups: List[BlockGroup] = Field(default_factory=list)
    section_headers: List[str]
    blocks: List[Block] = Field(default_factory=list)
