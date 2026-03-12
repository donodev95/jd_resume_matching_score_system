from typing import Literal, Dict
from pydantic import BaseModel, Field

RESUME_CANONICAL_SECTION = Literal[
    "summary",
    "work_experience",
    "projects",
    "education",
    "certifications",
    "skills",
    "recognition",
    "other",
    "leadership",
    "candidate_traits",
]


class SectionHeaderMapping(BaseModel):
    section_header_map: Dict[str, RESUME_CANONICAL_SECTION] = Field(
        default_factory=dict,
        description="Mapping from ambiguous section header to canonical fixed section header",
    )


class SectionTitle(BaseModel):
    section_header_map: RESUME_CANONICAL_SECTION = Field(
        "other",
        description="Mapping section content to canonical fixed section header",
    )


class ResumeSectionClassification(BaseModel):
    section: RESUME_CANONICAL_SECTION = Field(
        description="Canonical resume section label"
    )
