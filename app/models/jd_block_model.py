from pydantic import BaseModel, Field
from typing import Literal

JOB_LEVEL = Literal[
    "graduate",
    "junior",
    "mid",
    "senior",
    "lead",
    "principal",
    "not_mentioned",
]


class JobDescriptionDetails(BaseModel):
    candidate_traits: list[str] = Field(default_factory=list)
    experience_levels: list[str] = Field(default_factory=list)
    industries: list[str] = Field(default_factory=list)
    job_titles: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    role_keywords: list[str] = Field(default_factory=list)
    role_responsibilities: list[str] = Field(default_factory=list)
    role_summaries: list[str] = Field(default_factory=list)
    specializations: list[str] = Field(default_factory=list)
    tech_stack: list[str] = Field(default_factory=list)


class JobDescriptionBlockDetails(BaseModel):
    job_title: str = Field(description="Title of the job role")
    specialization: str = Field(
        "",
        description="Specialisation of the role",
    )
    experience_level: JOB_LEVEL = Field(
        "not_mentioned",
        description="Required experience level for the role",
    )
    industry: str = Field(
        "",
        description="The industry in which the company operates",
    )
    role_summary: str = Field(
        "",
        description="Short description explaining the purpose of the role",
    )
    role_keywords: list[str] = Field(
        default_factory=list,
        description="Keywords related to the role",
    )
    role_responsibilities: list[str] = Field(
        default_factory=list,
        description="Key responsibilities or tasks expected in the role",
    )
    education: list[str] = Field(
        default_factory=list,
        description="Educational or professional education required",
    )
    tech_stack: list[str] = Field(
        default_factory=list,
        description="Programming languages, frameworks, tools or technologies required",
    )
    candidate_traits: list[str] = Field(
        default_factory=list,
        description="Soft skills, behavioural traits or personal qualities expected from candidates",
    )


class BlockDetailItem(BaseModel):
    keyword: list[str] = Field(
        default_factory=list, description="extracted keywords from text"
    )
    origin: str = Field(
        default_factory="", description="text where contains the keywords"
    )


class JdBlockDetail(BaseModel):
    job_title: list[str] = Field(
        default_factory=list, description="Title of the job role"
    )
    specialization: list[str] = Field(
        default_factory=list,
        description="Specialisation of the role",
    )
    experience_level: list[str] = Field(
        default_factory=list,
        description="Required experience level for the role",
    )
    role_responsibilities: list[str] = Field(
        default_factory=list,
        description="Key responsibilities or tasks expected in the role",
    )
    education: list[str] = Field(
        default_factory=list,
        description="Educational or professional diploma, certification, qualification required",
    )
    tech_stack: list[str] = Field(
        default_factory=list,
        description="Programming languages, frameworks, tools or technologies required",
    )
    candidate_traits: list[str] = Field(
        default_factory=list,
        description="Soft skills, behavioural traits or personal qualities expected from candidates",
    )
    skills: list[str] = Field(
        default_factory=list,
        description="technical skills required to perform the job",
    )
