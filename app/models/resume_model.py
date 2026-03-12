from pydantic import BaseModel, Field
from typing import Literal
from app.models.jd_block_model import JOB_LEVEL

SPECIALIZATION = Literal[
    "frontend",
    "backend",
    "fullstack",
    "mobile",
    "devops",
    "cloud",
    "data",
    "machine_learning",
    "ai",
    "qa",
    "security",
    "not_mentioned",
]





from pydantic import BaseModel, Field
from typing import Literal


JOB_LEVEL = Literal[
    "graduate",
    "junior",
    "mid",
    "senior",
    "lead",
    "principal",
    "",
]


class SummaryBlockDetails(BaseModel):
    specialization: SPECIALIZATION = Field(
        default="",
        description="Primary specialization if clearly stated or strongly implied",
    )
    tech_stack: list[str] = Field(default_factory=list)
    candidate_traits: list[str] = Field(default_factory=list)
    job_title: str = Field(
        default="", description="Overall role title if clearly stated"
    )
    job_level: JOB_LEVEL = Field(default="")  # type: ignore


class WorkExperienceBlockDetails(BaseModel):
    specialization: SPECIALIZATION = Field(default="")
    tech_stack: list[str] = Field(default_factory=list)
    candidate_traits: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)


class ProjectsBlockDetails(BaseModel):
    specialization: SPECIALIZATION = Field(default="")
    tech_stack: list[str] = Field(default_factory=list)
    candidate_traits: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)


class EducationBlockDetails(BaseModel):
    education: list[str] = Field(default_factory=list)
    candidate_traits: list[str] = Field(default_factory=list)
    specialization: SPECIALIZATION = Field(default="")


class CertificationsBlockDetails(BaseModel):
    certifications: list[str] = Field(default_factory=list)
    tech_stack: list[str] = Field(default_factory=list)


class SkillsBlockDetails(BaseModel):
    tech_stack: list[str] = Field(default_factory=list)
    specialization: SPECIALIZATION = Field(default="")
    candidate_traits: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)


class RecognitionBlockDetails(BaseModel):
    education: list[str] = Field(default_factory=list)
    candidate_traits: list[str] = Field(default_factory=list)


class LeadershipBlockDetails(BaseModel):
    candidate_traits: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    job_title: str = Field(default="")


class ActivitiesBlockDetails(BaseModel):
    candidate_traits: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)


class OtherBlockDetails(BaseModel):
    specialization: SPECIALIZATION = Field(default="")
    tech_stack: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    candidate_traits: list[str] = Field(default_factory=list)
    job_level: JOB_LEVEL = Field(default="")  # type: ignore
    skills: list[str] = Field(default_factory=list)
    job_title: str = Field(default="")


class CandidateTraitsBlockDetails(BaseModel):
    candidate_traits: list[str] = Field(default_factory=list)
    specialization: SPECIALIZATION = Field(default="")
    skills: list[str] = Field(default_factory=list)


RESUME_SECTION_SCHEMA_MAP = {
    "summary": SummaryBlockDetails,
    "work_experience": WorkExperienceBlockDetails,
    "projects": ProjectsBlockDetails,
    "education": EducationBlockDetails,
    "certifications": CertificationsBlockDetails,
    "skills": SkillsBlockDetails,
    "recognition": RecognitionBlockDetails,
    "leadership": LeadershipBlockDetails,
    "activities": ActivitiesBlockDetails,
    "candidate_traits": CandidateTraitsBlockDetails,
    "other": OtherBlockDetails,
}

class ResumeBlockDetails(BaseModel):
    specialization: SPECIALIZATION = Field(
        "",
        description="Primary specialization such as frontend, backend, fullstack, etc",
    )
    tech_stack: list[str] = Field(
        default_factory=list,
        description="Programming languages, frameworks, tools, and platforms mentioned in this block",
    )
    work_experience: list[WorkExperienceBlockDetails] = Field(
        default_factory=list,
        description="Work experience information found in this block",
    )
    projects: list[ProjectsBlockDetails] = Field(
        default_factory=list,
        description="Project information found in this block",
    )
    education: list[str] = Field(
        default_factory=list,
        description="Education details mentioned in this block",
    )
    certifications: list[str] = Field(
        default_factory=list,
        description="Certification details mentioned in this block",
    )
    candidate_traits: list[str] = Field(
        default_factory=list,
        description="Soft skills, behavioural traits, or personal qualities mentioned in this block",
    )
    job_level: JOB_LEVEL = Field(
        default="graduated", description="candidate's experience level"
    )