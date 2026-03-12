from pprint import pprint
from typing import List, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field


# 1) Define the structured output schema
class SummaryResponse(BaseModel):
    summary: str = Field(
        ..., description="Concise summary of the paragraph's purpose and content."
    )
    keywords: List[str] = Field(
        ..., description="Important keywords extracted from the paragraph."
    )


# 2) Create ONE LLM instance (reuse it)
llm = ChatOllama(
    model="llama3.2:latest",
    temperature=0,
)

# 3) Build a prompt template (best practice for injecting variables)
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a senior Tech Recruiter with many years of experience evaluating resumes.

            Task:
            - Provide a clear summary of the paragraph’s purpose and content.
            - Extract important keywords.

            Rules:
            - Only use information present in the input.
            - Be concise and specific.
            - Return output in the required structured format.
            """.strip(),
        ),
        (
            "human",
            """
            Current section header (may be empty):
            {current_section_header}

            Paragraph:
            {data}
            """.strip(),
        ),
    ]
)

# 4) Wrap the model so it MUST return SummaryResponse
#    This is the cleanest way to get structured output (no json.loads / regex).
structured_llm = llm.with_structured_output(SummaryResponse)


def get_paragraph_summary(
    logger: any, data: str, current_section_header: str = ""
) -> Optional[SummaryResponse]:
    """
    Use LLM to generate a concise summary + keywords from text data.

    Returns:
        SummaryResponse (Pydantic) or None if it fails.
    """
    if not data or not data.strip():
        return None

    try:
        messages = prompt.format_messages(
            data=data.strip(),
            current_section_header=(current_section_header or "").strip(),
        )

        result = structured_llm.invoke(messages)
        return result

    except Exception:
        logger.exception("Failed to summarise paragraph")
        return None


if __name__ == "__main__":
    test_paragraph = """
    We're looking for r a Full-Stack Engineer r to j join our r Helpline Solutions squad 
    — someone excited by the chance to rethink not j just what we build, but how we build it. 
    You'll build and evolve the back-end infrastructure and products that help people in crisis 
    find the right support across our r web app, embeddable widget, API, and Find A Helpline products. 
    You'll also work on the tooling that powers this ecosystem — the systems that keep our r helpline 
    directory accurate across 170+ countries, the recommender r systems that match people to the right service, 
    and the experiences that make it easy for helplines to keep their r information current. 
    Part builder , part problem-solver , part systems thinker , you thrive when the problem is the 
    stakes are and the \"obvious\" solution feels insufficient."""

    get_paragraph_summary("TEST", test_paragraph)
