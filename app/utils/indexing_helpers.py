import base64
import json
from typing import Any, Dict, List, Optional, Tuple

from jinja2 import Template
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage

from app.utils.llm import get_llm
from app.utils.logger import create_logger
from langchain_core.language_models.chat_models import BaseChatModel
from typing import Type, TypeVar
from langchain_ollama import ChatOllama

# Maximum number of table rows to include in summary prompts
MAX_TABLE_ROWS_FOR_SUMMARY = 20
MAX_REFLECTION_RETRIES_DEFAULT = 2
SchemaT = TypeVar("SchemaT", bound=BaseModel)

logger = create_logger("streaming")


def cleanup_content(response_text: str) -> str:
    response_text = response_text.strip()
    if "</think>" in response_text:
        response_text = response_text.split("</think>")[-1]
    if response_text.startswith("```json"):
        response_text = response_text.replace("```json", "", 1)
    if response_text.endswith("```"):
        response_text = response_text.rsplit("```", 1)[0]
    response_text = response_text.strip()
    return response_text


def _apply_structured_output(llm: BaseChatModel, schema) -> BaseChatModel:
    if isinstance(llm, (ChatOllama)):

        additional_kwargs = {}

        if not isinstance(llm, ChatOllama):
            additional_kwargs["method"] = "json_schema"

        try:
            model_with_structure = llm.with_structured_output(
                schema, **additional_kwargs
            )
            logger.info("Using structured output")
            return model_with_structure
        except Exception as e:
            logger.warning(
                "Failed to apply structured output, falling back to default. Error: %s",
                str(e),
            )
            logger.info("Using non-structured LLM")

    logger.info("Using non-structured LLM")
    return llm


async def invoke_with_structured_output_and_reflection(
    llm: BaseChatModel,
    messages: List,
    schema: Type[SchemaT],
    max_retries: int = MAX_REFLECTION_RETRIES_DEFAULT,
) -> Optional[SchemaT]:
    """
    Invoke LLM with structured output and automatic reflection on parse failure.

    Args:
        llm: The LangChain chat model to use
        messages: List of messages to send to the LLM
        schema: Pydantic model class to validate the response against
        max_retries: Maximum number of reflection retries on parse failure

    Returns:
        Validated Pydantic model instance, or None if parsing fails after all retries
    """

    llm_with_structured_output = _apply_structured_output(llm, schema=schema)

    try:
        response = await llm_with_structured_output.ainvoke(messages)
    except Exception as e:
        logger.error(f"LLM invocation failed: {e}")
        return None

    # Try to parse the response
    parsed_response = None
    try:

        if isinstance(response, dict):
            if "content" in response:
                # Response is a dict with 'content' key (e.g., Bedrock non-structured response)
                logger.debug(
                    "Response is a dict with 'content' key, extracting content for parsing"
                )
                response_content = response["content"]
                response_text = cleanup_content(response_content)
                logger.debug(
                    f"Cleaned response content length: {len(response_text)} chars"
                )
                parsed_response = schema.model_validate_json(response_text)
                logger.debug("Dict with content response validated successfully")
            else:
                logger.debug("Response is a dict, validating directly")
                response_content = json.dumps(response)
                parsed_response = schema.model_validate(response)
                logger.debug("Dict response validated successfully")
        else:
            if hasattr(response, "content"):
                # Response is an AIMessage or string
                logger.debug("Response is AIMessage, extracting content for parsing")
                response_content = response.content
                response_text = cleanup_content(response_content)
                logger.debug(
                    f"Cleaned response content length: {len(response_text)} chars"
                )
                parsed_response = schema.model_validate_json(response_text)
                logger.debug("AIMessage/string response validated successfully")
            else:
                # Response is already a Pydantic model
                logger.debug("Response is a Pydantic model, extracting and validating")
                response_content = response.model_dump_json()
                parsed_response = schema.model_validate(response.model_dump())
                logger.debug("Pydantic model response validated successfully")

        return parsed_response

    except Exception as parse_error:
        # Attempt reflection: ask LLM to correct its response
        logger.warning(f"Initial parse failed: {parse_error}. Attempting reflection...")

        reflection_messages = list(messages)  # Copy the original messages

        # Add the failed response to context
        reflection_messages.append(AIMessage(content=response_content))

        reflection_prompt = f"""Your previous response could not be parsed correctly.
Error: {str(parse_error)}

Please correct your response to match the expected JSON schema. Ensure all fields are properly formatted and all required fields are present.
Respond only with valid JSON that matches the schema."""

        reflection_messages.append(HumanMessage(content=reflection_prompt))

        for attempt in range(max_retries):
            try:
                reflection_response = await llm_with_structured_output.ainvoke(
                    reflection_messages
                )
                if isinstance(reflection_response, dict):
                    if "content" in reflection_response:
                        # Response is a dict with 'content' key (e.g., Bedrock non-structured response)
                        logger.debug(
                            "Reflection response is a dict with 'content' key, extracting content for parsing"
                        )
                        reflection_content = reflection_response["content"]
                        reflection_text = cleanup_content(reflection_content)
                        logger.debug(
                            f"Cleaned reflection content length: {len(reflection_text)} chars"
                        )
                        parsed_response = schema.model_validate_json(reflection_text)
                    else:
                        logger.debug(
                            "Reflection response is a dict, validating directly"
                        )
                        reflection_content = json.dumps(reflection_response)
                        parsed_response = schema.model_validate(reflection_response)
                else:
                    if hasattr(reflection_response, "content"):
                        logger.debug(
                            "Reflection response is AIMessage, extracting content"
                        )
                        reflection_content = reflection_response.content
                        reflection_text = cleanup_content(reflection_content)
                        logger.debug(
                            f"Cleaned reflection content length: {len(reflection_text)} chars"
                        )
                        parsed_response = schema.model_validate_json(reflection_text)
                    else:
                        logger.debug(
                            "Reflection response is a Pydantic model, extracting and validating"
                        )
                        reflection_content = reflection_response.model_dump_json()
                        parsed_response = schema.model_validate(
                            reflection_response.model_dump()
                        )

                logger.info(f"Reflection successful on attempt {attempt + 1}")
                return parsed_response

            except Exception as reflection_error:
                logger.warning(
                    f"Reflection attempt {attempt + 1} failed: {reflection_error}"
                )
                if attempt < max_retries - 1:
                    # Update messages for next retry
                    reflection_messages.append(AIMessage(content=reflection_content))
                    reflection_messages.append(
                        HumanMessage(
                            content=f"Still incorrect. Error: {str(reflection_error)}. Please try again."
                        )
                    )

        logger.error("All reflection attempts failed")
        return None


class TableSummary(BaseModel):
    summary: str = Field(description="Summary of the table")
    headers: list[str] = Field(description="Column headers of the table")


table_summary_prompt_template = """
# Task:
Provide a clear summary of this table's purpose and content. Also provide the column headers of the table.

# Table Data:
{{table_data}}

# Output Format:
You must return a single valid JSON object with the following structure:
{
    "summary": "Summary of the table",
    "headers": ["Column headers of the table. If no headers are found, return an empty array."]
}

Return the JSON object only, no additional text or explanation.
"""


async def get_table_summary_n_headers(config, table_data) -> Optional[TableSummary]:
    """
    Use LLM to generate a concise summary from table data (grid or structured data).

    Args:
        config: Configuration service
        table_data: Can be:
            - list[list[str]]: Grid representation of table (list of rows, each row is list of cell values)
            - list[dict]: List of dictionaries with column headers as keys (CSV/Excel format)

    Returns:
        TableSummary Pydantic model with summary and headers, or None if parsing fails.
    """
    try:
        # Get LLM
        llm = await get_llm(config)

        # Convert table data to text representation
        if isinstance(table_data, list):
            if len(table_data) > 0:
                if isinstance(table_data[0], list):
                    # Grid format: list of lists
                    # Format as simple text table
                    table_text_lines = []
                    for row in table_data[:MAX_TABLE_ROWS_FOR_SUMMARY]:
                        row_text = " | ".join(str(cell) if cell else "" for cell in row)
                        table_text_lines.append(row_text)
                    table_data_str = "\n".join(table_text_lines)
                    if len(table_data) > MAX_TABLE_ROWS_FOR_SUMMARY:
                        table_data_str += f"\n... ({len(table_data) - MAX_TABLE_ROWS_FOR_SUMMARY} more rows)"
                elif isinstance(table_data[0], dict):
                    # Structured format: list of dicts
                    # Format as column: value pairs
                    headers = list(table_data[0].keys())
                    table_data_str = f"Headers: {', '.join(headers)}\n\n"
                    for i, row in enumerate(table_data[:MAX_TABLE_ROWS_FOR_SUMMARY]):
                        row_str = ", ".join(f"{k}: {v}" for k, v in row.items())
                        table_data_str += f"Row {i+1}: {row_str}\n"
                    if len(table_data) > MAX_TABLE_ROWS_FOR_SUMMARY:
                        table_data_str += f"\n... ({len(table_data) - MAX_TABLE_ROWS_FOR_SUMMARY} more rows)"
                else:
                    table_data_str = str(table_data)
            else:
                table_data_str = "Empty table"
        else:
            table_data_str = str(table_data)

        # Prepare prompt
        template = Template(table_summary_prompt_template)
        rendered_form = template.render(table_data=table_data_str)
        messages = [
            {
                "role": "system",
                "content": "You are a data analysis expert.",
            },
            {"role": "user", "content": rendered_form},
        ]

        # Use centralized utility with reflection
        parsed_response = await invoke_with_structured_output_and_reflection(
            llm, messages, TableSummary
        )

        if parsed_response is not None:
            return parsed_response
        else:
            # Return a default TableSummary if parsing fails
            return TableSummary(summary="", headers=[])
    except Exception as e:
        raise e


def generate_simple_row_text(row_data: Dict[str, Any]) -> str:
    """
    Generate simple row text in "column: value" format without using LLM.
    Args:
        row_data: Dictionary with column names as keys and cell values as values
    Returns:
        String in format "Column1: value1, Column2: value2, ..."
    """
    parts = []
    for key, value in row_data.items():
        # Convert value to string, handle None values
        value_str = str(value) if value is not None else "null"
        parts.append(f"{key}: {value_str}")
    return ", ".join(parts)


def _normalize_bbox(
    bbox: Tuple[float, float, float, float],
    page_width: float,
    page_height: float,
) -> List[Dict[str, float]]:
    """Normalize bounding box coordinates to 0-1 range"""
    x0, y0, x1, y1 = bbox
    return [
        {"x": x0 / page_width, "y": y0 / page_height},
        {"x": x1 / page_width, "y": y0 / page_height},
        {"x": x1 / page_width, "y": y1 / page_height},
        {"x": x0 / page_width, "y": y1 / page_height},
    ]


def image_bytes_to_base64(image_bytes, extention) -> str:
    mime_type = f"image/{extention}"
    base64_encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{base64_encoded}"


def format_rows_with_index(rows: list[dict]) -> str:
    """Format rows with explicit numbering for clarity."""
    numbered_rows = []
    for i, row in enumerate(rows, 1):
        numbered_rows.append(f"Row {i}: {json.dumps(row, indent=2)}")
    return "\n".join(numbered_rows)
