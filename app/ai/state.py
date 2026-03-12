from logging import Logger
from typing import List, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from app.utils.vectorstore import FaissVectorStore


class PdfFile(TypedDict):
    file_bytes: bytes
    file_name: str


class AgentState(TypedDict):
    resume: PdfFile
    jd: PdfFile
    query: str
    messages: List[BaseMessage]
