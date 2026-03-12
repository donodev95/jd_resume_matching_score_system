from pathlib import Path

from langchain_ollama import ChatOllama

from app.ai.graph import create_agent_graph
from app.ai.state import AgentState
from app.utils.logger import create_logger
from app.utils.vectorstore import FaissVectorStore


def main():
    logger = create_logger("TEST")
    root = Path.cwd()

    jd_file = Path("developer.pdf")
    jd_path = root / "data" / "jds" / "raw" / f"{jd_file.stem}{jd_file.suffix}"

    resume_file = Path("grad-3.pdf")
    resume_path = (
        root / "data" / "resumes" / "raw" / f"{resume_file.stem}{resume_file.suffix}"
    )

    if not jd_path.exists():
        raise FileNotFoundError(f"PDF not found at: {jd_path}")

    if not resume_path.exists():
        raise FileNotFoundError(f"PDF not found at: {resume_path}")

    jd_pdf_bytes = jd_path.read_bytes()
    print(f"Loaded PDF successfully. Size: {len(jd_pdf_bytes)} bytes")

    resume_pdf_bytes = resume_path.read_bytes()
    print(f"Loaded PDF successfully. Size: {len(resume_pdf_bytes)} bytes")

    graph = create_agent_graph()
    config = {"configurable": {"thread_id": "customer_123"}}
    initial_state: AgentState = {
        "query": "",
        "messages": [],
        "jd": {"file_name": jd_file.name, "file_bytes": jd_pdf_bytes},
        "resume": {"file_name": resume_file.name, "file_bytes": resume_pdf_bytes},
    }
    result = graph.invoke(initial_state, config)


if __name__ == "__main__":
    main()
