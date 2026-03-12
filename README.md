# JD Resume Matcher

`jd-resume-matcher` is a local Python project for analyzing job descriptions and resumes. It converts PDFs into structured blocks, enriches them with semantic metadata, and runs a LangGraph-based workflow to compare or inspect the extracted content.

## What the Project Does

- Reads raw job description and resume PDFs from the `data/` directory
- Converts PDFs into structured JSON blocks with Docling
- Extracts summaries and keywords with a local Ollama model
- Stores embeddings locally with FAISS
- Runs an agent graph from `main.py`

## Folder Structure

```text
jd_resume_matcher/
├── app/
│   ├── ai/
│   │   ├── graph.py
│   │   ├── nodes.py
│   │   └── state.py
│   ├── models/
│   ├── prompt/
│   │   ├── jd/
│   │   └── resume/
│   └── utils/
├── data/
│   ├── jds/
│   │   ├── raw/
│   │   └── processed/
│   ├── resumes/
│   │   ├── raw/
│   │   └── processed/
│   └── convert_raw_pdfs_to_blocks.py
├── faiss_store/
├── logs/
├── notebooks/
├── main.py
├── pyproject.toml
├── uv.lock
└── README.md
```

## Structure Description

- `app/ai/`: LangGraph workflow definition, nodes, and shared state.
- `app/models/`: Pydantic models and block schemas used across parsing and analysis.
- `app/prompt/`: Prompt templates for job description and resume-related LLM steps.
- `app/utils/`: Utility code for PDF parsing, semantic analysis, embeddings, vector storage, logging, and helper functions.
- `data/jds/raw/`: Raw job description PDFs.
- `data/jds/processed/`: Processed JSON output generated from JD PDFs.
- `data/resumes/raw/`: Raw resume PDFs.
- `data/resumes/processed/`: Processed JSON output generated from resume PDFs.
- `data/convert_raw_pdfs_to_blocks.py`: Batch preprocessing script that converts raw PDFs into processed JSON files.
- `faiss_store/`: Local FAISS index and metadata files.
- `logs/`: Runtime log output.
- `notebooks/`: Exploration and debugging notebooks.
- `main.py`: Current project entrypoint for running the analysis flow locally.
- `pyproject.toml`: Project metadata and dependency definitions.
- `uv.lock`: Locked dependency versions for reproducible installs with `uv`.

## Requirements

- Python `3.13+`
- [`uv`](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally

The code currently uses the Ollama model `llama3.2:latest`, so make sure that model is available locally:

```bash
ollama pull llama3.2:latest
```

## Install Dependencies With `uv`

Install all project dependencies from `pyproject.toml` and `uv.lock`:

```bash
uv sync
```

If you want to create or refresh the virtual environment explicitly:

```bash
uv venv
uv sync
```

## Packages Used

These are the main Python packages declared in `pyproject.toml`:

- `docling`
- `faiss-cpu`
- `fastapi`
- `langchain`
- `langchain-community`
- `langchain-ollama`
- `langchain-text-splitters`
- `langgraph`
- `pydantic`
- `python-dotenv`
- `sentence-transformers`
- `spacy`
- `uvicorn`

If you prefer to install them manually with `uv add`, the equivalent command is:

```bash
uv add docling faiss-cpu fastapi langchain langchain-community langchain-ollama langchain-text-splitters langgraph pydantic python-dotenv sentence-transformers spacy uvicorn
```

## How To Run

### 1. Preprocess PDFs

Put your files into:

- `data/jds/raw/`
- `data/resumes/raw/`

Then run:

```bash
uv run python data/convert_raw_pdfs_to_blocks.py
```

This generates processed JSON files in:

- `data/jds/processed/`
- `data/resumes/processed/`

### 2. Run the Main Flow

```bash
uv run python main.py
```

## Current Runtime Notes

- `main.py` currently expects specific files such as `data/jds/raw/developer.pdf` and `data/resumes/raw/grad-3.pdf`.
- `app/ai/nodes.py` currently reads preprocessed JSON files directly for testing and debugging.
- The project is currently oriented around local execution rather than a finished FastAPI service.

## Useful Commands

```bash
uv run python main.py
uv run python data/convert_raw_pdfs_to_blocks.py
uv run python -m pip list
```

# How to run the project:

- Please refer to the `notebooks` folder.
- Start with `jd_analyzer.ipynb` to analyze and extract structured information from the Job Description.
- Then proceed to `resume_analyzer.ipynb` to process and extract structured information from the Resume.
- For computing the keyword-based matching score between the JD and Resume,
  refer to `keyword_matching_scorer.ipynb`.
