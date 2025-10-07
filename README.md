# RoadSense AI — Document QA Assistant

Small deployable project demonstrating:
- Document Question Answering (doc-QA) and summarization using open models.
- Retrieval-Augmented Generation (RAG) with FAISS + Sentence-Transformers.
- Python codebase, Streamlit frontend, and FastAPI REST endpoint.
- Works without paid APIs (uses open Hugging Face models).

## Features
- Upload PDF, ask questions about it (doc-QA).
- Get a short summary of the document.
- REST API endpoints:
  - `POST /query` — form-data: `pdf` (file), `question` (string)
  - `POST /summarize` — form-data: `pdf` (file)

## Quick start (local)
1. Create a virtualenv and install:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
