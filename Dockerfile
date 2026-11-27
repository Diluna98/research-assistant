
# Base application image
FROM python:3.14.10-slim-bookworm AS runtime

WORKDIR /app

# Install application dependencies
COPY requirements-runtime.txt .

RUN python -m pip install --no-cache-dir -r requirements-runtime.txt

# Copy application source code
COPY rag_qa.py .
COPY research_retrieval.py .
COPY retrieve_hybrid.py .

# Document indexing and semantic embeddings
COPY index_paper.py .
COPY retrieve_semantic.py .
COPY document_fingerprint.py .

# Supporting modules
COPY equation_utils.py .
COPY ollama_client.py .
COPY logging_config.py .
COPY config.py .

# Default application command
CMD ["python", "rag_qa.py"]


# Testing image

FROM runtime AS test

RUN python -m pip install --no-cache-dir pytest==9.2.0

# Include Python modules for automated testing
COPY *.py ./

COPY tests/ ./tests/

CMD ["python", "-m", "pytest", "tests", "-v"]


# Production image
FROM runtime AS production