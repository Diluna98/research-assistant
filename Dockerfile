
# Base application image
FROM python:3.14.10-slim-bookworm AS runtime

WORKDIR /app

# Install application dependencies
COPY requirements-runtime.txt .

RUN python -m pip install --no-cache-dir -r requirements-runtime.txt

# Install the application package
COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN python -m pip install --no-cache-dir --no-deps .

# Default application command
CMD ["python", "-m", "research_assistant.rag.rag_qa"]


# Testing image

FROM runtime AS test

RUN python -m pip install --no-cache-dir pytest==9.2.0

# Include Python modules for automated testing


COPY tests/ ./tests/

CMD ["python", "-m", "pytest", "tests", "-v"]


# Production image
FROM runtime AS production