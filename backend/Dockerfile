FROM python:3.12-slim

# Copy the uv binary from the official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set working directory
WORKDIR /app

# Enable bytecode compilation
ENV UV_COMPILE_BYTECODE=1

# Copy dependency configuration files
COPY pyproject.toml uv.lock ./

# Install dependencies (utilize layer caching)
RUN uv sync --frozen --no-install-project

# Pre-download the sentence-transformers embedding model weights to bake them into the image
RUN uv run python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

# Copy the application source code
COPY . .

# Final environment variables setup
ENV PYTHONPATH=/app/src
EXPOSE 8000

# Start FastAPI server
CMD ["uv", "run", "uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8000"]
