FROM python:3.12-slim

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY .streamlit/ ./.streamlit/
COPY src/ ./src/
RUN uv sync --frozen --no-dev

# Hugging Face Spaces runs containers with a non-root UID, so point caches to /tmp.
ENV HOME=/tmp \
    HF_HOME=/tmp/huggingface \
    PYTHONUNBUFFERED=1

EXPOSE 7860

CMD ["/app/.venv/bin/streamlit", "run", "src/langchain_huggingface/app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
