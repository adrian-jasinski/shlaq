# Training, benchmarks and the web app. Build on the machine that runs it:
#   docker build -t shlaq .
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl zstd \
    && rm -rf /var/lib/apt/lists/*

# Stockfish 19, the version pawn's matches use: UCI_Elo strength shifts between versions.
RUN curl -fsSL https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz \
    | tar -xz -C /opt \
    && ln -s /opt/stockfish/stockfish-linux-x86-64-universal /usr/local/bin/stockfish

# The environment lives outside /app so a bind mount of the repo does not hide it.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 \
    PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 HOME=/tmp
WORKDIR /app
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --group train --no-install-project
COPY src ./src
RUN uv sync --frozen --group train

EXPOSE 8000
CMD ["uvicorn", "shlaq.server:app", "--host", "0.0.0.0", "--port", "8000"]
