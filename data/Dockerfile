# ============ Étape 1 : construction (outils de build, jetée à la fin) ============
FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# 1a. Dépendances seules (couche lourde, gardée en cache tant que uv.lock ne change pas)
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --extra cpu --no-install-project

# 1b. Notre code (couche légère, refaite à chaque modification du code)
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra cpu --no-editable

# ============ Étape 2 : image finale (seulement de quoi exécuter) ============
FROM python:3.12-slim-trixie

RUN useradd --create-home --uid 1000 app

COPY --from=builder --chown=app:app /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data/raw/elliptic \
    RUNS_DIR=/runs

WORKDIR /app
USER app

CMD ["python", "-m", "fraudgraph.models.train", "--model", "logreg", "--features", "local"]