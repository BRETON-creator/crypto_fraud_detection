FROM python:3.12-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Install dependencies before copying source so dependency layers remain cacheable.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-dev --extra cpu

COPY src ./src
RUN uv sync --frozen --no-dev --extra cpu

# Image légère du service "data" : DVC et le script de préparation, sans PyTorch
FROM python:3.12-slim AS data

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/

RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --only-group data --no-cache
COPY src ./src

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1
RUN chown app:app /app
USER app
# .git n'est pas monté dans le conteneur : DVC doit fonctionner sans lui
RUN dvc config --global core.no_scm true && dvc config --global core.analytics false

CMD ["python", "-m", "fraudgraph.data.bootstrap", "--remote", "seaweed-docker"]

FROM python:3.12-slim AS runtime

# Utilisateur ordinaire : le conteneur ne tourne pas en root
RUN useradd --create-home --uid 1000 app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
WORKDIR /app
# WORKDIR crée /app en root : on le donne à "app" pour qu'il puisse y écrire (ex. mlruns/)
RUN chown app:app /app

# --chown : les fichiers copiés appartiennent à "app" et non à root
COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --from=builder --chown=app:app /app/src /app/src

# À partir d'ici, tout tourne au nom de "app"
USER app

CMD ["python", "-m", "fraudgraph.models.train", "--help"]
