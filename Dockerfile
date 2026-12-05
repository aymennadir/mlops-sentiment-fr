# syntax=docker/dockerfile:1
# Image de l'API de sentiment : FastAPI + interface web.
# Le modèle n'est PAS dans l'image : l'API le télécharge au démarrage depuis le
# registre MLflow (alias @production), comme en local.
#
#   docker build -t allocine-sentiment-api .

ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.13.9

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# --- Étape 1 : installer les dépendances (versions exactes de uv.lock) ---
FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=uv /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
# --no-default-groups : seulement les dépendances de service (pas DVC, Optuna, datasets...)
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project

# --- Étape 2 : image finale, sans uv ni cache de compilation ---
FROM python:${PYTHON_VERSION}-slim
# logs/ : journal des prédictions (étape 8), monté en volume par docker-compose
RUN useradd --create-home --uid 1000 app && mkdir -p /app/logs && chown app /app/logs
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY params.yaml ./
COPY src ./src
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MLFLOW_DISABLE_AGENT_HINT=1
USER app
EXPOSE 8000
# /health répond 503 tant que le modèle n'est pas chargé : le conteneur passe alors « unhealthy ».
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
