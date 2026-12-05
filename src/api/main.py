"""API FastAPI : /predict, /health, /metrics, et l'interface web sur /.

Lancement : uvicorn src.api.main:app --port 8000
Documentation interactive (Swagger) : http://127.0.0.1:8000/docs
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import mlflow
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, StringConstraints

from src.api import metrics
from src.api.model import SentimentModel
from src.config import load_params, tracking_uri
from src.monitoring import prediction_log

logger = logging.getLogger("uvicorn.error")
PARAMS = load_params()
CFG = PARAMS["api"]
MODEL_NAME = PARAMS["mlflow"]["registered_model_name"]
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", CFG["model_alias"])
STATIC_DIR = Path(__file__).parent / "static"

# Un avis : espaces retirés aux bords, ni vide ni trop long (sinon erreur 422 automatique)
ReviewText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=CFG["max_chars"])
]


class PredictRequest(BaseModel):
    text: ReviewText = Field(
        description="L'avis à analyser, en français",
        examples=["Un film magnifique, les acteurs sont bouleversants."],
    )


class PredictResponse(BaseModel):
    label: str = Field(description="« positif » ou « negatif »")
    score: float = Field(description="Confiance du modèle, entre 0,5 et 1")
    model_version: int
    model_type: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str = Field(description="« ok » si le modèle est chargé, sinon « indisponible »")
    model_name: str
    model_alias: str
    model_version: int | None = None
    model_type: str | None = None
    model_test_f1: float | None = Field(None, description="F1 du modèle sur le jeu de test")
    max_chars: int = Field(description="Longueur maximale d'un avis accepté")
    error: str | None = None


def load_model() -> SentimentModel:
    """Charge le modèle « production » depuis le registre MLflow."""
    mlflow.set_tracking_uri(tracking_uri(PARAMS))
    return SentimentModel.from_registry(MODEL_NAME, MODEL_ALIAS, PARAMS["labels"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Au démarrage : charger le modèle une seule fois (pas à chaque requête)."""
    app.state.model, app.state.load_error = None, None
    try:
        model = load_model()
        app.state.model = model
        metrics.MODEL_INFO.labels(model.name, str(model.version), model.model_type).set(1)
        logger.info("Modèle chargé : %s v%s (%s)", model.name, model.version, model.model_type)
    except Exception as exc:  # l'API démarre quand même : /health dira pourquoi
        app.state.load_error = f"{type(exc).__name__}: {exc}"
        logger.error("Modèle non chargé : %s", app.state.load_error)
    yield


app = FastAPI(
    title="Allociné Sentiment API",
    description="Classe un avis de film en français : positif ou négatif.",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def count_requests(request: Request, call_next):
    """Compte chaque requête par route et code HTTP (taux d'erreur dans Grafana)."""
    response = await call_next(request)
    route = request.scope.get("route")
    path = getattr(route, "path", "autre")  # la route, pas l'URL brute : peu de valeurs
    metrics.REQUESTS.labels(request.method, path, str(response.status_code)).inc()
    return response


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """L'interface web."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
def health(request: Request):
    """État de l'API : 200 si le modèle est prêt, 503 sinon (avec la raison)."""
    model: SentimentModel | None = request.app.state.model
    body = HealthResponse(
        status="ok" if model else "indisponible",
        model_name=MODEL_NAME,
        model_alias=MODEL_ALIAS,
        model_version=model.version if model else None,
        model_type=model.model_type if model else None,
        model_test_f1=model.test_f1 if model else None,
        max_chars=CFG["max_chars"],
        error=None if model else request.app.state.load_error,
    )
    return JSONResponse(body.model_dump(), status_code=200 if model else 503)


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={503: {"description": "Modèle indisponible"}},
)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Analyse un avis et renvoie son sentiment avec un score de confiance."""
    model: SentimentModel | None = request.app.state.model
    if model is None:
        raise HTTPException(503, "Modèle indisponible : voir /health")

    start = time.perf_counter()
    try:
        prediction = model.predict([payload.text])[0]
    except Exception as exc:
        metrics.ERRORS.inc()
        logger.exception("Échec de la prédiction")
        raise HTTPException(500, "Erreur pendant la prédiction") from exc
    seconds = time.perf_counter() - start

    metrics.PREDICTIONS.labels(prediction.label).inc()
    metrics.LATENCY.observe(seconds)
    metrics.CONFIDENCE.observe(prediction.score)
    metrics.TEXT_LENGTH.observe(len(payload.text))
    try:  # le journal sert au suivi du drift : s'il échoue, on répond quand même
        prediction_log.append(
            prediction_log.log_path(PARAMS),
            payload.text,
            prediction.label,
            prediction.score,
            model.version,
        )
    except OSError:
        metrics.LOG_ERRORS.inc()
        logger.exception("Journal des prédictions non écrit")
    return PredictResponse(
        label=prediction.label,
        score=round(prediction.score, 4),
        model_version=model.version,
        model_type=model.model_type,
        latency_ms=round(seconds * 1000, 1),
    )


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    """Métriques au format Prometheus."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
