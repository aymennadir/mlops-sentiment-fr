"""Tests de l'API avec un faux modèle (rapides : ni MLflow ni CamemBERT)."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import CFG, app
from src.api.model import Prediction, SentimentModel, sklearn_predictor, transformers_predictor


def fake_predict(texts: list[str]) -> list[Prediction]:
    """Positif si le texte contient « bien », sinon négatif."""
    return [Prediction("positif" if "bien" in t else "negatif", 0.9) for t in texts]


@pytest.fixture(autouse=True)
def prediction_log_file(tmp_path, monkeypatch):
    """Journal des prédictions dans un dossier temporaire (jamais dans logs/ du projet)."""
    path = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG", str(path))
    return path


@pytest.fixture(autouse=True)
def feedback_log_file(tmp_path, monkeypatch):
    """Journal des retours utilisateurs dans un dossier temporaire."""
    path = tmp_path / "feedback.jsonl"
    monkeypatch.setenv("FEEDBACK_LOG", str(path))
    return path


@pytest.fixture
def client():
    """Client de test SANS le démarrage réel (lifespan) : on injecte le modèle à la main."""
    app.state.model = SentimentModel(fake_predict, "modele-test", "production", 7, "faux", 0.93)
    app.state.load_error = None
    yield TestClient(app)
    app.state.model = None


@pytest.fixture
def client_without_model():
    app.state.model = None
    app.state.load_error = "RestException: modèle introuvable"
    yield TestClient(app)


def test_health_ok(client):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_version"] == 7
    assert body["model_test_f1"] == 0.93
    assert body["max_chars"] == CFG["max_chars"]


def test_health_reports_why_model_is_missing(client_without_model):
    res = client_without_model.get("/health")
    assert res.status_code == 503
    assert res.json()["status"] == "indisponible"
    assert "introuvable" in res.json()["error"]


def test_predict(client):
    res = client.post("/predict", json={"text": "  Très bien filmé  "})
    assert res.status_code == 200
    body = res.json()
    assert body["label"] == "positif"
    assert body["score"] == 0.9
    assert body["model_version"] == 7
    assert body["latency_ms"] >= 0


def test_predict_is_written_to_prediction_log(client, prediction_log_file):
    client.post("/predict", json={"text": "  Très bien filmé  "})
    client.post("/predict", json={"text": "Ennuyeux"})
    lines = [json.loads(line) for line in prediction_log_file.read_text("utf-8").splitlines()]
    assert [(r["text"], r["label"], r["model_version"]) for r in lines] == [
        ("Très bien filmé", "positif", 7),
        ("Ennuyeux", "negatif", 7),
    ]
    assert lines[0]["score"] == 0.9 and lines[0]["timestamp"]


def test_predict_still_answers_when_log_cannot_be_written(client, tmp_path, monkeypatch):
    monkeypatch.setenv("PREDICTION_LOG", str(tmp_path))  # un dossier : écriture impossible
    res = client.post("/predict", json={"text": "bien"})
    assert res.status_code == 200
    assert "sentiment_prediction_log_errors_total 1.0" in client.get("/metrics").text


def test_predict_without_model_returns_503(client_without_model):
    assert client_without_model.post("/predict", json={"text": "bien"}).status_code == 503


@pytest.mark.parametrize(
    "payload",
    [{"text": ""}, {"text": "    "}, {"text": "a" * (CFG["max_chars"] + 1)}, {}, {"texte": "bien"}],
)
def test_predict_rejects_invalid_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_metrics_count_predictions(client):
    client.post("/predict", json={"text": "pas bien du tout"})
    text = client.get("/metrics").text
    assert 'sentiment_predictions_total{label="positif"}' in text
    assert "sentiment_prediction_latency_seconds_bucket" in text
    assert 'api_requests_total{method="POST",path="/predict",status="200"}' in text


@pytest.mark.parametrize(
    ("label", "correct", "expected"),
    [("positif", True, "positif"), ("positif", False, "negatif"), ("negatif", False, "positif")],
)
def test_feedback_is_written_with_true_label(client, feedback_log_file, label, correct, expected):
    payload = {"text": " Pas mauvais ", "label": label, "correct": correct, "model_version": 7}
    res = client.post("/feedback", json=payload)
    assert res.status_code == 200
    assert res.json() == {"status": "enregistré", "true_label": expected}
    (record,) = [json.loads(line) for line in feedback_log_file.read_text("utf-8").splitlines()]
    assert record["text"] == "Pas mauvais"
    assert (record["predicted"], record["correct"], record["label"]) == (label, correct, expected)
    assert record["model_version"] == 7 and record["timestamp"]


def test_feedback_is_counted_in_metrics(client):
    payload = {"text": "bien", "label": "positif", "correct": False, "model_version": 7}
    client.post("/feedback", json=payload)
    assert 'sentiment_feedback_total{verdict="incorrect"}' in client.get("/metrics").text


@pytest.mark.parametrize(
    "payload",
    [
        {"text": "", "label": "positif", "correct": True, "model_version": 7},
        {"text": "bien", "label": "neutre", "correct": True, "model_version": 7},
        {"text": "bien", "label": "positif", "model_version": 7},
    ],
)
def test_feedback_rejects_invalid_input(client, payload):
    assert client.post("/feedback", json=payload).status_code == 422


def test_feedback_fails_cleanly_when_log_cannot_be_written(client, tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBACK_LOG", str(tmp_path))  # un dossier : écriture impossible
    payload = {"text": "bien", "label": "positif", "correct": True, "model_version": 7}
    assert client.post("/feedback", json=payload).status_code == 500


def test_home_serves_web_interface(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "Allociné" in res.text
    assert client.get("/static/app.js").status_code == 200


def test_web_files_are_revalidated_by_the_browser(client):
    for path in ("/", "/static/app.js", "/static/style.css"):
        assert client.get(path).headers["cache-control"] == "no-cache"


def test_sklearn_predictor_uses_probability_of_chosen_class():
    class Model:
        classes_ = np.array([0, 1])

        def predict_proba(self, texts):
            return np.array([[0.2, 0.8], [0.7, 0.3]])

    preds = sklearn_predictor(Model(), {0: "negatif", 1: "positif"})(["a", "b"])
    assert preds == [Prediction("positif", 0.8), Prediction("negatif", 0.7)]


def test_transformers_predictor_reads_label_and_score():
    class Model:
        def predict(self, texts):
            return {"label": ["negatif"], "score": [0.95]}

    assert transformers_predictor(Model())(["x"]) == [Prediction("negatif", 0.95)]
