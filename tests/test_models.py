"""Tests des outils de mesure, de la baseline et de l'évaluation (rapides, sans MLflow)."""

import pandas as pd

from src.models.evaluate import to_label_ids
from src.models.metrics import compute_metrics, confusion_figure, load_run_info, save_run_info
from src.models.train_baseline import build_model

LABELS = {0: "negatif", 1: "positif"}


def test_compute_metrics_perfect():
    assert compute_metrics([0, 1, 1, 0], [0, 1, 1, 0]) == {"accuracy": 1.0, "f1": 1.0}


def test_compute_metrics_half_wrong():
    assert compute_metrics([0, 1, 1, 0], [0, 0, 1, 1])["accuracy"] == 0.5


def test_confusion_figure_has_a_plot():
    fig = confusion_figure([0, 1, 1, 0], [0, 1, 0, 0])
    assert len(fig.axes) >= 1


def test_run_info_roundtrip(tmp_path):
    path = str(tmp_path / "models" / "baseline.json")
    save_run_info(path, "abc123", "models:/m-1", {"f1": 0.9})
    assert load_run_info(path) == {
        "run_id": "abc123",
        "model_uri": "models:/m-1",
        "val_metrics": {"f1": 0.9},
    }


def test_baseline_learns_simple_sentiment():
    texts = [
        "film génial excellent",
        "superbe film génial",
        "nul ennuyeux horrible",
        "horrible et nul",
    ] * 5
    labels = [1, 1, 0, 0] * 5
    cfg = {"max_features": 100, "ngram_max": 1, "min_df": 1, "C": 10.0, "max_iter": 200}
    model = build_model(cfg)
    model.fit(texts, labels)
    assert list(model.predict(["génial", "ennuyeux"])) == [1, 0]


def test_to_label_ids_from_sklearn_integers():
    assert to_label_ids([1, 0, 1], LABELS) == [1, 0, 1]


def test_to_label_ids_from_transformers_dataframe():
    preds = pd.DataFrame({"label": ["positif", "negatif"], "score": [0.9, 0.8]})
    assert to_label_ids(preds, LABELS) == [1, 0]
