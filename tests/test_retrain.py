"""Tests du réentraînement après drift (étape 9) : annotation, données, décision."""

import json

import pandas as pd
import pytest

from src.monitoring import prediction_log, pushgateway
from src.monitoring.retrain_on_drift import (
    ALLOCINE,
    NEW,
    annotate,
    last_retrain_date,
    should_promote,
    training_mix,
)

LABELS = {0: "negatif", 1: "positif"}
CFG = {"min_gain": 0.0, "max_regression": 0.01}


def test_annotate_keeps_only_known_positive_or_negative_texts():
    oracle = pd.DataFrame(
        {
            "text": ["super tweet", "tweet nul", "tweet neutre"],
            "label": ["positif", "negatif", None],  # None = neutre
        }
    )
    received = ["super tweet ", "super tweet", "tweet nul", "tweet neutre", "avis Allociné"]
    annotated = annotate(received, oracle)
    assert annotated.to_dict("records") == [
        {"text": "super tweet", "label": "positif"},  # espaces retirés, doublon compté une fois
        {"text": "tweet nul", "label": "negatif"},
    ]


@pytest.mark.parametrize(
    ("candidate", "production", "expected", "reason"),
    [
        ({NEW: 0.85, ALLOCINE: 0.93}, {NEW: 0.75, ALLOCINE: 0.935}, True, "meilleur"),
        ({NEW: 0.74, ALLOCINE: 0.94}, {NEW: 0.75, ALLOCINE: 0.935}, False, "pas meilleur"),
        ({NEW: 0.90, ALLOCINE: 0.90}, {NEW: 0.75, ALLOCINE: 0.935}, False, "oublie"),
        ({NEW: 0.80, ALLOCINE: 0.80}, None, True, "aucun modèle"),
    ],
)
def test_promotion_rule(candidate, production, expected, reason):
    promoted, why = should_promote(candidate, production, CFG)
    assert promoted is expected
    assert reason in why


def test_promotion_tolerates_a_small_drop_on_allocine():
    # -0,005 sur Allociné : sous la tolérance de 0,01, le gain sur les tweets l'emporte
    promoted, _ = should_promote({NEW: 0.85, ALLOCINE: 0.930}, {NEW: 0.75, ALLOCINE: 0.935}, CFG)
    assert promoted


def test_training_mix_keeps_original_reviews_and_adds_annotated_texts(tmp_path):
    pd.DataFrame({"review": [f"avis {i}" for i in range(6)], "label": [0, 1] * 3}).to_parquet(
        tmp_path / "train.parquet"
    )
    params = {
        "seed": 42,
        "labels": LABELS,
        "data": {"processed_dir": str(tmp_path), "text_column": "review", "label_column": "label"},
    }
    annotated = pd.DataFrame({"text": ["bof #nul", "top !"], "label": ["negatif", "positif"]})
    mix = training_mix(params, "baseline", annotated)
    assert mix["source"].value_counts().to_dict() == {ALLOCINE: 6, NEW: 2}
    new = mix[mix["source"] == NEW].set_index("review")["label"].to_dict()
    assert new == {"bof #nul": 0, "top !": 1}  # étiquettes converties en 0/1


def test_prediction_log_since_keeps_only_newer_predictions(tmp_path):
    path = tmp_path / "predictions.jsonl"
    lines = [
        {"timestamp": f"2026-12-05T10:0{i}:00+00:00", "text": f"t{i}", "label": "positif"}
        for i in range(4)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    recent = prediction_log.read_last(path, 10, since="2026-12-05T10:01:00+00:00")
    assert [r["text"] for r in recent] == ["t2", "t3"]


def test_last_retrain_date_reads_the_report(tmp_path):
    params = {"retrain": {"report": str(tmp_path / "retrain.json")}}
    assert last_retrain_date(params) is None  # jamais réentraîné
    (tmp_path / "retrain.json").write_text('{"date": "2026-12-05T12:00:00+00:00"}', "utf-8")
    assert last_retrain_date(params) == "2026-12-05T12:00:00+00:00"


def test_pushgateway_failure_does_not_stop_the_task(monkeypatch):
    monkeypatch.setenv("PUSHGATEWAY_URL", "http://127.0.0.1:1")  # port fermé
    params = {"monitoring": {"pushgateway_url": "inutile"}}
    assert pushgateway.push(params, "test", {"une_metrique": ("description", 1.0)}) is False
