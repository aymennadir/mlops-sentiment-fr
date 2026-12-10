"""Tests du réentraînement après drift (étape 9) : annotation, données, décision."""

import json

import pandas as pd
import pytest

from src.monitoring import prediction_log, pushgateway
from src.monitoring.retrain_on_drift import (
    ALLOCINE,
    BEHAVIOR,
    HARD,
    NEW,
    annotate,
    last_retrain_date,
    merge_annotations,
    should_promote,
    training_mix,
)

LABELS = {0: "negatif", 1: "positif"}
CFG = {"min_gain": 0.0, "max_regression": {ALLOCINE: 0.01, NEW: 0.01, BEHAVIOR: 0.0}}
PROD = {NEW: 0.75, ALLOCINE: 0.935, BEHAVIOR: 0.70}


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
    ("candidate", "expected", "reason"),
    [
        ({NEW: 0.85, ALLOCINE: 0.93, BEHAVIOR: 0.70}, True, "meilleur"),
        ({NEW: 0.74, ALLOCINE: 0.94, BEHAVIOR: 0.90}, False, "pas meilleur"),
        ({NEW: 0.90, ALLOCINE: 0.90, BEHAVIOR: 0.90}, False, "régresse sur les avis Allociné"),
        ({NEW: 0.90, ALLOCINE: 0.94, BEHAVIOR: 0.65}, False, "régresse sur les cas difficiles"),
    ],
)
def test_promotion_rule_after_a_drift(candidate, expected, reason):
    promoted, why = should_promote(candidate, PROD, CFG)
    assert promoted is expected
    assert reason in why


def test_promotion_without_production_model():
    assert should_promote({NEW: 0.5, ALLOCINE: 0.5, BEHAVIOR: 0.5}, None, CFG)[0]


def test_promotion_tolerates_a_small_drop_on_allocine():
    # -0,005 sur Allociné : sous la tolérance de 0,01, le gain sur les tweets l'emporte
    candidate = {NEW: 0.85, ALLOCINE: 0.930, BEHAVIOR: 0.70}
    assert should_promote(candidate, PROD, CFG)[0]


@pytest.mark.parametrize(
    ("candidate", "expected", "reason"),
    [
        ({NEW: 0.75, ALLOCINE: 0.935, BEHAVIOR: 0.85}, True, "meilleur sur les cas difficiles"),
        ({NEW: 0.80, ALLOCINE: 0.94, BEHAVIOR: 0.70}, False, "pas meilleur sur les cas"),
        ({NEW: 0.70, ALLOCINE: 0.935, BEHAVIOR: 0.85}, False, "régresse sur les nouvelles"),
    ],
)
def test_promotion_rule_when_forced_targets_hard_cases(candidate, expected, reason):
    # --force : l'objectif est les cas difficiles ; les tweets deviennent un garde-fou
    promoted, why = should_promote(candidate, PROD, CFG, target=BEHAVIOR)
    assert promoted is expected
    assert reason in why


def test_merge_annotations_keeps_previous_ones_without_duplicates():
    previous = pd.DataFrame({"text": ["vieux tweet", "tweet repris"], "label": ["positif"] * 2})
    new = pd.DataFrame({"text": ["tweet repris", "nouveau"], "label": ["negatif", "positif"]})
    merged = merge_annotations(previous, new)
    assert merged.set_index("text")["label"].to_dict() == {
        "vieux tweet": "positif",  # appris la fois d'avant : on le garde
        "tweet repris": "negatif",  # annoté deux fois : la plus récente l'emporte
        "nouveau": "positif",
    }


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
    hard = pd.DataFrame({"review": ["pas mauvais"] * 3, "label": [1] * 3})
    mix = training_mix(params, "baseline", annotated, hard)
    assert mix["source"].value_counts().to_dict() == {ALLOCINE: 6, HARD: 3, NEW: 2}
    new = mix[mix["source"] == NEW].set_index("review")["label"].to_dict()
    assert new == {"bof #nul": 0, "top !": 1}  # étiquettes converties en 0/1
    assert len(training_mix(params, "baseline", annotated)) == 8  # sans cas difficiles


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
