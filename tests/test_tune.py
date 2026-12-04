"""Tests de la recherche Optuna (rapides, sans MLflow ni CamemBERT)."""

import json

import optuna
import pandas as pd

from src.models.tune import save_report, score_baseline, suggest_baseline, suggest_transformer

BASELINE_CFG = {"max_features": 1000, "ngram_max": 1, "min_df": 1, "C": 1.0, "max_iter": 200}
BASELINE_SPACE = {"C": [0.01, 10.0], "max_features": [100, 1000], "ngram_max": [1, 3]}


def test_suggest_baseline_overrides_only_searched_params():
    trial = optuna.trial.FixedTrial({"C": 0.5, "max_features": 500, "ngram_max": 2})
    cfg = suggest_baseline(trial, BASELINE_SPACE, BASELINE_CFG)
    assert cfg == BASELINE_CFG | {"C": 0.5, "max_features": 500, "ngram_max": 2}


def test_suggest_transformer_keeps_fixed_params():
    space = {"learning_rate": [1e-5, 1e-4], "train_batch_size": [8, 16]}
    trial = optuna.trial.FixedTrial({"learning_rate": 3e-5, "train_batch_size": 8})
    cfg = suggest_transformer(trial, space, {"model_name": "camembert-base", "epochs": 1})
    assert cfg == {
        "model_name": "camembert-base",
        "epochs": 1,
        "learning_rate": 3e-5,
        "train_batch_size": 8,
    }


def test_score_baseline_returns_metrics():
    df = pd.DataFrame(
        {
            "review": ["super film", "génial bravo", "nul à fuir", "ennuyeux et nul"] * 5,
            "label": [1, 1, 0, 0] * 5,
        }
    )
    assert score_baseline(BASELINE_CFG, df, df) == {"accuracy": 1.0, "f1": 1.0}


def test_save_report(tmp_path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda t: t.suggest_float("x", 0.0, 1.0), n_trials=3)
    path = tmp_path / "reports" / "tuning.json"
    save_report(str(path), study, "f1")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["metric"] == "f1"
    assert report["n_trials"] == 3
    assert report["best_value"] == study.best_value
    assert set(report["best_params"]) == {"x"}
