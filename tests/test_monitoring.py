"""Tests du suivi de production : journal, indicateurs de texte, verdicts de drift."""

import pandas as pd
import pytest

from src.monitoring import drift_report, prediction_log
from src.monitoring.features import FEATURES, text_features

CFG = {"drift_threshold": 0.5, "low_confidence": 0.7}


def test_text_features_on_a_simple_example():
    row = text_features(pd.Series(["Super FILM #top !"])).iloc[0]
    assert list(row.index) == list(FEATURES)
    assert row["nb_caracteres"] == 17
    assert row["nb_mots"] == 4
    assert row["longueur_mot_moyenne"] == pytest.approx(14 / 4)  # 17 caractères - 3 espaces
    assert row["part_non_lettres"] == pytest.approx(2 / 17)  # « # » et « ! »
    assert row["part_majuscules"] == pytest.approx(5 / 12)  # S, F, I, L, M sur 12 lettres


def test_text_features_handle_empty_text():
    row = text_features(pd.Series([""])).iloc[0]
    assert row.isna().sum() == 0 and row["nb_caracteres"] == 0


def test_prediction_log_keeps_order_and_reads_last_lines(tmp_path):
    path = tmp_path / "sous-dossier" / "predictions.jsonl"  # dossier créé au besoin
    for i in range(5):
        prediction_log.append(path, f"avis {i} « accentué »", "positif", 0.91234, 2)
    last = prediction_log.read_last(path, 2)
    assert [r["text"] for r in last] == ["avis 3 « accentué »", "avis 4 « accentué »"]
    assert last[0]["score"] == 0.9123 and last[0]["model_version"] == 2
    assert prediction_log.read_last(tmp_path / "absent.jsonl", 10) == []


def test_log_path_can_be_overridden_by_environment(monkeypatch):
    params = {"monitoring": {"prediction_log": "logs/predictions.jsonl"}}
    assert prediction_log.log_path(params).as_posix() == "logs/predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG", "/tmp/autre.jsonl")
    assert prediction_log.log_path(params).as_posix() == "/tmp/autre.jsonl"


def metric(column, method, score, threshold):
    return {
        "config": {
            "type": "evidently:metric_v2:ValueDrift",
            "column": column,
            "method": method,
            "threshold": threshold,
        },
        "value": score,
    }


def test_column_verdicts_read_p_values_and_scores_the_right_way():
    snapshot = {
        "metrics": [
            {"config": {"type": "evidently:metric_v2:DriftedColumnsCount"}, "value": {}},
            metric("nb_mots", "K-S p_value", 0.001, 0.05),  # p-value basse : drift
            metric("etiquette", "Z-test p_value", 0.30, 0.05),  # p-value haute : stable
            metric("texte", "Percentile text content drift", 0.99, 0.95),  # score haut : drift
        ]
    }
    verdicts = drift_report.column_verdicts(snapshot)
    assert {col: v["drift"] for col, v in verdicts.items()} == {
        "nb_mots": True,
        "etiquette": False,
        "texte": True,
    }


def records(n, label="positif", score=0.95):
    return [
        {"timestamp": f"t{i}", "text": "x", "label": label, "score": score, "model_version": 2}
        for i in range(n)
    ]


def test_summary_decides_drift_from_the_share_of_drifted_columns():
    verdicts = {c: {"drift": c in {"a", "b"}} for c in "abcd"}  # 2 colonnes sur 4
    summary = drift_report.summarize(verdicts, records(10, score=0.6), 1000, CFG)
    assert summary["part_colonnes_en_drift"] == 0.5
    assert summary["drift_detecte"] is True  # 50 % >= seuil de 50 %
    assert summary["colonnes_en_drift"] == ["a", "b"]
    assert summary["part_faible_confiance"] == 1.0  # 0,6 < 0,7
    verdicts["b"]["drift"] = False
    assert drift_report.summarize(verdicts, records(10), 1000, CFG)["drift_detecte"] is False


def test_drift_is_judged_against_the_closest_reference():
    # Après un réentraînement sur des tweets, le modèle connaît les avis ET les tweets :
    # un trafic de tweets n'est pas un drift s'il ressemble à la référence « tweets ».
    avis = ({"reference": "avis", "part_colonnes_en_drift": 1.0}, "rapport avis")
    tweets = ({"reference": "tweets", "part_colonnes_en_drift": 0.0}, "rapport tweets")
    assert drift_report.closest([avis, tweets]) == tweets
    egalite = ({"reference": "tweets", "part_colonnes_en_drift": 1.0}, "rapport tweets")
    assert drift_report.closest([avis, egalite]) == avis  # égalité : les avis d'entraînement


def test_drift_report_waits_for_enough_predictions(tmp_path, monkeypatch, capsys):
    log = tmp_path / "predictions.jsonl"
    prediction_log.append(log, "un seul avis", "positif", 0.9, 2)
    monkeypatch.setenv("PREDICTION_LOG", str(log))
    params = {"monitoring": {"prediction_log": "inutile", "current_window": 500, "min_current": 50}}
    assert drift_report.drift_report(params) is None
    assert "au moins 50" in capsys.readouterr().out


def test_evidently_detects_short_texts_as_drift():
    """Petit cas réel : des avis longs en référence, des textes très courts en production."""
    long_reviews = [
        f"Un film {i} vraiment réussi, les acteurs jouent juste et la mise "
        "en scène est soignée du début à la fin."
        for i in range(80)
    ]
    short_texts = [f"bof #film{i} @ami" for i in range(80)]
    labels = ["positif", "negatif"] * 40
    reference = drift_report.to_frame(long_reviews, labels)
    current = drift_report.to_frame(short_texts, labels)
    _, verdicts = drift_report.run_drift(reference, current, drift_share=0.5)
    assert verdicts["nb_caracteres"]["drift"] and verdicts["part_non_lettres"]["drift"]
    assert not verdicts["etiquette"]["drift"]  # même répartition positif/négatif
