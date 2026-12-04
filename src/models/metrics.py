"""Outils communs aux modèles : métriques, matrice de confusion, fiche de run."""

import json
from pathlib import Path

from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Accuracy et F1 (la classe positive est 1)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
    }


def confusion_figure(y_true, y_pred) -> Figure:
    """Matrice de confusion : lignes = vraie classe, colonnes = prédiction."""
    display = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["négatif", "positif"], cmap="Blues"
    )
    return display.figure_


def save_run_info(path: str, run_id: str, model_uri: str, metrics: dict[str, float]) -> None:
    """Écrit la fiche d'un entraînement : quel run MLflow, où est le modèle, quels scores."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    info = {"run_id": run_id, "model_uri": model_uri, "val_metrics": metrics}
    Path(path).write_text(json.dumps(info, indent=2), encoding="utf-8")


def load_run_info(path: str) -> dict:
    """Relit une fiche écrite par save_run_info."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
