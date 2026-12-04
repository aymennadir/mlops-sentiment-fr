"""Chargement du modèle servi depuis le registre MLflow, avec une sortie unique.

Que le modèle en production soit la baseline (scikit-learn) ou CamemBERT (transformers),
l'API reçoit toujours la même chose : une étiquette (« positif » / « negatif ») et un
score de confiance entre 0,5 et 1.
"""

from collections.abc import Callable
from dataclasses import dataclass

import mlflow
from mlflow import MlflowClient


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float


Predictor = Callable[[list[str]], list[Prediction]]


def sklearn_predictor(model, labels: dict[int, str]) -> Predictor:
    """Baseline : la probabilité de la classe choisie sert de score de confiance."""

    def predict(texts: list[str]) -> list[Prediction]:
        probas = model.predict_proba(texts)
        best = probas.argmax(axis=1)
        return [
            Prediction(labels[int(model.classes_[i])], float(p[i]))
            for i, p in zip(best, probas, strict=True)
        ]

    return predict


def transformers_predictor(model) -> Predictor:
    """CamemBERT : le pipeline transformers renvoie déjà « label » et « score »."""

    def predict(texts: list[str]) -> list[Prediction]:
        out = model.predict(texts)
        return [
            Prediction(str(label), float(score))
            for label, score in zip(out["label"], out["score"], strict=True)
        ]

    return predict


@dataclass
class SentimentModel:
    """Le modèle servi, avec de quoi l'identifier dans /health et /metrics."""

    predict: Predictor
    name: str
    alias: str
    version: int
    model_type: str
    test_f1: float | None = None  # score de test recopié dans le registre (étape 5)

    @classmethod
    def from_registry(cls, name: str, alias: str, labels: dict[int, str]) -> "SentimentModel":
        """Charge « models:/<name>@<alias> » (ex. allocine-sentiment@production)."""
        version = MlflowClient().get_model_version_by_alias(name, alias)
        uri = f"models:/{name}@{alias}"
        model_type = version.tags.get("model_type", "inconnu")
        if model_type == "baseline":  # saveur scikit-learn : donne accès à predict_proba
            predictor = sklearn_predictor(mlflow.sklearn.load_model(uri), labels)
        else:
            predictor = transformers_predictor(mlflow.pyfunc.load_model(uri))
        test_f1 = version.tags.get("test_f1")
        return cls(
            predictor,
            name,
            alias,
            int(version.version),
            model_type,
            float(test_f1) if test_f1 is not None else None,
        )
