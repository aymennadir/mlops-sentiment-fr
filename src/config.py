"""Chargement centralisé de la configuration (`params.yaml`)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARAMS_PATH = PROJECT_ROOT / "params.yaml"


def get_params_path() -> Path:
    """Renvoie le chemin de `params.yaml` (surchargeable via la variable `PARAMS_PATH`)."""
    return Path(os.environ.get("PARAMS_PATH", DEFAULT_PARAMS_PATH))


def load_params(path: str | Path | None = None) -> dict[str, Any]:
    """Charge et renvoie les paramètres YAML sous forme de dictionnaire."""
    params_path = Path(path) if path is not None else get_params_path()
    if not params_path.is_file():
        raise FileNotFoundError(f"Fichier de paramètres introuvable : {params_path}")
    with params_path.open(encoding="utf-8") as f:
        params = yaml.safe_load(f)
    if not isinstance(params, dict):
        raise ValueError(f"{params_path} doit contenir un mapping YAML à la racine")
    return params


def tracking_uri(params: dict[str, Any]) -> str:
    """Adresse du serveur MLflow : variable MLFLOW_TRACKING_URI, sinon params.yaml."""
    return os.environ.get("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"])


def setup_mlflow(params: dict[str, Any]) -> None:
    """Connecte MLflow et choisit l'expérience (entraînement, évaluation, registre)."""
    import mlflow  # import local : le reste de la config n'a pas besoin de MLflow

    mlflow.set_tracking_uri(tracking_uri(params))
    mlflow.set_experiment(params["mlflow"]["experiment_name"])
