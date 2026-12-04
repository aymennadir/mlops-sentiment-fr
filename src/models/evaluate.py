"""Pipeline - étape evaluate : compare les deux modèles sur le jeu de test (jamais vu)."""

import json
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

from src.config import load_params, setup_mlflow
from src.models.metrics import compute_metrics, confusion_figure, load_run_info


def to_label_ids(predictions, labels: dict[int, str]) -> list[int]:
    """Uniformise les sorties MLflow : entiers (scikit-learn) ou noms de classe (transformers)."""
    if isinstance(predictions, pd.DataFrame):  # transformers renvoie un tableau (label, score)
        predictions = predictions["label"]
    name_to_id = {name: i for i, name in labels.items()}
    return [name_to_id[p] if isinstance(p, str) else int(p) for p in predictions]


if __name__ == "__main__":
    params = load_params()
    outputs = params["outputs"]
    test = pd.read_parquet(f"{params['data']['processed_dir']}/test.parquet")

    setup_mlflow(params)
    client = MlflowClient()
    report = {}
    for name in ("baseline", "transformer"):
        info = load_run_info(outputs[f"{name}_run"])

        # Recharger le modèle depuis MLflow, exactement comme le fera l'API
        model = mlflow.pyfunc.load_model(info["model_uri"])
        preds = to_label_ids(model.predict(test["review"].tolist()), params["labels"])
        metrics = compute_metrics(test["label"], preds)
        report[name] = metrics
        print(f"{name} (test) : {metrics}")

        # Ajouter les scores de test au run d'entraînement correspondant
        for key, value in metrics.items():
            client.log_metric(info["run_id"], f"test_{key}", value)
        fig = confusion_figure(test["label"], preds)
        client.log_figure(info["run_id"], fig, "confusion_matrix_test.png")

    Path(outputs["evaluation_report"]).parent.mkdir(parents=True, exist_ok=True)
    Path(outputs["evaluation_report"]).write_text(json.dumps(report, indent=2), encoding="utf-8")
