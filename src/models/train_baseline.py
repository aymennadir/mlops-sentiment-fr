"""Pipeline - étape train_baseline : TF-IDF + régression logistique, suivie dans MLflow."""

import time

import mlflow
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline

from src.config import load_params, setup_mlflow
from src.models.metrics import compute_metrics, confusion_figure, save_run_info


def build_model(cfg: dict) -> Pipeline:
    """Texte -> vecteur TF-IDF -> régression logistique."""
    return make_pipeline(
        TfidfVectorizer(
            max_features=cfg["max_features"],
            ngram_range=(1, cfg["ngram_max"]),
            min_df=cfg["min_df"],
        ),
        LogisticRegression(C=cfg["C"], max_iter=cfg["max_iter"]),
    )


if __name__ == "__main__":
    params = load_params()
    cfg = params["baseline"]
    data = params["data"]["processed_dir"]
    train = pd.read_parquet(f"{data}/train.parquet")
    val = pd.read_parquet(f"{data}/val.parquet")

    setup_mlflow(params)
    with mlflow.start_run(run_name="baseline") as run:
        # 1. Entraîner sur train (en chronométrant)
        model = build_model(cfg)
        start = time.perf_counter()
        model.fit(train["review"], train["label"])
        train_seconds = time.perf_counter() - start

        # 2. Évaluer sur val
        preds = model.predict(val["review"])
        metrics = compute_metrics(val["label"], preds)
        print(f"baseline (val) : {metrics}, entraînement {train_seconds:.1f} s")

        # 3. Tout enregistrer dans MLflow
        mlflow.log_params(cfg)
        mlflow.log_metrics(metrics | {"train_seconds": round(train_seconds, 1)})
        mlflow.log_figure(confusion_figure(val["label"], preds), "confusion_matrix.png")
        logged = mlflow.sklearn.log_model(
            model, name="model", pip_requirements=[f"scikit-learn=={sklearn.__version__}"]
        )

    # 4. Fiche du run, suivie par DVC (le modèle lui-même est stocké dans MLflow)
    save_run_info(params["outputs"]["baseline_run"], run.info.run_id, logged.model_uri, metrics)
