"""Pipeline - étapes tune_baseline / tune_transformer : recherche d'hyperparamètres avec Optuna.

Usage : python -m src.models.tune baseline     (ou : transformer)

Optuna propose des réglages, on entraîne, on mesure le F1 sur la validation, et Optuna
s'en sert pour proposer de meilleurs réglages à l'essai suivant (algorithme TPE).
Dans MLflow : un run parent « optuna-<modèle> » et un run enfant par essai.
"""

import json
import sys
import warnings
from functools import partial
from pathlib import Path

import mlflow
import optuna
import pandas as pd
from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances

from src.config import load_params, setup_mlflow
from src.data.prepare import sample
from src.models.metrics import compute_metrics
from src.models.train_baseline import build_model

# Les graphiques matplotlib d'Optuna sont « expérimentaux » : avertissement sans intérêt ici
warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)


def suggest_baseline(trial: optuna.Trial, space: dict, cfg: dict) -> dict:
    """Réglages de la baseline proposés par Optuna (le reste vient de params.yaml)."""
    return cfg | {
        "C": trial.suggest_float("C", *space["C"], log=True),
        "max_features": trial.suggest_int("max_features", *space["max_features"], log=True),
        "ngram_max": trial.suggest_int("ngram_max", *space["ngram_max"]),
    }


def suggest_transformer(trial: optuna.Trial, space: dict, cfg: dict) -> dict:
    """Réglages de CamemBERT proposés par Optuna (le reste vient de params.yaml)."""
    return cfg | {
        "learning_rate": trial.suggest_float("learning_rate", *space["learning_rate"], log=True),
        "train_batch_size": trial.suggest_categorical(
            "train_batch_size", space["train_batch_size"]
        ),
    }


def score_baseline(cfg: dict, train: pd.DataFrame, val: pd.DataFrame) -> dict[str, float]:
    """Entraîne une baseline avec ces réglages et renvoie ses métriques de validation."""
    model = build_model(cfg).fit(train["review"], train["label"])
    return compute_metrics(val["label"], model.predict(val["review"]))


def score_transformer(
    cfg: dict, train: pd.DataFrame, val: pd.DataFrame, labels: dict[int, str], seed: int
) -> dict[str, float]:
    """Fine-tune CamemBERT avec ces réglages et renvoie ses métriques de validation."""
    # import local : charger torch/transformers est inutile pour la baseline
    from src.models.train_transformer import fine_tune, load_model, predict

    model, tokenizer = load_model(cfg, labels, seed)
    train_loss = fine_tune(model, tokenizer, cfg, train, seed)
    texts = val["review"].tolist()
    preds = predict(model, tokenizer, texts, cfg["max_length"], cfg["predict_batch_size"])
    return compute_metrics(val["label"], preds) | {"train_loss": train_loss}


def save_report(path: str, study: optuna.Study, metric: str) -> None:
    """Écrit le meilleur essai dans un petit JSON suivi par DVC."""
    report = {
        "metric": metric,
        "best_value": study.best_value,
        "best_trial": study.best_trial.number,
        "n_trials": len(study.trials),
        "best_params": study.best_params,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")


def tune(which: str, params: dict) -> optuna.Study:
    """Lance la recherche Optuna pour « baseline » ou « transformer », suivie dans MLflow."""
    seed, metric, space = params["seed"], params["optuna"]["metric"], params["optuna"][which]
    data = params["data"]["processed_dir"]
    train = pd.read_parquet(f"{data}/train.parquet")
    val = pd.read_parquet(f"{data}/val.parquet")

    if which == "baseline":
        cfg, suggest = params["baseline"], suggest_baseline
        score = partial(score_baseline, train=train, val=val)
    else:
        # Essais plus légers que l'entraînement final, pour tenir sur CPU
        sizes = {k: space[k] for k in ("max_train_samples", "max_eval_samples")}
        cfg, suggest = params["transformer"] | sizes, suggest_transformer
        train = sample(train, sizes["max_train_samples"], seed)
        val = sample(val, sizes["max_eval_samples"], seed)
        score = partial(score_transformer, train=train, val=val, labels=params["labels"], seed=seed)

    def objective(trial: optuna.Trial) -> float:
        trial_cfg = suggest(trial, space, cfg)
        with mlflow.start_run(run_name=f"{which}-essai-{trial.number}", nested=True):
            metrics = score(trial_cfg)
            mlflow.log_params(trial_cfg)
            mlflow.log_metrics(metrics)
        return metrics[metric]

    setup_mlflow(params)
    # graine fixée : même params.yaml -> mêmes réglages proposés
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    with mlflow.start_run(run_name=f"optuna-{which}"):
        study.optimize(objective, n_trials=space["n_trials"])
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric(f"best_{metric}", study.best_value)
        mlflow.log_figure(plot_optimization_history(study).figure, "optimization_history.png")
        mlflow.log_figure(plot_param_importances(study).figure, "param_importances.png")
    return study


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    if which not in ("baseline", "transformer"):
        sys.exit("Usage : python -m src.models.tune baseline|transformer")
    params = load_params()
    study = tune(which, params)
    save_report(params["outputs"][f"tuning_{which}"], study, params["optuna"]["metric"])
    print(f"Meilleur essai #{study.best_trial.number} : {study.best_value:.4f}")
    print(f"Réglages : {study.best_params}")
