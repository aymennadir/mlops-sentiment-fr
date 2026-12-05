"""Étape 9 : drift détecté -> annotation -> réentraînement -> évaluation -> registre -> API.

    python -m src.monitoring.retrain_on_drift                    # une vérification
    python -m src.monitoring.retrain_on_drift --model baseline   # démo rapide (~2 min)
    python -m src.monitoring.retrain_on_drift --watch            # mode automatique (boucle)

1. Evidently compare les prédictions reçues depuis le dernier réentraînement à la référence.
2. Pas de drift : rien à faire. Drift : les textes reçus sont « annotés » (ici simulé avec
   les étiquettes du jeu de tweets ; en entreprise, ce serait une équipe d'annotation).
3. Un nouveau modèle est entraîné sur avis Allociné + textes annotés (tracé dans MLflow).
4. Il est évalué sur DEUX tests : les avis Allociné et des tweets jamais vus.
5. Il entre au registre en staging, et ne passe en production que s'il est meilleur sur
   les nouvelles données SANS oublier les avis Allociné.
6. Si promu : l'API redémarre et charge le nouveau modèle.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import tempfile
import time
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow import MlflowClient

from src.config import load_params, setup_mlflow
from src.models.metrics import compute_metrics, confusion_figure
from src.models.register import get_alias, register_run, set_production
from src.monitoring import drift_report, prediction_log, pushgateway
from src.monitoring.simulate_traffic import api_url

ALLOCINE, NEW = "allocine", "nouvelles_donnees"  # les deux jeux de test


# --- 2. Annotation (simulée) -------------------------------------------------------------


def load_tweets(params: dict[str, Any], filename: str) -> pd.DataFrame:
    """Un fichier du jeu de tweets : colonnes text, label (positif/negatif, ou vide si neutre)."""
    from huggingface_hub import hf_hub_download  # installé avec datasets (groupe train)

    cfg = params["monitoring"]
    path = hf_hub_download(cfg["drift_dataset"], filename, repo_type="dataset")
    tweets = pd.read_json(path, lines=True)
    return pd.DataFrame(
        {"text": tweets["text"].str.strip(), "label": tweets["label"].map(cfg["drift_labels"])}
    )


def annotate(texts: list[str], oracle: pd.DataFrame) -> pd.DataFrame:
    """Simule l'annotation humaine : retrouve la vraie étiquette des textes reçus.

    Les textes inconnus de l'annotateur (par exemple les avis Allociné du jeu de test, qui
    ne doivent jamais servir à l'entraînement) et les neutres sont écartés. Un texte reçu
    plusieurs fois ne compte qu'une fois."""
    known = oracle.dropna(subset=["label"]).drop_duplicates("text").set_index("text")["label"]
    unique = pd.Series(texts, dtype=str).str.strip().drop_duplicates()
    annotated = pd.DataFrame({"text": unique, "label": unique.map(known)}).dropna()
    return annotated.reset_index(drop=True)


# --- 3. Données d'entraînement et de test ------------------------------------------------


def label_ids(names: pd.Series, labels: dict[int, str]) -> pd.Series:
    """positif/negatif -> 1/0, selon la section labels de params.yaml."""
    return names.map({name: i for i, name in labels.items()}).astype(int)


def training_mix(params: dict[str, Any], kind: str, annotated: pd.DataFrame) -> pd.DataFrame:
    """Avis Allociné d'origine (même échantillon qu'au premier entraînement) + textes annotés.

    Garder les avis d'origine évite l'« oubli » : un modèle réentraîné seulement sur des
    tweets deviendrait moins bon sur les avis de films."""
    from src.data.prepare import sample

    data, seed = params["data"], params["seed"]
    train = pd.read_parquet(Path(data["processed_dir"]) / "train.parquet")
    if kind == "transformer":  # même sous-échantillon que l'étape train_transformer
        train = sample(train, params["transformer"]["max_train_samples"], seed)
    allocine = pd.DataFrame(
        {"review": train[data["text_column"]], "label": train[data["label_column"]]}
    ).assign(source=ALLOCINE)
    new = pd.DataFrame(
        {"review": annotated["text"], "label": label_ids(annotated["label"], params["labels"])}
    ).assign(source=NEW)
    mix = pd.concat([allocine, new], ignore_index=True)
    return mix.sample(frac=1, random_state=seed).reset_index(drop=True)  # mélange


def test_sets(params: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Les deux tests : avis Allociné (jeu de test) et tweets jamais envoyés à l'API."""
    data = params["data"]
    allocine = pd.read_parquet(Path(data["processed_dir"]) / "test.parquet")
    tweets = load_tweets(params, params["retrain"]["drift_test_file"]).dropna()
    return {
        ALLOCINE: pd.DataFrame(
            {"review": allocine[data["text_column"]], "label": allocine[data["label_column"]]}
        ),
        NEW: pd.DataFrame(
            {"review": tweets["text"], "label": label_ids(tweets["label"], params["labels"])}
        ),
    }


# --- 4 et 5. Évaluation et décision ------------------------------------------------------


def should_promote(
    candidate: dict[str, float], production: dict[str, float] | None, cfg: dict[str, Any]
) -> tuple[bool, str]:
    """Règle de promotion après un drift (scores = F1 par jeu de test).

    Le candidat doit être meilleur sur les nouvelles données ET ne pas perdre plus de
    max_regression sur les avis Allociné."""
    if production is None:
        return True, "aucun modèle en production"
    gain = candidate[NEW] - production[NEW]
    drop = production[ALLOCINE] - candidate[ALLOCINE]
    if gain <= cfg["min_gain"]:
        return False, f"pas meilleur sur les nouvelles données (F1 {gain:+.3f})"
    if drop > cfg["max_regression"]:
        return False, (
            f"oublie les avis Allociné (F1 {-drop:+.3f}, baisse tolérée "
            f"{cfg['max_regression']:.3f})"
        )
    return True, (
        f"meilleur sur les nouvelles données (F1 {gain:+.3f}) "
        f"sans oublier les avis Allociné (F1 {-drop:+.3f})"
    )


def evaluate_production(
    params: dict[str, Any], client: MlflowClient, tests: dict[str, pd.DataFrame]
) -> tuple[str | None, dict[str, float] | None]:
    """F1 du modèle en production sur les deux tests (version, scores), ou (None, None).

    Sur Allociné : le score déjà calculé à l'étape 5 (tag test_f1). Sur les nouvelles
    données : on le calcule maintenant, en rechargeant le modèle comme le fait l'API."""
    from src.models.evaluate import to_label_ids

    name = params["mlflow"]["registered_model_name"]
    version = get_alias(client, name, params["registry"]["production_alias"])
    if version is None:
        return None, None
    model = mlflow.pyfunc.load_model(f"models:/{name}/{version.version}")
    preds = to_label_ids(model.predict(tests[NEW]["review"].tolist()), params["labels"])
    new_f1 = compute_metrics(tests[NEW]["label"], preds)["f1"]
    client.set_model_version_tag(name, version.version, "test_f1_nouvelles", str(round(new_f1, 4)))
    del model
    gc.collect()  # libère la mémoire avant l'entraînement
    return version.version, {ALLOCINE: float(version.tags["test_f1"]), NEW: new_f1}


# --- 3 et 4. Réentraînement tracé dans MLflow --------------------------------------------


def fit(params: dict[str, Any], kind: str, mix: pd.DataFrame) -> tuple[Callable, Callable]:
    """Entraîne le modèle choisi ; renvoie (prédire des textes -> 0/1, l'enregistrer)."""
    seed, labels = params["seed"], params["labels"]
    if kind == "baseline":
        import sklearn

        from src.models.train_baseline import build_model

        model = build_model(params["baseline"])
        model.fit(mix["review"], mix["label"])
        return model.predict, lambda: mlflow.sklearn.log_model(
            model, name="model", pip_requirements=[f"scikit-learn=={sklearn.__version__}"]
        )

    import torch
    import transformers

    from src.models.train_transformer import fine_tune, load_model
    from src.models.train_transformer import predict as predict_ids

    cfg = params["transformer"]
    model, tokenizer = load_model(cfg, labels, seed)
    mlflow.log_metric("train_loss", fine_tune(model, tokenizer, cfg, mix, seed))
    return (
        lambda texts: predict_ids(
            model, tokenizer, list(texts), cfg["max_length"], cfg["predict_batch_size"]
        ),
        lambda: mlflow.transformers.log_model(  # mêmes réglages que train_transformer.py
            transformers_model={"model": model, "tokenizer": tokenizer},
            name="model",
            task="text-classification",
            model_config={
                "truncation": True,
                "max_length": cfg["max_length"],
                "batch_size": cfg["predict_batch_size"],
            },
            pip_requirements=[
                f"transformers=={transformers.__version__}",
                f"torch=={torch.__version__.split('+')[0]}",
                "sentencepiece",
            ],
        ),
    )


def retrain(
    params: dict[str, Any],
    kind: str,
    mix: pd.DataFrame,
    tests: dict[str, pd.DataFrame],
    window_texts: list[str],
    drift: dict[str, Any],
) -> tuple[str, dict[str, float]]:
    """Entraîne, évalue et enregistre le candidat dans MLflow ; renvoie (run_id, F1 par test)."""
    setup_mlflow(params)
    run_name = "baseline" if kind == "baseline" else "camembert"  # = model_type pour l'API
    tags = {"declencheur": "drift", "part_colonnes_en_drift": str(drift["part_colonnes_en_drift"])}
    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        counts = mix["source"].value_counts()
        mlflow.log_params(
            params["baseline" if kind == "baseline" else "transformer"]
            | {"n_allocine": int(counts.get(ALLOCINE, 0)), "n_nouvelles_donnees": int(counts[NEW])}
        )
        start = time.perf_counter()
        predict, log_model = fit(params, kind, mix)
        mlflow.log_metric("train_seconds", round(time.perf_counter() - start, 1))

        scores = {}
        for name, test in tests.items():
            preds = predict(test["review"].tolist())
            metrics = compute_metrics(test["label"], preds)
            scores[name] = metrics["f1"]
            # test_f1 et test_accuracy = Allociné, comme les modèles des étapes 3 à 5
            suffix = "" if name == ALLOCINE else "_nouvelles"
            mlflow.log_metrics({f"test_{k}{suffix}": v for k, v in metrics.items()})
            mlflow.log_figure(confusion_figure(test["label"], preds), f"confusion_test_{name}.png")
            print(f"  candidat, test {name:18} : {metrics}")

        # Une référence de plus pour Evidently (à côté des avis d'entraînement) : les textes
        # récents, avec les réponses du nouveau modèle (ce qu'il sait maintenant traiter).
        names = pd.Series(predict(window_texts)).map(params["labels"])
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "reference.parquet"
            pd.DataFrame({"text": window_texts, "label": names}).to_parquet(reference)
            mlflow.log_artifact(str(reference), artifact_path="reference")
            new_data = Path(tmp) / "nouvelles_donnees.parquet"
            mix[mix["source"] == NEW].to_parquet(new_data)  # traçabilité des données ajoutées
            mlflow.log_artifact(str(new_data), artifact_path="data")
        mlflow.log_dict(drift, "drift/drift.json")
        log_model()
    return run.info.run_id, scores


# --- 6. Mise à jour de l'API -------------------------------------------------------------


def restart_api(params: dict[str, Any], expected_version: str, timeout: int = 300) -> bool:
    """Redémarre le conteneur api et attend qu'il serve la nouvelle version."""
    result = subprocess.run(
        ["docker", "compose", "restart", "api"], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        print(f"Redémarrage impossible ({result.stderr.strip()}) : relancer l'API à la main.")
        return False
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{api_url(params)}/health", timeout=5) as response:
                if str(json.load(response).get("model_version")) == str(expected_version):
                    return True
        except OSError:
            pass  # l'API charge encore le modèle
        time.sleep(5)
    return False


# --- La boucle complète ------------------------------------------------------------------


def last_retrain_date(params: dict[str, Any]) -> str | None:
    """Date du dernier réentraînement : seules les prédictions suivantes comptent ensuite."""
    path = Path(params["retrain"]["report"])
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("date")


def check_once(params: dict[str, Any], kind: str) -> dict[str, Any]:
    """Une vérification complète ; renvoie ce qui a été fait."""
    cfg, name = params["retrain"], params["mlflow"]["registered_model_name"]
    since = last_retrain_date(params)
    print(
        f"[{datetime.now():%H:%M:%S}] Vérification du drift" + (f" depuis {since}" if since else "")
    )
    drift = drift_report.drift_report(params, since=since)
    if drift is None:
        return {"action": "attente : pas assez de prédictions récentes"}
    if not drift["drift_detecte"]:
        print(f"Pas de drift ({drift['part_colonnes_en_drift']:.0%} des colonnes) : rien à faire.")
        return {"action": "rien : pas de drift"}

    print(f"DRIFT ({drift['part_colonnes_en_drift']:.0%} des colonnes) : réentraînement.")
    log = prediction_log.log_path(params)
    # À annoter : TOUT ce qui a été reçu depuis le dernier réentraînement (plafonné) ;
    # nouvelle référence d'Evidently : les plus récents, comme la fenêtre du rapport de drift.
    received = [r["text"] for r in prediction_log.read_last(log, cfg["max_texts"], since)]
    window_texts = received[-params["monitoring"]["current_window"] :]
    annotated = annotate(received, load_tweets(params, cfg["annotation_file"]))
    print(f"{len(annotated)} textes annotés sur {len(received)} reçus.")
    if len(annotated) < cfg["min_annotated"]:
        print(f"Il en faut au moins {cfg['min_annotated']} : pas de réentraînement.")
        return {"action": "attente : pas assez de textes annotés"}

    setup_mlflow(params)
    client = MlflowClient()
    tests = test_sets(params)
    prod_version, prod_scores = evaluate_production(params, client, tests)
    print(f"Production actuelle (v{prod_version}) : {prod_scores}")

    mix = training_mix(params, kind, annotated)
    print(f"Entraînement « {kind} » sur {len(mix)} textes ({len(annotated)} nouveaux)...")
    run_id, scores = retrain(params, kind, mix, tests, window_texts, drift)

    version = register_run(client, name, run_id)
    client.set_registered_model_alias(name, params["registry"]["staging_alias"], version.version)
    promoted, reason = should_promote(scores, prod_scores, cfg)
    if promoted:
        set_production(client, name, version.version, params["registry"])
    print(("PROMU" if promoted else "NON PROMU") + f" (v{version.version}) : {reason}")

    report = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "modele": kind,
        "drift": {
            k: drift[k] for k in ("part_colonnes_en_drift", "colonnes_en_drift", "reference")
        },
        "textes_recus": len(received),
        "textes_annotes": len(annotated),
        "textes_entrainement": len(mix),
        "candidat": {"version": int(version.version), "run_id": run_id, "f1": scores},
        "production_avant": None
        if prod_version is None
        else {"version": int(prod_version), "f1": prod_scores},
        "promu": promoted,
        "raison": reason,
        "api_redemarree": False,
    }
    if promoted and cfg["restart_api"]:
        print("Redémarrage de l'API sur la nouvelle version...")
        report["api_redemarree"] = restart_api(params, version.version)
    Path(cfg["report"]).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    pushgateway.push(
        params,
        "retrain",
        {
            "retrain_promoted": ("1 si le dernier candidat a été promu", int(promoted)),
            "retrain_candidate_version": ("Version du dernier candidat", int(version.version)),
            "retrain_candidate_f1_new": ("F1 du candidat, nouvelles données", scores[NEW]),
            "retrain_candidate_f1_allocine": ("F1 du candidat, avis Allociné", scores[ALLOCINE]),
            "retrain_production_f1_new": (
                "F1 de l'ancienne production, nouvelles données",
                prod_scores[NEW] if prod_scores else 0.0,
            ),
            "retrain_timestamp_seconds": ("Date du dernier réentraînement", time.time()),
        },
    )
    return {"action": "réentraînement", **report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["transformer", "baseline"], help="modèle à réentraîner")
    parser.add_argument("--watch", action="store_true", help="vérifier en boucle (Ctrl+C : stop)")
    args = parser.parse_args()

    params = load_params()
    kind = args.model or params["retrain"]["model"]
    if not args.watch:
        check_once(params, kind)
        return
    minutes = params["retrain"]["check_interval_minutes"]
    print(f"Mode automatique : vérification toutes les {minutes} min (Ctrl+C pour arrêter).")
    while True:
        check_once(params, kind)
        time.sleep(minutes * 60)


if __name__ == "__main__":
    main()
