"""Étape 9 : drift détecté -> annotation -> réentraînement -> évaluation -> registre -> API.

    python -m src.monitoring.retrain_on_drift                    # une vérification
    python -m src.monitoring.retrain_on_drift --model baseline   # démo rapide (~2 min)
    python -m src.monitoring.retrain_on_drift --watch            # mode automatique (boucle)
    python -m src.monitoring.retrain_on_drift --force            # sans drift : cas difficiles

1. Evidently compare les prédictions reçues depuis le dernier réentraînement à la référence.
2. Pas de drift : rien à faire. Drift : les textes reçus sont « annotés » (ici simulé avec
   les étiquettes du jeu de tweets ; en entreprise, ce serait une équipe d'annotation).
3. Un nouveau modèle est entraîné sur avis Allociné + textes annotés (ceux de ce
   réentraînement et des précédents) + cas difficiles (négations, ironie...).
4. Il est évalué sur TROIS tests : les avis Allociné, des tweets jamais vus et les tests de
   comportement (phrases piégeuses jamais vues, src/models/behavior.py).
5. Il entre au registre en staging, et ne passe en production que s'il progresse sur
   l'objectif (les nouvelles données ; les cas difficiles avec --force) SANS régresser sur
   les autres tests.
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
from src.models import behavior
from src.models.metrics import compute_metrics, confusion_figure
from src.models.register import get_alias, register_run, set_production
from src.monitoring import drift_report, prediction_log, pushgateway
from src.monitoring.simulate_traffic import api_url

ALLOCINE, NEW = "allocine", "nouvelles_donnees"  # les deux jeux de test (F1)
BEHAVIOR = "comportement"  # tests de comportement (taux de cas difficiles réussis)
HARD = "cas_difficiles"  # source des exemples difficiles dans le mélange d'entraînement
NEW_DATA_ARTIFACT = "data/nouvelles_donnees.parquet"  # textes annotés, rangés avec le modèle
TEST_NAMES = {
    ALLOCINE: "les avis Allociné (F1)",
    NEW: "les nouvelles données (F1)",
    BEHAVIOR: "les cas difficiles (réussite)",
}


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


def previous_annotations(params: dict[str, Any], run_id: str | None) -> pd.DataFrame:
    """Textes annotés lors des réentraînements précédents (rangés avec le modèle en production).

    Sans eux, chaque réentraînement n'apprendrait que les textes reçus depuis le dernier :
    le modèle « oublierait » les tweets appris la fois d'avant."""
    from mlflow.exceptions import MlflowException

    empty = pd.DataFrame({"text": pd.Series(dtype=str), "label": pd.Series(dtype=str)})
    if run_id is None:
        return empty
    try:
        path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=NEW_DATA_ARTIFACT)
    except (MlflowException, OSError):  # modèle du pipeline DVC : pas de textes annotés
        return empty
    data = pd.read_parquet(path)
    return pd.DataFrame({"text": data["review"], "label": data["label"].map(params["labels"])})


def merge_annotations(previous: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Anciennes + nouvelles annotations, sans doublon (la plus récente l'emporte)."""
    merged = pd.concat([previous, new], ignore_index=True)
    return merged.drop_duplicates("text", keep="last").reset_index(drop=True)


# --- 3. Données d'entraînement et de test ------------------------------------------------


def label_ids(names: pd.Series, labels: dict[int, str]) -> pd.Series:
    """positif/negatif -> 1/0, selon la section labels de params.yaml."""
    return names.map({name: i for i, name in labels.items()}).astype(int)


def training_mix(
    params: dict[str, Any],
    kind: str,
    annotated: pd.DataFrame,
    hard: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Avis Allociné d'origine (même échantillon qu'au premier entraînement) + textes annotés
    + exemples difficiles (`hard` : colonnes review, label, déjà répétés, voir behavior).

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
    parts = [allocine, new] + (
        [] if hard is None else [hard[["review", "label"]].assign(source=HARD)]
    )
    mix = pd.concat(parts, ignore_index=True)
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
    candidate: dict[str, float],
    production: dict[str, float] | None,
    cfg: dict[str, Any],
    target: str = NEW,
) -> tuple[bool, str]:
    """Règle de promotion (scores par test : F1, ou taux de réussite des cas difficiles).

    Le candidat doit progresser de plus de min_gain sur l'objectif (`target` : les nouvelles
    données après un drift, les cas difficiles avec --force) ET ne perdre sur aucun autre
    test plus que sa tolérance (max_regression)."""
    if production is None:
        return True, "aucun modèle en production"
    gain = candidate[target] - production[target]
    if gain <= cfg["min_gain"]:
        return False, f"pas meilleur sur {TEST_NAMES[target]} ({gain:+.3f})"
    for name, tolerance in cfg["max_regression"].items():
        if name == target or name not in candidate or name not in production:
            continue
        drop = production[name] - candidate[name]
        if drop > tolerance:
            return False, (
                f"régresse sur {TEST_NAMES[name]} ({-drop:+.3f}, baisse tolérée {tolerance:.3f})"
            )
    return True, f"meilleur sur {TEST_NAMES[target]} ({gain:+.3f}) sans régresser ailleurs"


def evaluate_production(
    params: dict[str, Any],
    client: MlflowClient,
    tests: dict[str, pd.DataFrame],
    cases: pd.DataFrame,
) -> tuple[Any, dict[str, float] | None]:
    """Le modèle en production (version du registre ou None) et ses scores sur les trois tests.

    Sur Allociné : le score déjà calculé à l'étape 5 (tag test_f1). Sur les nouvelles
    données et les cas difficiles : on les calcule maintenant, en rechargeant le modèle
    comme le fait l'API."""
    from src.models.evaluate import to_label_ids

    name = params["mlflow"]["registered_model_name"]
    version = get_alias(client, name, params["registry"]["production_alias"])
    if version is None:
        return None, None
    model = mlflow.pyfunc.load_model(f"models:/{name}/{version.version}")

    def predict(texts: list[str]) -> list[int]:
        return to_label_ids(model.predict(texts), params["labels"])

    new_f1 = compute_metrics(tests[NEW]["label"], predict(tests[NEW]["review"].tolist()))["f1"]
    hard = behavior.evaluate(predict, cases, params["labels"])
    behavior.print_result(hard, f"Production v{version.version}, cas difficiles")
    client.set_model_version_tag(name, version.version, "test_f1_nouvelles", str(round(new_f1, 4)))
    client.set_model_version_tag(
        name, version.version, "test_comportement", str(round(hard["taux_reussite"], 4))
    )
    scores = {
        ALLOCINE: float(version.tags["test_f1"]),
        NEW: new_f1,
        BEHAVIOR: hard["taux_reussite"],
    }
    return version, scores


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
    cases: pd.DataFrame,
    window_texts: list[str],
    drift: dict[str, Any],
    trigger: str,
) -> tuple[str, dict[str, float]]:
    """Entraîne, évalue et enregistre le candidat dans MLflow ; renvoie (run_id, score par test)."""
    setup_mlflow(params)
    run_name = "baseline" if kind == "baseline" else "camembert"  # = model_type pour l'API
    tags = {"declencheur": trigger, "part_colonnes_en_drift": str(drift["part_colonnes_en_drift"])}
    with mlflow.start_run(run_name=run_name, tags=tags) as run:
        counts = mix["source"].value_counts()
        mlflow.log_params(
            params["baseline" if kind == "baseline" else "transformer"]
            | {f"n_{source}": int(counts.get(source, 0)) for source in (ALLOCINE, NEW, HARD)}
            | {"cas_difficiles_repetes": params["cas_difficiles"]["train_repeat"]}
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

        hard = behavior.evaluate(predict, cases, params["labels"])
        behavior.print_result(hard, "Candidat, cas difficiles")
        scores[BEHAVIOR] = hard["taux_reussite"]
        mlflow.log_metric(f"test_{BEHAVIOR}", hard["taux_reussite"])
        mlflow.log_metrics(
            {f"test_{BEHAVIOR}_{cat}": rate for cat, rate in hard["par_categorie"].items()}
        )
        mlflow.log_dict(hard, f"{BEHAVIOR}/resultat.json")  # dont la liste des phrases ratées

        # Une référence de plus pour Evidently (à côté des avis d'entraînement) : les textes
        # récents, avec les réponses du nouveau modèle (ce qu'il sait maintenant traiter).
        names = pd.Series(predict(window_texts)).map(params["labels"])
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "reference.parquet"
            pd.DataFrame({"text": window_texts, "label": names}).to_parquet(reference)
            mlflow.log_artifact(str(reference), artifact_path="reference")
            # Textes annotés (relus au prochain réentraînement) et cas difficiles : traçabilité
            new_data = Path(tmp) / Path(NEW_DATA_ARTIFACT).name
            mix[mix["source"] == NEW].to_parquet(new_data)
            mlflow.log_artifact(str(new_data), artifact_path=str(Path(NEW_DATA_ARTIFACT).parent))
        mlflow.log_artifact(params["cas_difficiles"]["train_file"], artifact_path="data")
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


def check_once(params: dict[str, Any], kind: str, force: bool = False) -> dict[str, Any]:
    """Une vérification complète ; renvoie ce qui a été fait.

    Avec `force`, on réentraîne même sans drift (par exemple après avoir ajouté des cas
    difficiles) : l'objectif devient alors les tests de comportement."""
    cfg, name = params["retrain"], params["mlflow"]["registered_model_name"]
    since = last_retrain_date(params)
    print(
        f"[{datetime.now():%H:%M:%S}] Vérification du drift" + (f" depuis {since}" if since else "")
    )
    drift = drift_report.drift_report(params, since=since)
    if not force:
        if drift is None:
            return {"action": "attente : pas assez de prédictions récentes"}
        if not drift["drift_detecte"]:
            share = drift["part_colonnes_en_drift"]
            print(f"Pas de drift ({share:.0%} des colonnes) : rien à faire.")
            return {"action": "rien : pas de drift"}
        print(f"DRIFT ({drift['part_colonnes_en_drift']:.0%} des colonnes) : réentraînement.")
    else:
        print("Réentraînement forcé (--force) : objectif = les cas difficiles.")
        if drift is None:  # trop peu de prédictions récentes pour un rapport de drift
            drift = {"part_colonnes_en_drift": None, "colonnes_en_drift": [], "reference": None}
    trigger, target = ("manuel", BEHAVIOR) if force else ("drift", NEW)

    log = prediction_log.log_path(params)
    # À annoter : TOUT ce qui a été reçu depuis le dernier réentraînement (plafonné).
    received = [r["text"] for r in prediction_log.read_last(log, cfg["max_texts"], since)]
    fresh = annotate(received, load_tweets(params, cfg["annotation_file"]))
    print(f"{len(fresh)} textes annotés sur {len(received)} reçus.")
    if not force and len(fresh) < cfg["min_annotated"]:
        print(f"Il en faut au moins {cfg['min_annotated']} : pas de réentraînement.")
        return {"action": "attente : pas assez de textes annotés"}

    setup_mlflow(params)
    client = MlflowClient()
    tests = test_sets(params)
    hard_cfg = params["cas_difficiles"]
    cases = behavior.load_cases(hard_cfg["test_file"])
    prod, prod_scores = evaluate_production(params, client, tests, cases)
    gc.collect()  # libère la mémoire du modèle en production avant l'entraînement
    prod_version = None if prod is None else prod.version
    print(f"Production actuelle (v{prod_version}) : {prod_scores}")

    # Annotations des réentraînements précédents + nouvelles ; exemples difficiles répétés
    previous = previous_annotations(params, None if prod is None else prod.tags.get("run_id"))
    annotated = merge_annotations(previous, fresh)
    hard = behavior.as_training_data(
        behavior.load_cases(hard_cfg["train_file"]), params["labels"], hard_cfg["train_repeat"]
    )
    mix = training_mix(params, kind, annotated, hard)
    print(
        f"Entraînement « {kind} » sur {len(mix)} textes : {len(annotated)} annotés "
        f"({len(fresh)} nouveaux, {len(previous)} déjà appris), {len(hard)} cas difficiles..."
    )
    # Nouvelle référence d'Evidently : les textes les plus récents (comme la fenêtre du
    # rapport de drift) ; s'il y en a trop peu (--force), les textes annotés.
    window = params["monitoring"]["current_window"]
    if len(received) >= params["monitoring"]["min_current"]:
        window_texts = received[-window:]
    else:
        window_texts = annotated["text"].tolist()[-window:]
    run_id, scores = retrain(params, kind, mix, tests, cases, window_texts, drift, trigger)

    version = register_run(client, name, run_id)
    client.set_registered_model_alias(name, params["registry"]["staging_alias"], version.version)
    promoted, reason = should_promote(scores, prod_scores, cfg, target)
    if promoted:
        set_production(client, name, version.version, params["registry"])
    print(("PROMU" if promoted else "NON PROMU") + f" (v{version.version}) : {reason}")

    def scores_of(values: dict[str, float]) -> dict[str, Any]:
        return {"f1": {k: values[k] for k in (ALLOCINE, NEW)}, BEHAVIOR: values[BEHAVIOR]}

    report = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "modele": kind,
        "declencheur": trigger,
        "objectif": target,
        "drift": {
            k: drift[k] for k in ("part_colonnes_en_drift", "colonnes_en_drift", "reference")
        },
        "textes_recus": len(received),
        "textes_annotes": len(annotated),
        "textes_annotes_nouveaux": len(fresh),
        "cas_difficiles_entrainement": len(hard),
        "textes_entrainement": len(mix),
        "candidat": {"version": int(version.version), "run_id": run_id, **scores_of(scores)},
        "production_avant": None
        if prod_scores is None
        else {"version": int(prod_version), **scores_of(prod_scores)},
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
            "retrain_candidate_behavior": (
                "Part des cas difficiles réussis par le candidat",
                scores[BEHAVIOR],
            ),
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
    parser.add_argument(
        "--force", action="store_true", help="réentraîner sans drift (objectif : cas difficiles)"
    )
    args = parser.parse_args()
    if args.force and args.watch:
        parser.error("--force et --watch ne vont pas ensemble")

    params = load_params()
    kind = args.model or params["retrain"]["model"]
    if not args.watch:
        check_once(params, kind, force=args.force)
        return
    minutes = params["retrain"]["check_interval_minutes"]
    print(f"Mode automatique : vérification toutes les {minutes} min (Ctrl+C pour arrêter).")
    while True:
        check_once(params, kind)
        time.sleep(minutes * 60)


if __name__ == "__main__":
    main()
