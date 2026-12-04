"""Pipeline - étape register : Model Registry MLflow (versions, alias staging et production).

Usage :
  python -m src.models.register                 enregistre les modèles du pipeline, met le
                                                meilleur en staging et le promeut en production
                                                s'il bat la production actuelle (sur le test)
  python -m src.models.register add-run ID...   même chose pour d'anciens runs MLflow
  python -m src.models.register promote N       met la version N en production (décision humaine)
  python -m src.models.register rollback        remet en production la version précédente
  python -m src.models.register status          affiche staging et production

L'API chargera toujours « models:/<nom>@production » : changer de modèle ou revenir en
arrière se fait ici, sans toucher au code de l'API.
"""

import argparse
import json
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from src.config import load_params, setup_mlflow
from src.models.metrics import load_run_info

PREVIOUS_TAG = "previous_production"  # tag du modèle enregistré : version à restaurer


def should_promote(candidate: float, production: float | None, min_improvement: float) -> bool:
    """Le candidat remplace la production s'il n'y en a pas, ou s'il la bat assez nettement."""
    return production is None or candidate > production + min_improvement


def score(version: ModelVersion, metric: str) -> float:
    """Score de test d'une version, recopié dans ses tags lors de l'enregistrement."""
    return float(version.tags[f"test_{metric}"])


def choose_candidate(versions: list[ModelVersion], metric: str) -> ModelVersion:
    """Le meilleur modèle (score de test) parmi ceux qu'on vient d'enregistrer."""
    return max(versions, key=lambda v: score(v, metric))


def get_alias(client: MlflowClient, name: str, alias: str) -> ModelVersion | None:
    """Version qui porte l'alias, ou None (registre vide, alias pas encore posé)."""
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def register_run(client: MlflowClient, name: str, run_id: str) -> ModelVersion:
    """Enregistre le modèle d'un run comme nouvelle version (ou renvoie celle qui existe)."""
    for version in client.search_model_versions(f"name = '{name}'"):
        if version.tags.get("run_id") == run_id:  # déjà enregistré : on ne crée pas de doublon
            return version

    run = client.get_run(run_id)
    models = [
        m
        for m in mlflow.search_logged_models(
            experiment_ids=[run.info.experiment_id], output_format="list"
        )
        if m.source_run_id == run_id
    ]
    if not models:
        raise ValueError(f"Le run {run_id} n'a pas de modèle enregistré dans MLflow.")
    if "test_f1" not in run.data.metrics:
        raise ValueError(f"Le run {run_id} n'a pas de score de test : lancer l'évaluation.")

    # Tout ce qui sert à décider est recopié sur la version (visible dans l'interface)
    tags = {
        "run_id": run_id,
        "model_type": run.info.run_name,
        **{k: str(round(v, 4)) for k, v in run.data.metrics.items() if k.startswith("test_")},
        "val_f1": str(round(run.data.metrics.get("f1", float("nan")), 4)),
    }
    version = mlflow.register_model(models[0].model_uri, name, tags=tags)
    return client.get_model_version(name, version.version)


def set_production(client: MlflowClient, name: str, version: str, cfg: dict) -> None:
    """Met une version en production en notant l'ancienne, pour pouvoir revenir en arrière."""
    current = get_alias(client, name, cfg["production_alias"])
    if current is not None and current.version != str(version):
        client.set_registered_model_tag(name, PREVIOUS_TAG, current.version)
    client.set_registered_model_alias(name, cfg["production_alias"], version)


def rollback(client: MlflowClient, name: str, cfg: dict) -> str:
    """Remet en production la version précédente ; renvoie le numéro restauré."""
    previous = client.get_registered_model(name).tags.get(PREVIOUS_TAG)
    if previous is None:
        raise ValueError("Aucune version précédente : rien à restaurer.")
    set_production(client, name, previous, cfg)  # l'actuelle devient la « précédente »
    return previous


def register_and_promote(client: MlflowClient, name: str, run_ids: list[str], cfg: dict) -> bool:
    """Enregistre les runs, met le meilleur en staging, le promeut s'il bat la production."""
    metric = cfg["selection_metric"]
    versions = [register_run(client, name, run_id) for run_id in run_ids]
    candidate = choose_candidate(versions, metric)
    client.set_registered_model_alias(name, cfg["staging_alias"], candidate.version)

    production = get_alias(client, name, cfg["production_alias"])
    prod_score = None if production is None else score(production, metric)
    promote = should_promote(score(candidate, metric), prod_score, cfg["min_improvement"])
    if promote and (production is None or production.version != candidate.version):
        set_production(client, name, candidate.version, cfg)
    return promote


def describe(version: ModelVersion | None, metric: str) -> dict | None:
    """Résumé lisible d'une version (None si l'alias n'est pas posé)."""
    if version is None:
        return None
    return {
        "version": int(version.version),
        "model_type": version.tags.get("model_type"),
        f"test_{metric}": score(version, metric),
        "run_id": version.tags.get("run_id"),
    }


def status(client: MlflowClient, name: str, cfg: dict) -> dict:
    """État du registre : qui est en staging, qui est en production, que restaurer."""
    metric = cfg["selection_metric"]
    previous = client.get_registered_model(name).tags.get(PREVIOUS_TAG)
    return {
        "model_name": name,
        "versions": len(client.search_model_versions(f"name = '{name}'")),
        cfg["staging_alias"]: describe(get_alias(client, name, cfg["staging_alias"]), metric),
        cfg["production_alias"]: describe(get_alias(client, name, cfg["production_alias"]), metric),
        "rollback_vers": None if previous is None else int(previous),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Model Registry MLflow")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("status")
    sub.add_parser("rollback")
    sub.add_parser("promote").add_argument("version")
    sub.add_parser("add-run").add_argument("run_ids", nargs="+")
    args = parser.parse_args()

    params = load_params()
    cfg, name = params["registry"], params["mlflow"]["registered_model_name"]
    setup_mlflow(params)
    client = MlflowClient()

    if args.command == "promote":
        set_production(client, name, args.version, cfg)
    elif args.command == "rollback":
        print(f"Version {rollback(client, name, cfg)} remise en production.")
    elif args.command == "add-run":
        register_and_promote(client, name, args.run_ids, cfg)
    elif args.command is None:  # étape DVC : les modèles produits par le pipeline
        outputs = params["outputs"]
        run_ids = [load_run_info(outputs[k])["run_id"] for k in ("baseline_run", "transformer_run")]
        promoted = register_and_promote(client, name, run_ids, cfg)
        print("Candidat promu en production." if promoted else "La production reste en place.")

    report = status(client, name, cfg)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.command is None:  # seule l'étape DVC écrit le rapport suivi par Git
        path = Path(params["outputs"]["registry_report"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
