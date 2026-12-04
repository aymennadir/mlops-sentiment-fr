"""Tests du Model Registry : règles de promotion (rapides) et scénario complet (lent)."""

from types import SimpleNamespace

import mlflow
import pytest
from mlflow import MlflowClient

from src.models.register import (
    choose_candidate,
    register_and_promote,
    rollback,
    should_promote,
    status,
)

CFG = {
    "selection_metric": "f1",
    "staging_alias": "staging",
    "production_alias": "production",
    "min_improvement": 0.0,
}


def test_promote_when_no_production():
    assert should_promote(0.80, None, 0.0)


def test_promote_only_if_strictly_better():
    assert should_promote(0.93, 0.92, 0.0)
    assert not should_promote(0.92, 0.92, 0.0)  # égalité : on garde la production
    assert not should_promote(0.91, 0.92, 0.0)


def test_min_improvement_is_respected():
    assert not should_promote(0.925, 0.92, 0.01)  # +0,005 ne suffit pas
    assert should_promote(0.935, 0.92, 0.01)


def test_choose_candidate_takes_best_test_score():
    versions = [
        SimpleNamespace(version="1", tags={"test_f1": "0.90"}),
        SimpleNamespace(version="2", tags={"test_f1": "0.95"}),
    ]
    assert choose_candidate(versions, "f1").version == "2"


class ConstantModel(mlflow.pyfunc.PythonModel):
    """Modèle minuscule : suffit pour tester le registre."""

    def predict(self, context, model_input: list[str], params=None) -> list[int]:
        return [1] * len(model_input)


def _logged_run(name: str, test_f1: float) -> str:
    """Un run avec un modèle et un score de test, comme après train + evaluate."""
    with mlflow.start_run(run_name=name) as run:
        mlflow.pyfunc.log_model(name="model", python_model=ConstantModel(), pip_requirements=[])
        mlflow.log_metric("test_f1", test_f1)
    return run.info.run_id


@pytest.mark.slow
def test_full_registry_scenario(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    try:
        exp = mlflow.create_experiment("test", artifact_location=(tmp_path / "art").as_uri())
        mlflow.set_experiment(experiment_id=exp)
        client, name = MlflowClient(), "modele-test"

        # 1. Premier entraînement : le meilleur des deux va en staging ET en production
        old_a, old_b = _logged_run("baseline", 0.90), _logged_run("camembert", 0.95)
        assert register_and_promote(client, name, [old_a, old_b], CFG)
        report = status(client, name, CFG)
        assert report["production"]["run_id"] == old_b
        assert report["staging"]["run_id"] == old_b

        # 2. Nouvel entraînement moins bon : staging change, production reste
        worse = _logged_run("camembert", 0.93)
        assert not register_and_promote(client, name, [worse], CFG)
        report = status(client, name, CFG)
        assert report["staging"]["run_id"] == worse
        assert report["production"]["run_id"] == old_b

        # 3. Ré-enregistrer le même run ne crée pas de doublon
        register_and_promote(client, name, [worse], CFG)
        assert report["versions"] == status(client, name, CFG)["versions"] == 3

        # 4. Nouvel entraînement meilleur : promu ; puis rollback vers l'ancien
        better = _logged_run("camembert", 0.97)
        assert register_and_promote(client, name, [better], CFG)
        report = status(client, name, CFG)
        assert report["production"]["run_id"] == better
        assert report["rollback_vers"] == 2  # la version de old_b
        rollback(client, name, CFG)
        report = status(client, name, CFG)
        assert report["production"]["run_id"] == old_b
        assert report["rollback_vers"] == 4  # on peut annuler le rollback
    finally:
        mlflow.set_tracking_uri(None)
