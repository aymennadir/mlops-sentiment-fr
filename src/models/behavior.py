"""Tests de comportement : le modèle sait-il classer les phrases piégeuses ?

    python -m src.models.behavior               # le modèle en production
    python -m src.models.behavior --version 6   # une version précise du registre

Le F1 sur 4 000 avis Allociné ne dit pas COMMENT le modèle se trompe. Ces tests vérifient
des cas précis, rangés par catégorie (data/cas_difficiles/test.yaml) : négations
(« pas mauvais »), ironie (« Bravo, deux heures perdues »), contrastes (« beau, mais
ennuyeux »), expressions toutes faites, style familier.

Ils servent de garde-fou au réentraînement : un candidat ne passe pas en production s'il
réussit moins de cas que le modèle actuel (voir retrain_on_drift.should_promote).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.config import load_params


def load_cases(path: str | Path) -> pd.DataFrame:
    """Phrases d'un fichier YAML (catégorie -> étiquette -> phrases).

    Colonnes : texte, etiquette, categorie."""
    content = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rows = [
        {"texte": str(text).strip(), "etiquette": label, "categorie": category}
        for category, by_label in content.items()
        for label, texts in by_label.items()
        for text in texts
    ]
    return pd.DataFrame(rows, columns=["texte", "etiquette", "categorie"])


def as_training_data(cases: pd.DataFrame, labels: dict[int, str], repeat: int) -> pd.DataFrame:
    """Les cas d'entraînement au format du mélange : review, label (0/1), répétés `repeat` fois.

    Ils sont peu nombreux face aux milliers d'avis : les répéter leur donne plus de poids."""
    ids = {name: i for i, name in labels.items()}
    data = pd.DataFrame({"review": cases["texte"], "label": cases["etiquette"].map(ids)})
    if data["label"].isna().any():
        unknown = sorted(set(cases["etiquette"]) - set(ids))
        raise ValueError(f"Étiquettes inconnues dans les cas difficiles : {unknown}")
    return pd.concat([data.astype({"label": int})] * repeat, ignore_index=True)


def evaluate(
    predict: Callable[[list[str]], Sequence[int]], cases: pd.DataFrame, labels: dict[int, str]
) -> dict[str, Any]:
    """Taux de réussite global et par catégorie, et la liste des phrases ratées.

    `predict` prend des textes et renvoie les classes 0/1, comme pendant l'entraînement."""
    predicted = pd.Series(list(predict(cases["texte"].tolist())), index=cases.index).map(labels)
    ok = predicted == cases["etiquette"]
    failures = cases.loc[~ok, ["categorie", "texte", "etiquette"]].assign(predit=predicted[~ok])
    return {
        "taux_reussite": float(ok.mean()),
        "reussis": int(ok.sum()),
        "total": len(cases),
        "par_categorie": {
            cat: float(v) for cat, v in ok.groupby(cases["categorie"]).mean().items()
        },
        "echecs": failures.to_dict("records"),
    }


def print_result(result: dict[str, Any], title: str) -> None:
    """Affiche le résultat de façon lisible dans le terminal."""
    print(
        f"\n{title} : {result['reussis']}/{result['total']} cas réussis "
        f"({result['taux_reussite']:.0%})"
    )
    for category, rate in result["par_categorie"].items():
        print(f"  {category:12} {rate:5.0%}")
    if result["echecs"]:
        print("Ratés :")
        for case in result["echecs"]:
            print(
                f"  [{case['categorie']}] attendu {case['etiquette']}, prédit {case['predit']} "
                f": {case['texte']}"
            )


def main() -> None:
    import mlflow
    from mlflow import MlflowClient

    from src.config import setup_mlflow
    from src.models.evaluate import to_label_ids
    from src.models.register import get_alias

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", help="version du registre (par défaut : la production)")
    args = parser.parse_args()

    params = load_params()
    cfg, name = params["cas_difficiles"], params["mlflow"]["registered_model_name"]
    setup_mlflow(params)
    client = MlflowClient()
    if args.version is None:
        prod = get_alias(client, name, params["registry"]["production_alias"])
        if prod is None:
            raise SystemExit("Aucun modèle en production.")
        version = prod.version
    else:
        version = args.version
    print(f"Chargement de {name} v{version}...")
    model = mlflow.pyfunc.load_model(f"models:/{name}/{version}")
    result = evaluate(
        lambda texts: to_label_ids(model.predict(texts), params["labels"]),
        load_cases(cfg["test_file"]),
        params["labels"],
    )
    print_result(result, f"v{version}")
    # Recopié sur la version : visible dans l'interface MLflow, à côté du F1
    client.set_model_version_tag(
        name, version, "test_comportement", str(round(result["taux_reussite"], 4))
    )
    path = Path(cfg["report"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": int(version), **result}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
