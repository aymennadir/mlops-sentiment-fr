"""Simule des utilisateurs : envoie de vrais textes à l'API, comme en production.

    python -m src.monitoring.simulate_traffic normal          # avis Allociné (jeu de test)
    python -m src.monitoring.simulate_traffic drift           # tweets français : autre distribution
    python -m src.monitoring.simulate_traffic drift --n 200

Sert à remplir le tableau de bord Grafana et le journal des prédictions analysé par
Evidently. Comme les vraies étiquettes sont connues ici, on mesure aussi la précision :
c'est ce qu'on ne peut PAS faire en vraie production, d'où l'intérêt du drift.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_params


def api_url(params: dict[str, Any]) -> str:
    """Adresse de l'API : variable API_URL, sinon monitoring.api_url."""
    return os.environ.get("API_URL", params["monitoring"]["api_url"]).rstrip("/")


def normal_texts(params: dict[str, Any], n: int, seed: int) -> pd.DataFrame:
    """Avis Allociné du jeu de test, jamais vus à l'entraînement : le trafic « normal »."""
    data = params["data"]
    test = pd.read_parquet(Path(data["processed_dir"]) / "test.parquet")
    sample = test.sample(min(n, len(test)), random_state=seed)
    return pd.DataFrame(
        {
            "text": sample[data["text_column"]],
            "expected": sample[data["label_column"]].map(params["labels"]),
        }
    )


def drift_texts(params: dict[str, Any], n: int, seed: int) -> pd.DataFrame:
    """Tweets français : courts, avec #, @ et liens.

    Les tweets neutres n'ont pas de bonne réponse (le modèle ne connaît que positif et
    négatif) : ils comptent pour le drift, pas pour la précision."""
    from huggingface_hub import hf_hub_download  # installé avec datasets (groupe train)

    cfg = params["monitoring"]
    path = hf_hub_download(cfg["drift_dataset"], cfg["drift_dataset_file"], repo_type="dataset")
    tweets = pd.read_json(path, lines=True)
    sample = tweets.sample(min(n, len(tweets)), random_state=seed)
    return pd.DataFrame(
        {"text": sample["text"], "expected": sample["label"].map(cfg["drift_labels"])}
    )


def predict(url: str, text: str) -> dict[str, Any]:
    """Un appel POST /predict (bibliothèque standard : pas de dépendance en plus)."""
    request = urllib.request.Request(
        f"{url}/predict",
        data=json.dumps({"text": text}).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def simulate(texts: pd.DataFrame, url: str) -> dict[str, Any]:
    """Envoie les textes un par un ; renvoie précision, confiance et latence moyennes."""
    results, errors = [], 0
    for i, row in enumerate(texts.itertuples(), start=1):
        try:
            results.append((predict(url, row.text), row.expected))
        except OSError as exc:  # texte refusé (422) ou API indisponible : on continue
            errors += 1
            if errors == 1:
                print(f"  erreur : {exc}")
        if i % 50 == 0 or i == len(texts):
            print(f"  {i}/{len(texts)} envoyés")

    labelled = [(r["label"], e) for r, e in results if isinstance(e, str)]
    n = len(results) or 1
    return {
        "envoyes": len(texts),
        "erreurs": errors,
        "precision": sum(p == e for p, e in labelled) / len(labelled) if labelled else None,
        "nb_avec_reponse": len(labelled),
        "confiance_moyenne": sum(r["score"] for r, _ in results) / n,
        "part_positifs": sum(r["label"] == "positif" for r, _ in results) / n,
        "latence_moyenne_ms": sum(r["latency_ms"] for r, _ in results) / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=["normal", "drift"], help="type de trafic")
    parser.add_argument("--n", type=int, help="nombre de textes à envoyer")
    parser.add_argument("--seed", type=int, help="graine du tirage (par défaut : seed)")
    args = parser.parse_args()

    params = load_params()
    cfg, seed = params["monitoring"], args.seed if args.seed is not None else params["seed"]
    if args.kind == "normal":
        texts = normal_texts(params, args.n or cfg["normal_size"], seed)
    else:
        texts = drift_texts(params, args.n or cfg["drift_size"], seed)

    url = api_url(params)
    print(f"Envoi de {len(texts)} textes « {args.kind} » à {url}/predict ...")
    start = time.perf_counter()
    stats = simulate(texts, url)
    print(f"Terminé en {time.perf_counter() - start:.0f} s.")
    if stats["precision"] is not None:
        print(
            f"  précision            : {stats['precision']:.1%} ({stats['nb_avec_reponse']} textes)"
        )
    print(f"  confiance moyenne    : {stats['confiance_moyenne']:.3f}")
    print(f"  part de « positif »  : {stats['part_positifs']:.1%}")
    print(f"  latence moyenne      : {stats['latence_moyenne_ms']:.0f} ms")
    if stats["erreurs"]:
        print(f"  erreurs              : {stats['erreurs']}")


if __name__ == "__main__":
    main()
