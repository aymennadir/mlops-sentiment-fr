# Plateforme MLOps : classification de sentiment d'avis français

Classification d'avis de films français (Allociné) en **positif / négatif** avec un
Transformer fine-tuné (CamemBERT), déployé en API, surveillé en production et
réentraîné automatiquement en cas de *data drift*.

> 🚧 Projet en cours de construction : ce README sera complété (architecture Mermaid,
> démo, résultats) à la dernière étape.

## Stack

| Brique | Outil |
|---|---|
| Environnement | Python 3.11, [uv](https://docs.astral.sh/uv/) |
| Données | Hugging Face Datasets (Allociné), DVC |
| Modèles | TF-IDF + régression logistique (baseline), `camembert-base` |
| Expériences & registre | MLflow (tracking + Model Registry) |
| Optimisation | Optuna |
| API | FastAPI, Pydantic, Uvicorn |
| Conteneurs | Docker, docker-compose |
| Monitoring | Prometheus, Grafana, Evidently AI |
| CI/CD | GitHub Actions (ruff, pytest, build Docker) |

## Structure du dépôt

```
.
├── data/                # géré par DVC (jamais commité dans Git)
├── src/
│   ├── data/            # téléchargement, nettoyage, split
│   ├── models/          # baseline, Transformer, évaluation, registre
│   ├── api/             # FastAPI
│   └── monitoring/      # drift (Evidently), simulation de drift
├── tests/
├── monitoring/          # configuration Prometheus / Grafana
├── dvc.yaml             # pipeline : prepare, train_baseline, train_transformer, evaluate
├── params.yaml          # tous les paramètres du projet
├── Makefile
└── README.md
```

## Installation rapide

Prérequis : `uv`, Git, Docker (et `make` si possible).

```bash
uv python install 3.11
uv sync                 # crée .venv et installe les dépendances (lockfile uv.lock)
uv run dvc pull         # récupère les données depuis le remote DVC (si déjà poussées)
```

Les commandes `make` disponibles sont listées par `make help`.
