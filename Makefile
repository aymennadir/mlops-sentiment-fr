# Commandes du projet. `make help` pour la liste.
# Les cibles sont complétées au fil des étapes (entraînement, API, Docker, drift...).

UV ?= uv
RUN := $(UV) run

.DEFAULT_GOAL := help
.PHONY: help install lint format test test-all repro dag metrics push pull mlflow-ui registry rollback api docker-build up down logs ps traffic-normal traffic-drift drift retrain retrain-demo retrain-watch retrain-hard behavior clean

help: ## Affiche cette aide
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Installe toutes les dépendances (dev incluses) avec Python 3.12
	$(UV) sync

lint: ## Vérifie le style et la qualité du code (ruff)
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests

format: ## Formate et corrige automatiquement le code
	$(RUN) ruff check --fix src tests
	$(RUN) ruff format src tests

test: ## Lance les tests rapides avec couverture (hors tests "slow")
	$(RUN) pytest -m "not slow" --cov=src --cov-report=term-missing

test-all: ## Lance tous les tests, y compris les tests lents
	$(RUN) pytest --cov=src --cov-report=term-missing

repro: ## Exécute le pipeline DVC (seules les étapes modifiées sont relancées)
	$(RUN) dvc repro

dag: ## Affiche le graphe du pipeline DVC
	$(RUN) dvc dag

metrics: ## Affiche les métriques suivies par DVC (données, évaluation)
	$(RUN) dvc metrics show

push: ## Pousse données et artefacts vers le remote DVC
	$(RUN) dvc push

pull: ## Récupère données et artefacts depuis le remote DVC
	$(RUN) dvc pull

mlflow-ui: ## Lance un serveur MLflow local (hors Docker) sur le port 5000
	$(RUN) mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

registry: ## Affiche le registre MLflow (versions en staging et en production)
	$(RUN) python -m src.models.register status

rollback: ## Remet en production la version précédente du modèle
	$(RUN) python -m src.models.register rollback

api: ## Lance l'API et l'interface web sur http://127.0.0.1:8000 (MLflow doit tourner)
	$(RUN) uvicorn src.api.main:app --port 8000

docker-build: ## Construit l'image Docker de l'API
	docker compose build api

up: ## Lance toute la plateforme Docker (API, MLflow, Prometheus, Grafana)
	docker compose up -d --build

down: ## Arrête la plateforme Docker (les données Prometheus/Grafana sont gardées)
	docker compose down

logs: ## Affiche les journaux de l'API Docker en continu
	docker compose logs -f api

ps: ## Affiche l'état des conteneurs (healthy / unhealthy)
	docker compose ps

traffic-normal: ## Envoie 300 avis Allociné à l'API (trafic normal)
	$(RUN) python -m src.monitoring.simulate_traffic normal

traffic-drift: ## Envoie 1000 tweets à l'API (trafic qui dérive)
	$(RUN) python -m src.monitoring.simulate_traffic drift

drift: ## Rapport Evidently : dernières prédictions vs données d'entraînement
	$(RUN) python -m src.monitoring.drift_report

retrain: ## Drift ? Alors réentraîne CamemBERT et le promeut s'il est meilleur (~45 min)
	$(RUN) python -m src.monitoring.retrain_on_drift

retrain-demo: ## Même boucle avec la baseline (~2 min) : pour une démonstration
	$(RUN) python -m src.monitoring.retrain_on_drift --model baseline

retrain-watch: ## Mode automatique : vérifie le drift toutes les 30 min (Ctrl+C pour arrêter)
	$(RUN) python -m src.monitoring.retrain_on_drift --watch

retrain-hard: ## Sans drift : réentraîne avec les cas difficiles, promu s'il en réussit plus (~1 h 30)
	$(RUN) python -m src.monitoring.retrain_on_drift --force

behavior: ## Tests de comportement (négations, ironie...) du modèle en production
	$(RUN) python -m src.models.behavior

clean: ## Supprime les caches Python / pytest / ruff
	$(RUN) python -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('*') if p.name in {'__pycache__', '.pytest_cache', '.ruff_cache'} and '.venv' not in p.parts]"
