# Plateforme MLOps : classification de sentiment d'avis français

Classer des avis de films français (Allociné) en **positif** ou **négatif** avec un modèle
Transformer (CamemBERT), puis le déployer en API, le surveiller en production et le
**réentraîner automatiquement** quand les données changent (*data drift*).

L'objectif principal n'est pas le modèle lui-même : c'est de gérer **tout son cycle de vie**
comme en entreprise.

```
données versionnées → entraînement traçable → choix du meilleur modèle
      → mise en production → surveillance → réentraînement automatique
```

> 📄 Chaque étape terminée a son compte rendu détaillé en PDF dans [`docsEtape/`](docsEtape/).

---

## 1. Où en est le projet ?

| # | Étape | État |
|---|---|---|
| 1 | Initialisation : Git, environnement, DVC, structure | ✅ Fait ([PDF](docsEtape/Etape1_Initialisation.pdf)) |
| 2 | Pipeline de données + `dvc.yaml` | ✅ Fait ([PDF](docsEtape/Etape2_Pipeline_Donnees.pdf)) |
| 3 | Entraînement baseline + CamemBERT avec MLflow | 🔄 En cours |
| 4 | Recherche d'hyperparamètres avec Optuna | ⏳ |
| 5 | Model Registry MLflow (staging → production) | ⏳ |
| 6 | API FastAPI (`/predict`, `/health`, `/metrics`) | ⏳ |
| 7 | Docker + docker-compose | ⏳ |
| 8 | Monitoring : Prometheus, Grafana, Evidently | ⏳ |
| 9 | Simulation de drift + réentraînement automatique | ⏳ |
| 10 | CI GitHub Actions | ⏳ |
| 11 | README final | ⏳ |

---

## 2. Ce qu'on a fait jusqu'ici

### Étape 1 : les fondations

- **Git** initialisé, avec un `.gitignore` (pas de secrets, pas de données, pas de `.venv`)
  et un `.gitattributes` (fins de ligne LF, pour Docker et la CI).
- **Environnement Python** géré par `uv` : les dépendances sont déclarées dans
  `pyproject.toml` et figées dans `uv.lock`, avec PyTorch en version CPU.
- **DVC** initialisé, avec un remote local `dvc-storage/` qui simule un stockage distant.
- **`params.yaml`** regroupe *tous* les réglages du projet (aucune valeur en dur dans le code),
  et `src/config.py` les lit.
- **Qualité** : `ruff` pour le style, `pytest` pour les tests.

### Étape 2 : le pipeline de données

```
Hugging Face ──► [download] ──► data/raw/ ──► [prepare] ──► data/processed/
(200 000 avis)                 (3 Parquet)    nettoyer       train  20 000
                                              anti-fuite     val     2 000
                                              échantillonner test    4 000
```

- `src/data/download.py` télécharge Allociné et écrit un fichier Parquet par split.
- `src/data/prepare.py` fait trois choses :
  - **nettoie** les avis : espaces, avis trop courts, doublons ;
  - **retire les fuites** : 45 avis présents dans deux splits ;
  - **échantillonne** en gardant la proportion de positifs et de négatifs.
- `dvc.yaml` décrit le pipeline. `dvc repro` ne relance **que** ce qui a changé.
- Résultat : 20 000 / 2 000 / 4 000 avis, environ 50 % de positifs dans chaque split.

### Premier résultat (essai de l'étape 3)

Baseline TF-IDF + régression logistique sur la validation : **accuracy 0,925 · F1 0,924**.

---

## 3. Comment tout s'organise

| Fichier / dossier | À quoi il sert |
|---|---|
| `params.yaml` | **Tous les réglages** : tailles d'échantillon, hyperparamètres, seuils… |
| `dvc.yaml` | La **recette** du pipeline (étapes, entrées, sorties) |
| `dvc.lock` | Les **empreintes** exactes des données produites (généré, ne pas modifier) |
| `pyproject.toml` | Les **dépendances** Python déclarées |
| `uv.lock` | Les **versions exactes** installées (généré, ne pas modifier) |
| `src/config.py` | Lit `params.yaml` |
| `src/data/` | Téléchargement et préparation des données |
| `src/models/` | Entraînement et évaluation des modèles (étape 3) |
| `src/api/` | API FastAPI (étape 6) |
| `src/monitoring/` | Détection de drift (étapes 8 et 9) |
| `tests/` | Tests automatiques |
| `data/` | Les données, **gérées par DVC**, jamais par Git |
| `dvc-storage/` | Le remote DVC local (copie de sauvegarde des données) |
| `docsEtape/` | Les comptes rendus PDF de chaque étape |
| `.env.example` | Modèle de variables d'environnement (copier en `.env`, jamais committé) |

**Git ou DVC ?**
- **Git** garde le code, `params.yaml`, `dvc.yaml`, `dvc.lock` et les petits rapports.
- **DVC** garde les gros fichiers (`data/`, puis plus tard `models/`).
- Git ne contient qu'une empreinte (un *hash*) qui pointe vers la bonne version des données.

---

## 4. Les commandes à utiliser

### 4.1 Ouvrir le projet (à chaque fois)

Dans le terminal de VS Code, à la racine du projet :

```powershell
.venv\Scripts\Activate.ps1
```

L'invite affiche alors `(mlops-sentiment-fr)`. À partir de là, `python`, `pytest`, `dvc` et
`ruff` sont ceux du projet. **Pas besoin de `uv run`.**

> Si PowerShell refuse d'activer l'environnement (« l'exécution de scripts est désactivée »),
> lance une seule fois :
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### 4.2 Installer ou mettre à jour les dépendances

```powershell
python -m uv sync          # crée/met à jour .venv à partir de uv.lock
```

> Si `uv` est dans ton PATH (`winget install astral-sh.uv`), tu peux taper directement
> `uv sync`.

### 4.3 Le pipeline de données (DVC)

| Commande | Ce qu'elle fait |
|---|---|
| `dvc repro` | Exécute le pipeline : seules les étapes modifiées sont relancées |
| `dvc dag` | Affiche le graphe des étapes |
| `dvc status` | Montre ce qui a changé depuis la dernière exécution |
| `dvc metrics show` | Affiche les statistiques (`reports/data_stats.json`) |
| `dvc push` | Sauvegarde les données dans le remote `dvc-storage/` |
| `dvc pull` | Récupère les données depuis le remote (après un clone par exemple) |

Lancer une étape seule, sans DVC :

```powershell
python -m src.data.download    # télécharge Allociné dans data/raw/
python -m src.data.prepare     # produit data/processed/ et reports/data_stats.json
```

**Expérience à montrer au jury :** change `n_train` dans `params.yaml`, puis lance
`dvc repro`. Seul `prepare` est relancé, le téléchargement est sauté. Remets l'ancienne
valeur : DVC restaure le résultat depuis son cache, instantanément.

### 4.4 Qualité du code

```powershell
ruff format src tests      # met le code en forme automatiquement
ruff check src tests       # vérifie le style et les erreurs courantes
pytest                     # lance tous les tests
pytest --cov=src           # tests + taux de couverture
pytest tests/test_data.py -v   # un seul fichier de tests, en détail
```

Toujours lancer `ruff format` **puis** `ruff check` **puis** `pytest` avant un commit.

### 4.5 Git : committer proprement

```powershell
git status                          # voir ce qui a changé
git add src/data/prepare.py         # ajouter les fichiers UN PAR UN
git commit -m "feat(data): description courte"
git log --oneline                   # voir l'historique
```

Préfixes de message utilisés :

| Préfixe | Pour |
|---|---|
| `feat` | Nouvelle fonctionnalité |
| `fix` | Correction de bug |
| `test` | Tests |
| `build` | Environnement, dépendances, DVC |
| `docs` | Documentation |
| `chore` | Outillage, configuration |

> ⚠️ **Ne jamais faire `git add .`** : on risque de committer des données ou des secrets.

### 4.6 MLflow (à partir de l'étape 3)

Dans un **second terminal** (environnement activé), lance le serveur et laisse-le tourner :

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Puis, dans le terminal de travail :

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
```

L'interface est sur <http://127.0.0.1:5000> : runs, paramètres, métriques, matrices de
confusion, modèles.

### 4.7 Makefile (optionnel)

Le `Makefile` regroupe ces commandes (`make test`, `make repro`…). Il faut installer `make`
(`winget install ezwinports.make`). Sans `make`, utilise les commandes ci-dessus.

### 4.8 Régénérer les PDF de documentation

```powershell
python -m uv run --no-project --with reportlab python docsEtape/_sources/etape2.py
```

---

## 5. Les règles du projet

1. **Aucune valeur en dur** : tout réglage va dans `params.yaml`, tout secret ou URL va
   dans `.env`.
2. **Jamais de données ni de secrets dans Git** : les données vont dans DVC, et `.env`
   n'est jamais committé.
3. **Commits atomiques** : un commit = un seul changement, avec un message clair.
4. **Vérifier avant de committer** : `ruff format`, `ruff check`, `pytest`.
5. **Reproductibilité** : même code + mêmes données + mêmes paramètres + même environnement
   = même modèle.

---

## 6. Problèmes fréquents

| Problème | Solution |
|---|---|
| `uv : Le terme «uv» n'est pas reconnu` | Utiliser `python -m uv`, ou installer uv dans le PATH : `winget install astral-sh.uv` |
| `Warning: You are sending unauthenticated requests to the HF Hub` | Sans gravité : téléchargement anonyme, juste plus lent |
| `git status` montre `data/raw/` ou `data/processed/` | Ne **pas** les ajouter : lancer `dvc repro`, et DVC les ignorera dans Git |
| Activation du `.venv` refusée | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Lenteurs ou fichiers verrouillés | Le projet est dans OneDrive, qui synchronise `.venv` et les données. Le déplacer hors de OneDrive si besoin |

---

## 7. Stack technique

| Brique | Outil |
|---|---|
| Environnement | Python 3.12, [uv](https://docs.astral.sh/uv/) |
| Données | Hugging Face Datasets (Allociné), DVC |
| Modèles | TF-IDF + régression logistique (baseline), `camembert-base` |
| Expériences & registre | MLflow |
| Optimisation | Optuna |
| API | FastAPI, Pydantic, Uvicorn |
| Conteneurs | Docker, docker-compose |
| Monitoring | Prometheus, Grafana, Evidently AI |
| CI/CD | GitHub Actions |
