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

> 📄 Les étapes 1 et 2 ont un compte rendu détaillé en PDF dans [`docsEtape/`](docsEtape/).
> À partir de l'étape 3, tout est expliqué directement dans ce README.

---

## 1. Où en est le projet ?

| # | Étape | État |
|---|---|---|
| 1 | Initialisation : Git, environnement, DVC, structure | ✅ Fait ([PDF](docsEtape/Etape1_Initialisation.pdf)) |
| 2 | Pipeline de données + `dvc.yaml` | ✅ Fait ([PDF](docsEtape/Etape2_Pipeline_Donnees.pdf)) |
| 3 | Entraînement baseline + CamemBERT avec MLflow | ✅ Fait (voir ci-dessous) |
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

### Étape 3 : entraîner deux modèles et tout tracer dans MLflow

```
data/processed/ ──► [train_baseline]    ──► models/baseline.json    ─┐
                │   TF-IDF + LogReg (7 s)                             │
                │                                                     ├─► [evaluate] ──► reports/evaluation.json
                └─► [train_transformer] ──► models/transformer.json ─┘   (jeu de test)
                    CamemBERT (~33 min)
                              │
                              ▼
                 MLflow : paramètres, métriques, matrices de confusion, modèles
```

**Pourquoi deux modèles ?**
- La **baseline** (TF-IDF + régression logistique) est simple, rapide et explicable.
  Elle donne le score à battre.
- **CamemBERT** est un Transformer pré-entraîné sur du français. Il comprend le contexte
  (négations, ironie légère) mais coûte beaucoup plus cher à entraîner.
- Un modèle plus lourd n'a d'intérêt **que s'il bat clairement la baseline**.

**Les fichiers :**
- `src/models/metrics.py` : les outils communs. Il calcule l'accuracy et le F1, dessine la
  matrice de confusion et lit ou écrit la « fiche de run ».
- `src/models/train_baseline.py` : entraîne la baseline et enregistre dans MLflow les
  paramètres, les métriques de validation, la matrice de confusion et le modèle.
- `src/models/train_transformer.py` : fait le *fine-tuning* de CamemBERT **sur CPU**. Pour
  rester raisonnable, il utilise 3 000 avis d'entraînement, 1 époque et des textes coupés
  à 128 tokens (tout est réglé dans `params.yaml`, section `transformer`).
- `src/models/evaluate.py` :
  - recharge les deux modèles **depuis MLflow**, comme le fera l'API ;
  - les teste sur le jeu de test, que l'entraînement n'a jamais vu ;
  - ajoute les métriques `test_*` aux runs d'entraînement ;
  - écrit `reports/evaluation.json`.
- `models/baseline.json` et `models/transformer.json` sont les **fiches de run**. Chacune
  contient l'identifiant du run MLflow et l'adresse du modèle. Elles relient DVC et MLflow.

**Résultats :**

| Modèle | Accuracy val | F1 val | Accuracy **test** | F1 **test** | Temps d'entraînement |
|---|---|---|---|---|---|
| Baseline TF-IDF + LogReg | 0,925 | 0,924 | 0,910 | 0,907 | 7 s |
| CamemBERT (3 000 avis, 1 époque) | 0,924 | 0,924 | **0,937** | **0,935** | ~33 min |

**Ce qu'on en retient :**
- **CamemBERT gagne d'environ 2,7 points sur le test.** Pourtant, il n'a vu que 3 000 avis,
  alors que la baseline en a vu 20 000.
- En validation, les deux modèles sont à égalité. Mais la validation de CamemBERT ne compte
  que 500 avis : c'est le **test** (4 000 avis) qui tranche.
- La baseline reste très bonne pour son coût. C'est exactement pour comparer ce genre de
  compromis qu'on trace tout dans MLflow.

---

## 3. Comment tout s'organise

| Fichier / dossier | À quoi il sert |
|---|---|
| `params.yaml` | **Tous les réglages** : tailles d'échantillon, hyperparamètres, seuils… |
| `dvc.yaml` | La **recette** du pipeline (étapes, entrées, sorties) |
| `dvc.lock` | Les **empreintes** exactes des données produites (généré, ne pas modifier) |
| `pyproject.toml` | Les **dépendances** Python déclarées |
| `uv.lock` | Les **versions exactes** installées (généré, ne pas modifier) |
| `src/config.py` | Lit `params.yaml` et connecte MLflow (`setup_mlflow`) |
| `src/data/` | Téléchargement et préparation des données |
| `src/models/` | Entraînement (baseline, CamemBERT) et évaluation des modèles |
| `models/*.json` | Fiches de run : identifiant du run MLflow et adresse du modèle (gérées par DVC) |
| `reports/` | Petits rapports versionnés dans Git : `data_stats.json`, `evaluation.json` |
| `mlflow.db`, `mlartifacts/` | Base et fichiers du serveur MLflow local (jamais committés) |
| `src/api/` | API FastAPI (étape 6) |
| `src/monitoring/` | Détection de drift (étapes 8 et 9) |
| `tests/` | Tests automatiques |
| `data/` | Les données, **gérées par DVC**, jamais par Git |
| `dvc-storage/` | Le remote DVC local (copie de sauvegarde des données) |
| `docsEtape/` | Les comptes rendus PDF de chaque étape |
| `.env.example` | Modèle de variables d'environnement (copier en `.env`, jamais committé) |

**Git ou DVC ?**
- **Git** garde le code, `params.yaml`, `dvc.yaml`, `dvc.lock` et les petits rapports.
- **DVC** garde les gros fichiers (`data/`) et les fiches de run (`models/*.json`).
- **MLflow** garde les modèles entraînés eux-mêmes, avec leurs métriques et graphiques.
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
| `dvc metrics show` | Affiche les statistiques des données et les scores de test (`reports/*.json`) |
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

> ⚠️ Depuis l'étape 3, changer les données relance aussi les entraînements. CamemBERT seul
> prend environ 35 minutes, et le pipeline complet environ 50 minutes. Le serveur MLflow
> (§ 4.7) doit être lancé **avant** `dvc repro`.

### 4.4 Entraîner et évaluer les modèles

Avec le serveur MLflow lancé (§ 4.7), les deux façons de faire :

```powershell
dvc repro                               # tout le pipeline, seules les étapes modifiées
dvc repro train_baseline                # une seule étape (et ce dont elle dépend)

python -m src.models.train_baseline     # baseline seule (~2 min avec l'envoi à MLflow)
python -m src.models.train_transformer  # CamemBERT seul (~35 min sur CPU)
python -m src.models.evaluate           # scores sur le jeu de test → reports/evaluation.json
```

Pour aller plus vite pendant les essais, baisse `transformer.max_train_samples` dans
`params.yaml`, par exemple à 500 (environ 6 minutes).

Pour comparer les modèles :
- `dvc metrics show` affiche les scores de test dans le terminal ;
- l'interface MLflow les montre aussi. Ouvre l'expérience `allocine-sentiment`, coche les
  deux runs, puis clique sur **Compare**.

### 4.5 Qualité du code

```powershell
ruff format src tests      # met le code en forme automatiquement
ruff check src tests       # vérifie le style et les erreurs courantes
pytest                     # lance tous les tests (16 tests, quelques secondes)
pytest --cov=src           # tests + taux de couverture
pytest tests/test_models.py -v   # un seul fichier de tests, en détail
```

Toujours lancer `ruff format` **puis** `ruff check` **puis** `pytest` avant un commit.

### 4.6 Git : committer proprement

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

### 4.7 MLflow (à partir de l'étape 3)

Dans un **second terminal** (environnement activé), lance le serveur et laisse-le tourner :

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

- L'interface est sur <http://127.0.0.1:5000>. On y trouve les runs, les paramètres, les
  métriques, les matrices de confusion et les modèles.
- L'adresse du serveur est déjà dans `params.yaml` (`mlflow.tracking_uri`).
- La variable `MLFLOW_TRACKING_URI` est donc **optionnelle**. Elle sert seulement à viser un
  autre serveur, par exemple celui de Docker à l'étape 7 :

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
```

Dans chaque run MLflow, on trouve :

| Onglet | Contenu |
|---|---|
| Parameters | Les réglages venant de `params.yaml` |
| Metrics | `accuracy`, `f1` (validation), `test_accuracy`, `test_f1`, `train_seconds` (et `train_loss` pour CamemBERT) |
| Artifacts | `confusion_matrix.png` (validation), `confusion_matrix_test.png` et le modèle (`model/`) |

### 4.8 Makefile (optionnel)

Le `Makefile` regroupe ces commandes (`make test`, `make repro`…). Il faut installer `make`
(`winget install ezwinports.make`). Sans `make`, utilise les commandes ci-dessus.

### 4.9 Régénérer les PDF de documentation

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
| `dvc repro` → `ModuleNotFoundError: No module named 'mlflow'` | L'environnement n'est pas activé : DVC a pris le Python du système. Lancer `.venv\Scripts\Activate.ps1`, puis relancer |
| Entraînement bloqué, ou `Connection refused` sur le port 5000 | Le serveur MLflow n'est pas lancé (§ 4.7) |
| `AttributeError: '_thread.RLock' object has no attribute '_recursion_count'` à la fin d'un script | Sans gravité : bug connu de Python 3.12.0, et le résultat est bon. Pour le faire disparaître : `winget upgrade Python.Python.3.12`, puis `python -m uv sync` |
| `LOAD REPORT … UNEXPECTED lm_head … MISSING classifier` au chargement de CamemBERT | Normal : on remplace la tête « devine le mot » par une tête « positif/négatif », qui est entraînée ensuite |
| `Running stage … is locked` ou `Unable to acquire lock` | Un autre `dvc repro` tourne déjà. Attendre qu'il finisse : ne jamais en lancer deux à la fois |
| `log_model` lent (1 à 2 min) | Normal : MLflow sérialise et envoie le modèle au serveur |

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
