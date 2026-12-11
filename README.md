# Plateforme MLOps : classification de sentiment d'avis français

[![CI](https://github.com/aymennadir/mlops-sentiment-fr/actions/workflows/ci.yml/badge.svg)](https://github.com/aymennadir/mlops-sentiment-fr/actions/workflows/ci.yml)

Classer des avis de films français (Allociné) en **positif** ou **négatif** avec un modèle
Transformer (CamemBERT), puis le déployer en API, le surveiller en production et le
**réentraîner automatiquement** quand les données changent (*data drift*).

L'objectif principal n'est pas le modèle lui-même : c'est de gérer **tout son cycle de vie**
comme en entreprise.

```mermaid
flowchart LR
    subgraph Entrainement["Entraînement (DVC + MLflow)"]
        D[Avis Allociné<br/>Hugging Face] --> P[prepare<br/>nettoyage, découpage]
        P --> T[train<br/>baseline, CamemBERT]
        P -.-> O[tune<br/>Optuna]
        O -.-> T
        T --> E[evaluate<br/>jeu de test]
        E --> R[(Registre MLflow<br/>staging / production)]
    end
    subgraph Production["Production (Docker Compose)"]
        U[Interface web<br/>application mobile] -->|avis| A[API FastAPI]
        R -->|alias production| A
        A -->|/metrics| PR[Prometheus]
        PR --> G[Grafana]
        A -->|chaque prédiction| J[Journal JSONL]
    end
    subgraph Boucle["Surveillance et réentraînement"]
        J --> EV[Evidently<br/>détection de drift]
        EV -->|drift| RE[Réentraînement<br/>+ 3 tests, garde-fous]
        RE -->|nouvelle version| R
    end
    CI[GitHub Actions<br/>ruff, pytest, Docker] -.->|à chaque push| A
```

> 📄 Les étapes 1 et 2 ont un compte rendu détaillé en PDF dans [`docsEtape/`](docsEtape/).
> À partir de l'étape 3, tout est expliqué directement dans ce README.
>
> 🗺️ Vue d'ensemble interactive : [`docsEtape/carte_projet.html`](docsEtape/carte_projet.html)
> (carte mentale des 11 étapes, à ouvrir dans un navigateur).

---

## 1. Où en est le projet ?

| # | Étape | État |
|---|---|---|
| 1 | Initialisation : Git, environnement, DVC, structure | ✅ Fait ([PDF](docsEtape/Etape1_Initialisation.pdf)) |
| 2 | Pipeline de données + `dvc.yaml` | ✅ Fait ([PDF](docsEtape/Etape2_Pipeline_Donnees.pdf)) |
| 3 | Entraînement baseline + CamemBERT avec MLflow | ✅ Fait (voir ci-dessous) |
| 4 | Recherche d'hyperparamètres avec Optuna + comparaison d'algorithmes | ✅ Fait (voir ci-dessous) |
| 5 | Model Registry MLflow (staging → production) | ✅ Fait (voir ci-dessous) |
| 6 | API FastAPI (`/predict`, `/health`, `/metrics`, `/feedback`) + interface web | ✅ Fait (voir ci-dessous) |
| 7 | Docker + docker-compose | ✅ Fait (voir ci-dessous) |
| 8 | Monitoring : Prometheus, Grafana, Evidently | ✅ Fait (voir ci-dessous) |
| 9 | Simulation de drift + réentraînement automatique | ✅ Fait (voir ci-dessous) |
| 10 | CI GitHub Actions | ✅ Fait (voir ci-dessous) |
| 11 | README final | ✅ Fait (ce document) |

---

## 2. Ce qu'on a fait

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

**Pourquoi sur CPU, et pas sur un GPU (Google Colab) ?**
- **Les limites sont assumées et réglables.** On s'entraîne sur 3 000 avis, une époque et
  des textes de 128 tokens, ce qui prend environ une heure, et CamemBERT bat quand même
  la baseline.
- **La traçabilité passe en premier.** Colab n'a accès ni au serveur MLflow ni au stockage
  DVC, qui sont sur la machine locale.
  - Le service hébergé habituel (DagsHub) n'acceptait plus d'inscriptions.
  - Ouvrir la machine sur internet avec un tunnel ajoutait de la complexité et un risque
    de sécurité.
  - On a préféré que **chaque run reste dans MLflow et chaque donnée dans DVC**.
- **Le projet est noté sur le MLOps** (pipeline, suivi, déploiement, surveillance), pas sur
  le dernier point de F1. Avec un GPU, il suffirait :
  - de retirer `use_cpu=True` dans `fine_tune` (`src/models/train_transformer.py`) ;
  - puis d'augmenter `max_train_samples` et `epochs` dans `params.yaml`.

**Résultats de l'étape 3** (avec les réglages choisis à la main ; voir l'étape 4 pour la
suite) :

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

### Étape 4 : chercher les meilleurs réglages avec Optuna

À l'étape 3, les réglages (C, learning rate…) étaient choisis « à la main ». Optuna les
cherche automatiquement :

```
          ┌──────────── Optuna propose des réglages (algorithme TPE) ◄────────────┐
          ▼                                                                        │
  entraîner sur train ──► mesurer le F1 sur val ──► run enfant dans MLflow ──► score
                                                                                   
  après N essais ──► reports/tuning_*.json (meilleurs réglages)
                 ──► on les recopie dans params.yaml ──► dvc repro réentraîne
```

- **Optuna n'essaie pas tout au hasard.** Il retient les essais qui ont bien marché et
  propose ensuite des réglages proches (algorithme TPE). La graine est fixée : avec le même
  `params.yaml`, il propose les mêmes essais.
- **On ne regarde que la validation.** Le jeu de test reste caché jusqu'à l'évaluation
  finale, sinon on « tricherait » en choisissant les réglages qui marchent sur le test.
- **Les espaces de recherche** (bornes de C, du learning rate…) sont dans `params.yaml`,
  section `optuna`.

**Le fichier :** `src/models/tune.py`, qui sert pour les deux modèles.
- `python -m src.models.tune baseline` : 30 essais sur C, `max_features` et `ngram_max`.
- `python -m src.models.tune transformer` : 4 essais sur le learning rate et la taille des
  paquets.
  - Chaque essai est un fine-tuning complet. Pour tenir sur CPU, les essais n'utilisent que
    500 avis, au lieu de 3 000 pour l'entraînement final.
  - C'est l'alternative légère : 4 essais sur 3 000 avis prendraient plus de 2 heures.

**Dans MLflow :**
- chaque recherche crée un run parent, `optuna-baseline` ou `optuna-transformer` ;
- en dessous, il y a un run enfant par essai, avec ses réglages et son F1 ;
- le parent contient deux graphiques :
  - `optimization_history.png` : le score essai après essai ;
  - `param_importances.png` : les réglages qui comptent le plus.

**Résultats de la recherche** (F1 sur la validation) :

| Modèle | Avant (réglages à la main) | Meilleurs réglages trouvés | F1 avant → après |
|---|---|---|---|
| Baseline (30 essais, 13 min) | C = 1, 50 000 mots | **C = 2,79**, **24 778 mots**, bigrammes | 0,924 → **0,931** |
| CamemBERT (4 essais sur 500 avis, 40 min) | lr = 5e-5, paquets de 16 | **lr = 4e-5**, **paquets de 8** | 0,861 → **0,890** |

**Ce qu'on en retient :**
- **Baseline :**
  - un C plus grand, c'est-à-dire moins de régularisation, aide ;
  - 25 000 mots suffisent ;
  - les trigrammes n'apportent rien et rendent l'entraînement 5 fois plus lent.
  - Le graphique `param_importances.png` montre l'importance de chaque réglage : **C compte
    pour 60 %**, `ngram_max` pour 33 % et `max_features` pour seulement 8 %.
  - Le graphique `optimization_history.png` montre que le score plafonne **dès le 10ᵉ
    essai**. Les 20 suivants ne gagnent que 0,002 point. 10 à 15 essais auraient suffi.
- **CamemBERT :**
  - un learning rate trop faible (1e-5) apprend à peine en une époque (F1 0,74) ;
  - des paquets de 8 donnent 2 fois plus de pas d'entraînement, ce qui aide quand il y a
    peu de données.

**Réentraînement avec les meilleurs réglages** (scores sur le **test**, 4 000 avis) :

| Modèle | F1 test avant Optuna | F1 test après Optuna | Écart | Temps d'entraînement |
|---|---|---|---|---|
| Baseline | 0,907 | **0,916** | **+0,9 point** ✅ | 9 s |
| CamemBERT | 0,935 | 0,930 | −0,45 point | 52 min (contre 33 min avant) |

- **Baseline : Optuna a vraiment aidé.**
  - En validation, on retrouve exactement le score de l'essai n°28 : le résultat est
    reproductible.
  - Sur le test, que la recherche n'a jamais vu, le gain se confirme : +0,9 point.
- **CamemBERT : pas de gain. C'est un résultat honnête, et il est instructif.**
  - Les réglages ont été cherchés sur **500 avis**, mais le modèle final s'entraîne sur
    **3 000**. Avec peu de données, des paquets de 8 aident, parce qu'ils donnent plus de pas
    d'entraînement. Avec 3 000 avis, cet avantage disparaît et l'entraînement est 1,6 fois
    plus lent.
  - L'écart (−0,45 point sur 4 000 avis) reste dans la marge du hasard : les deux versions
    se valent.
  - **Leçon : des réglages trouvés sur un petit échantillon ne se transfèrent pas toujours.**
    Il faut les vérifier sur le jeu de test, et c'est exactement ce que fait le pipeline.
- **Les deux versions de CamemBERT sont gardées dans MLflow.** À l'étape 5, le registre de
  modèles permettra de mettre en production la meilleure.

**Les deux étapes de recherche ne sont pas reliées automatiquement aux entraînements.**
- On recopie les meilleurs réglages dans `params.yaml` **à la main**. C'est une décision
  humaine, et elle est visible dans Git.
- Les étapes `tune_*` ne dépendent que des réglages **fixes**. Recopier les résultats ne
  relance donc pas la recherche : seuls les entraînements sont refaits.

### Étape 5 : le Model Registry MLflow (staging → production)

Jusqu'ici, un modèle n'était qu'un fichier dans un run. Le **registre** leur donne un nom,
des **versions** et des **alias**. L'API (étape 6) demandera toujours le même modèle,
`models:/allocine-sentiment@production`, sans savoir lequel c'est.

```
 entraînement ──► evaluate (F1 test) ──► register ──► nouvelles versions v3, v4
                                              │
                         meilleure nouvelle ──┴──► alias « staging » (le candidat)
                                              │
              bat la production actuelle ? ── oui ──► alias « production » (servi par l'API)
                                              └─ non ──► la production reste en place
```

**Le fichier :** `src/models/register.py`, qui est aussi l'étape DVC `register`, juste
après `evaluate`.
- **Chaque modèle devient une version** de `allocine-sentiment`. On recopie dans ses tags
  ce qui sert à décider : le type de modèle, les scores de test et de validation, et le
  run d'origine.
- **Le meilleur modèle du dernier entraînement** (F1 de test) reçoit l'alias `staging`.
- **Il ne passe en `production` que s'il bat la production actuelle.** Le seuil est réglé
  par `registry.min_improvement` dans `params.yaml`.
- **Pas de doublon** : relancer l'étape ne ré-enregistre pas un run déjà présent.
- **Retour arrière** : à chaque changement de production, l'ancienne version est notée,
  et `rollback` la remet en place en une commande.

**État actuel du registre :**

| Version | Modèle | F1 test | Origine | Alias |
|---|---|---|---|---|
| 1 | baseline | 0,907 | étape 3 (historique) | |
| 2 | CamemBERT | **0,935** | étape 3 (historique) | **production** |
| 3 | baseline | 0,916 | étape 4 | |
| 4 | CamemBERT | 0,930 | étape 4 | **staging** |

- **Versions 1 et 2 :** les modèles de l'étape 3, enregistrés une fois pour garder
  l'historique avec `add-run`.
- **Version 4 :** c'est le candidat de l'étape 4, mais elle **n'a pas été promue**, car elle
  ne bat pas la version 2. Le registre a refusé seul un modèle moins bon : c'est exactement
  son rôle.
- **Vérification de bout en bout.** Chargé par `models:/allocine-sentiment@production`, le
  modèle classe correctement « Pas mauvais du tout, franchement une bonne surprise » en
  **positif** (0,81).

**Tests :** `tests/test_register.py` vérifie les règles de promotion. Un scénario complet
tourne sur un MLflow temporaire et vérifie :
- le premier enregistrement ;
- un candidat moins bon, qui est refusé ;
- l'absence de doublon ;
- un candidat meilleur, qui est promu ;
- le rollback.

### Étape 6 : l'API FastAPI et son interface web

```
navigateur ──► GET /            interface web (HTML/CSS/JS, Font Awesome, responsive)
           ──► POST /predict    {"text": "..."} ──► {"label": "positif", "score": 0.96, ...}
           ──► GET /health      le modèle est-il chargé ? quelle version ?
           ──► POST /feedback   « le verdict est-il juste ? » ──► logs/feedback.jsonl
Prometheus ──► GET /metrics     compteurs et temps de réponse (étape 8)
                     ▲
     au démarrage : models:/allocine-sentiment@production (registre MLflow, étape 5)
```

**Les fichiers (`src/api/`) :**
- `main.py` : les routes.
  - Le modèle est chargé **une seule fois au démarrage**, pas à chaque requête.
  - Si MLflow est injoignable, l'API démarre quand même. `/health` répond alors **503** et
    donne la raison.
- `model.py` : renvoie toujours la même sortie (étiquette + score de confiance), que la
  production soit la baseline (scikit-learn, score donné par `predict_proba`) ou CamemBERT.
- `metrics.py` : les métriques Prometheus.
  - le nombre de prédictions par étiquette ;
  - la latence ;
  - la confiance ;
  - la longueur des avis ;
  - les requêtes par route et par code HTTP ;
  - le modèle servi ;
  - les retours des utilisateurs (verdict juste ou faux).
- `static/` : l'interface web.

**L'API se protège seule.** Pydantic refuse automatiquement (erreur **422**) :
- un avis vide ou fait seulement d'espaces ;
- un avis trop long (`api.max_chars` dans `params.yaml`) ;
- un JSON mal formé.

**L'interface web** (<http://127.0.0.1:8000>), en HTML/CSS/JS simples, sans framework :
- **En-tête** : un badge « En ligne · v2 » lu sur `/health`, avec un lien vers Swagger
  (`/docs`) et un bouton de thème.
- **Chiffres clés** : le modèle servi, son **F1 sur le test** (lu dans le registre MLflow et
  renvoyé par `/health` dans `model_test_f1`) et la latence du dernier avis.
- **Saisie** :
  - une zone de texte avec compteurs de caractères et de mots ;
  - 4 exemples à cliquer : coup de cœur, déception, le piège « pas mauvais », un avis mitigé ;
  - le raccourci **Ctrl + Entrée**.
- **Verdict** :
  - une jauge circulaire pour la confiance ;
  - une barre « négatif → neutre → positif » qui place l'avis ;
  - le texte analysé, le temps de calcul et la version du modèle ;
  - la question « Le verdict est-il juste ? » avec deux boutons **Oui** et **Non** ;
  - un bouton **Copier**.
- **Historique** : les 8 dernières analyses, gardées dans le navigateur, avec le
  pourcentage d'avis positifs et une barre de répartition.
- **Affichage** :
  - mode sombre et mode clair, retenus par le navigateur ;
  - responsive : sur mobile, le verdict passe sous la zone de texte ;
  - icônes Font Awesome ;
  - un squelette animé pendant le calcul ;
  - des notifications (toasts) en cas d'erreur.
- **Lien partageable** : `/?q=ton texte` lance l'analyse directement.

**Le retour des utilisateurs (bonus).** Sous chaque verdict, l'utilisateur répond à « Le
verdict est-il juste ? » :
- un clic envoie `POST /feedback` avec le texte, le verdict et la version du modèle ;
- l'API en déduit la **vraie étiquette** (celle du modèle si « Oui », l'autre si « Non ») et
  l'ajoute à `logs/feedback.jsonl` (chemin dans `monitoring.feedback_log`, hors de Git) ;
- le compteur Prometheus `sentiment_feedback_total{verdict="correct|incorrect"}` suit la part
  de verdicts jugés faux ;
- ces textes corrigés par des humains pourront remplacer l'annotateur simulé du
  réentraînement (étape 9).

Les fichiers de l'interface sont servis avec `Cache-Control: no-cache` : après une mise à jour
de l'API, le navigateur charge tout de suite la nouvelle version au lieu de garder l'ancienne.

**Vérifié avec le vrai modèle** (CamemBERT v2, environ 100 ms par avis sur CPU) :

| Avis envoyé | Réponse |
|---|---|
| « Un chef-d'œuvre, j'ai pleuré à la fin, quelle émotion ! » | positif, 0,96 |
| « Nul, ennuyeux, je me suis endormi au bout de vingt minutes. » | négatif, 0,96 |
| « Pas mauvais du tout, franchement une bonne surprise. » | **positif**, 0,81 |
| `"   "` (que des espaces) | erreur 422 |

**Tests :** `tests/test_api.py` contient 24 tests, avec un **faux modèle**, donc rapides et
sans MLflow. Ils couvrent :
- `/health` dans les cas 200 et 503 (dont la version et le F1 du modèle) ;
- `/predict` ;
- les 5 cas d'entrée invalide ;
- `/metrics` ;
- `/feedback` : la vraie étiquette écrite dans le journal, le compteur, les entrées
  invalides et le journal impossible à écrire ;
- l'interface web et son en-tête de cache ;
- la sortie unique des deux types de modèles.

### Bonus : pourquoi la régression logistique, et pas un arbre de décision ?

On a vérifié avec de vraies mesures, grâce à `src/models/compare_models.py` (étape DVC
`compare_models`) :
- **7 algorithmes** reçoivent **exactement les mêmes vecteurs TF-IDF** que la baseline ;
  seul le classifieur change ;
- ils sont notés sur la validation ;
- tout est enregistré dans MLflow, sous un run parent `comparaison-algos`.

![Comparaison des algorithmes](reports/comparison.png)

| Algorithme | F1 val | Temps (entraînement + prédiction) | Pourquoi ce résultat |
|---|---|---|---|
| **Régression logistique** | **0,931** | 0,5 s | Un poids par mot, puis une somme : c'est exactement la forme du problème |
| SVM linéaire | 0,927 | 0,3 s | Aussi linéaire, donc presque aussi bon |
| Naive Bayes | 0,912 | 0,02 s | Ultra-rapide, mais il suppose que les mots sont indépendants |
| Random Forest | 0,883 | 12 s | 100 arbres font mieux qu'un seul, mais restent derrière les modèles linéaires, pour 25 fois plus de temps |
| KNN | 0,839 | 2 s | N'apprend rien. Il compare chaque avis aux 20 000 avis d'entraînement : lent à prédire, et les « distances » marchent mal avec 25 000 colonnes |
| Arbre de décision | 0,737 | 30 s | Une question sur **un mot à la fois** : il apprend les avis par cœur (surapprentissage) et généralise mal |
| K-means | 0,484 | 1 s | **Non supervisé** : il n'utilise pas les étiquettes et regroupe les avis par sujet, pas par sentiment. Il fait moins bien que le hasard (0,5) |

Le temps indiqué ne compte que le classifieur. Le calcul des vecteurs TF-IDF, commun à
tous (environ 8 s), n'est pas inclus.

**Conclusion pour le jury :**
- Sur du texte représenté en TF-IDF, les **modèles linéaires** sont à la fois les plus
  précis et les plus rapides.
- Les arbres et le clustering ne sont pas adaptés à ce type de données.
- Pour aller plus loin, il faut un modèle qui comprend le **contexte** : c'est le rôle de
  CamemBERT.

### Étape 7 : toute la plateforme dans Docker

Avant, il fallait ouvrir deux terminaux (MLflow, puis l'API), activer `.venv`, et tout
dépendait de ce qui était installé sur le PC. Maintenant, **une seule commande** lance les
4 services, de la même façon sur n'importe quelle machine :

```
docker compose up -d --build
 ├── mlflow      registre + expériences       http://localhost:5000
 │      ▲ models:/allocine-sentiment@production
 ├── api         FastAPI + interface web       http://localhost:8000
 │      ▲ lit /metrics toutes les 15 s
 ├── prometheus  stocke les métriques           http://localhost:9090
 │      ▲ source de données
 └── grafana     tableaux de bord (étape 8)     http://localhost:3000
```

Dans Docker, les services se parlent par leur **nom** : l'API appelle `http://mlflow:5000`,
Prometheus lit `http://api:8000/metrics`.

**Les fichiers :**

| Fichier | Rôle |
|---|---|
| `Dockerfile` | L'image de l'API (voir ci-dessous) |
| `.dockerignore` | **Liste blanche** : seuls `pyproject.toml`, `uv.lock`, `params.yaml` et `src/` entrent dans l'image. Ni données, ni modèles, ni `.env` |
| `docker-compose.yml` | Les 4 services, leurs ports, leurs volumes et l'ordre de démarrage |
| `monitoring/prometheus/prometheus.yml` | Ce que Prometheus doit surveiller (l'API) |
| `monitoring/grafana/provisioning/` | Grafana est relié à Prometheus dès le démarrage, sans clic |

**Comment l'image de l'API est construite :**
- **Mêmes versions qu'en local** : les dépendances viennent de `uv.lock`
  (`uv sync --frozen`).
- **Seulement ce qu'il faut pour servir le modèle.** Dans `pyproject.toml`, les outils
  d'entraînement (DVC, Optuna, `datasets`, Evidently…) sont passés dans un groupe `train`,
  qui n'est pas installé dans l'image. En local, `uv sync` installe toujours tout.
- **PyTorch CPU** : sans les bibliothèques CUDA, l'image évite 2 à 3 Go en plus. Elle fait
  environ 2,8 Go, dont 0,8 Go pour torch.
- **En deux étapes** (*multi-stage*) : `uv` sert à installer, puis seule l'application est
  copiée dans l'image finale.
- **Utilisateur non-root** (`app`) : si l'API était piratée, l'attaquant n'aurait pas les
  droits d'administrateur dans le conteneur.
- **Le modèle n'est pas dans l'image.** L'API le télécharge au démarrage depuis le registre
  (`@production`). Changer de modèle ne demande donc **pas** de reconstruire l'image : on
  déplace l'alias, puis on redémarre l'API.
- **Healthcheck** : Docker interroge `/health` toutes les 30 s. Le conteneur est marqué
  `healthy` seulement quand le modèle est chargé.

**Le serveur MLflow de Docker reprend le travail déjà fait.** Il utilise directement
`mlflow.db` et `mlartifacts/` du projet. Les 4 versions du registre, les runs et les modèles
sont donc là, sans réentraîner. Les commandes du projet (`python -m src.models.register
status`, `dvc repro`…) fonctionnent sans changement : elles visent `127.0.0.1:5000`, qui est
maintenant le MLflow de Docker.

**Aucune valeur en dur :**
- les ports (`API_PORT`, `MLFLOW_PORT`…) et les identifiants Grafana se règlent dans `.env`
  (modèle : `.env.example`) ;
- sans `.env`, les valeurs par défaut sont utilisées : ports 8000, 5000, 9090, 3000 et
  `admin` / `admin` pour Grafana, qui demande de changer ce mot de passe à la première
  connexion ;
- `MODEL_ALIAS` n'est transmis à l'API que s'il est défini. Sinon, c'est
  `api.model_alias` de `params.yaml` qui décide.

**Vérifié :**

| Test | Résultat |
|---|---|
| `docker compose up -d --build` | Les 4 conteneurs démarrent ; `mlflow` puis `api` passent `healthy` |
| Démarrage de l'API | CamemBERT v2 téléchargé depuis le MLflow de Docker et chargé en environ 30 s |
| `/predict` sur les 3 avis de l'étape 6 | Mêmes réponses qu'hors Docker : positif 0,96 / négatif 0,96 / positif 0,81 |
| Temps de réponse | Environ 170 à 200 ms par avis. La 1re requête prend environ 1,5 s (« échauffement ») |
| Texte vide | Erreur 422 |
| Prometheus | Cible `sentiment-api` à l'état **up** ; il compte bien 2 positifs et 1 négatif |
| Grafana | Source Prometheus créée automatiquement ; test de connexion **OK** |
| `MODEL_ALIAS=staging` | L'API sert la version 4 (F1 0,930), sans reconstruire l'image |
| `docker compose down` puis `up` | L'API revient sur la production (v2), et l'historique Prometheus est conservé |
| Sécurité | L'API tourne sous l'utilisateur `app` (uid 1000) ; ni `data/` ni `.env` dans l'image |

### Étape 8 : surveiller le modèle en production

Une fois l'API en ligne, deux choses peuvent mal tourner. Il faut donc deux surveillances :

| | Question | Outil |
|---|---|---|
| **Le service** | L'API répond-elle ? Vite ? Avec des erreurs ? | Prometheus + Grafana |
| **Les données** | Les avis reçus ressemblent-ils encore à ceux de l'entraînement ? | Evidently |

Le 2e point est le piège du ML. Le modèle peut tourner parfaitement (API verte, réponses
rapides) et pourtant se tromper **sans que personne le voie** : en production, on n'a pas la
bonne réponse pour vérifier. C'est le **data drift** (dérive des données). Evidently le
détecte **sans les vraies étiquettes**, en comparant les avis reçus aux avis d'entraînement.

```
 avis ──► API ──► /metrics ──► Prometheus ──► Grafana (tableau de bord + alertes)
           │
           └──► logs/predictions.jsonl (texte, verdict, confiance, date)
                        │
                        ▼
   avis d'entraînement ──► Evidently ──► rapport HTML + reports/drift.json (drift : oui/non)
                                                  └──► utilisé à l'étape 9 pour réentraîner
```

**Ce qui a été ajouté :**

| Fichier | Rôle |
|---|---|
| `monitoring/grafana/dashboards/sentiment-api.json` | Le tableau de bord, chargé automatiquement par Grafana (aucun clic) |
| `monitoring/prometheus/alerts.yml` | 4 règles d'alerte : API arrêtée, réponses lentes, trop d'erreurs, confiance en baisse |
| `src/monitoring/prediction_log.py` | L'API écrit chaque prédiction dans `logs/predictions.jsonl` (hors de Git) |
| `src/monitoring/features.py` | 5 indicateurs simples par texte : longueur, nombre de mots, longueur moyenne d'un mot, part de `#`/`@`/emojis/chiffres, part de majuscules |
| `src/monitoring/drift_report.py` | Compare les 500 dernières prédictions à 1 000 avis d'entraînement avec Evidently |
| `src/monitoring/simulate_traffic.py` | Simule des utilisateurs : avis Allociné (normal) ou tweets français (drift) |

**Le tableau de bord Grafana** (<http://localhost:3000>, il s'ouvre directement) :

![Tableau de bord Grafana : trafic normal puis tweets](docsEtape/images/grafana_etape8.png)

- **En haut**, l'essentiel en un coup d'œil : l'API est-elle en ligne, quel modèle est servi,
  combien de prédictions, la part d'avis positifs, la confiance moyenne et les alertes
  actives.
- **Trafic et rapidité** : prédictions par minute (positif en bleu, négatif en rouge), temps
  de calcul (médiane et 95e centile).
- **Signaux de drift** : la confiance du modèle (avec le seuil d'alerte en pointillés) et la
  longueur des avis reçus.
- **Santé technique** : requêtes par code HTTP et erreurs.
- **Couleurs** : positif et négatif sont en **bleu et rouge**, pas en vert et rouge, pour
  rester lisibles par les daltoniens. Le rouge vif et le jaune sont réservés aux états
  (erreur, alerte).

**Evidently compare 7 colonnes** entre les avis d'entraînement et les avis reçus :
- les 5 indicateurs de texte, avec le test de Kolmogorov-Smirnov ;
- la répartition positif/négatif, avec un Z-test ;
- **le texte brut lui-même**. Evidently entraîne un petit classifieur qui essaie de deviner
  si un texte vient de l'entraînement ou de la production. S'il y arrive trop bien (score
  ≥ 0,95), les textes ont changé.

Il y a **drift** quand au moins 50 % des colonnes ont dérivé (`monitoring.drift_threshold`
dans `params.yaml`). Le rapport HTML détaille chaque colonne avec ses histogrammes :

![Rapport Evidently sur les tweets : 7 colonnes sur 7 en drift](docsEtape/images/evidently_drift.png)

**L'expérience, avec la vraie API dans Docker :**

| | Trafic normal : 300 avis Allociné (jeu de test) | Drift : 1 000 tweets français |
|---|---|---|
| Précision du modèle | **94,7 %** | **75,1 %** (sur les 675 tweets positifs ou négatifs) |
| Confiance moyenne | 0,943 | 0,715 |
| Prédictions peu sûres (< 0,7) | 2 % | 49 % |
| Longueur médiane (Grafana) | environ 400 caractères | environ 100 caractères |
| Alerte Prometheus `ConfianceEnBaisse` | inactive | **déclenchée** |
| Evidently | **pas de drift** : 0 colonne sur 7 | **drift détecté** : 7 colonnes sur 7 |

Ce qu'il faut retenir :
- Sur les tweets, le modèle **perd 20 points de précision**, alors que l'API reste verte et
  rapide. Sans la surveillance des données, personne ne l'aurait vu.
- En vraie production, on n'aurait **pas** la ligne « précision » (pas de bonnes réponses).
  On l'a ici seulement parce que les données de test sont étiquetées. Les deux signaux
  disponibles en production, **la confiance et le drift**, ont bien donné l'alerte.
- Après le redémarrage de l'API, l'alerte `APIIndisponible` s'est déclenchée pendant le
  chargement de CamemBERT, puis s'est résolue seule. Elle aussi fonctionne.

**Vie privée (RGPD) :** le journal garde le texte des avis, parce qu'Evidently en a besoin.
C'est sans risque ici (avis publics, fichier hors de Git), mais dans une vraie entreprise, il
faudrait limiter la durée de conservation et retirer les données personnelles (noms,
e-mails…) avant de les stocker.

**Tests :** 10 tests de plus (51 au total) :
- les indicateurs de texte, sur un exemple calculé à la main ;
- le journal (ordre, lecture des dernières lignes, chemin réglable) ;
- le sens des verdicts : une p-value **basse** veut dire drift, alors qu'un score de texte
  **haut** veut dire drift ;
- la décision par rapport au seuil ;
- un petit cas réel avec Evidently ;
- l'API écrit bien le journal, et elle répond quand même si l'écriture échoue.

### Étape 9 : réentraîner automatiquement quand les données changent

L'étape 8 **voit** le drift. L'étape 9 **réagit** : un script vérifie le drift, et s'il y en
a, il réentraîne un modèle, le teste, puis le met en production **seulement s'il est
meilleur**.

```
 logs/predictions.jsonl ──► Evidently : drift ? ── non ──► rien à faire
                                  │ oui
                                  ▼
   1. annotation des textes reçus (simulée : vraies étiquettes du jeu de tweets)
                                  ▼
   2. entraînement : avis Allociné d'origine + textes annotés  (run MLflow, tag declencheur=drift)
                                  ▼
   3. évaluation sur 2 tests : avis Allociné  +  tweets jamais envoyés à l'API
                                  ▼
   4. registre : le candidat passe en staging ──► en production seulement s'il respecte la règle
                                  ▼
   5. redémarrage de l'API sur la nouvelle version + nouvelle référence pour Evidently
```

**Les choix importants :**

| Question | Choix | Pourquoi |
|---|---|---|
| Qui donne les bonnes réponses ? | Un annotateur **simulé** : les vraies étiquettes du jeu de tweets (`retrain.annotation_file`) | En entreprise, une équipe annote les textes reçus. Les tweets neutres et les textes inconnus (par exemple les avis du jeu de test) sont écartés : on n'entraîne jamais sur le test |
| Quels textes ? | Tous ceux reçus **depuis le dernier réentraînement** (5 000 au plus) | Les plus anciens ont déjà servi |
| Sur quoi réentraîner ? | Avis Allociné d'origine **+** textes annotés (ceux-ci **et** ceux des réentraînements précédents) **+** cas difficiles (voir plus bas) | Avec seulement des tweets, le modèle « oublierait » les avis de films ; sans les anciennes annotations, il oublierait les tweets appris la fois d'avant |
| Comment le tester ? | Sur **3 tests** : les 4 000 avis Allociné, des tweets **jamais envoyés à l'API** (`retrain.drift_test_file`) et les tests de comportement (phrases piégeuses) | Il doit progresser sur le nouveau sans régresser sur l'ancien |
| Quand le promouvoir ? | Meilleur F1 sur les tweets **et** aucune régression au-delà de la tolérance sur les autres tests : F1 Allociné −0,01 au plus, **aucun** cas difficile de moins (`min_gain`, `max_regression`) | Un garde-fou automatique contre un mauvais modèle ou l'oubli |
| Et le drift ensuite ? | Les textes récents sont enregistrés **avec le modèle** dans MLflow, comme référence supplémentaire | Sinon le drift resterait détecté et relancerait l'entraînement en boucle. Un rollback retire aussi cette référence |

**Ce qui a été ajouté :**

| Fichier | Rôle |
|---|---|
| `src/monitoring/retrain_on_drift.py` | La boucle complète : une vérification, ou `--watch` (une vérification toutes les 30 min) |
| `src/monitoring/pushgateway.py` | Dépose les résultats des tâches ponctuelles (drift, réentraînement) pour Prometheus |
| `src/monitoring/drift_report.py` | Compare le trafic à **chaque** référence connue du modèle et garde la plus proche |
| `docker-compose.yml` | 5e service : le **Pushgateway** (port 9091), lu par Prometheus |
| `monitoring/prometheus/alerts.yml` | 5e alerte : `DriftDetecte` |
| `monitoring/grafana/dashboards/sentiment-api.json` | Rangée « Drift (Evidently) et réentraînement automatique » : part des colonnes en drift, dernier réentraînement promu ou non, F1 sur les tweets (production contre candidat) |
| `params.yaml` (section `retrain`) | Tous les réglages : modèle, fichiers, seuils, tolérance, intervalle |
| `reports/retrain.json` | Résumé du dernier réentraînement : scores, décision et raison |

**Les résultats, avec la vraie plateforme Docker :**

| | Démonstration : baseline (~2 min) | CamemBERT (~1 h 30 sur CPU) |
|---|---|---|
| Textes reçus depuis le dernier réentraînement | 1 450 | 1 839 |
| Textes annotés (tweets positifs ou négatifs) | 723 | 1 226 |
| Textes d'entraînement (avis + tweets) | 20 723 | 4 226 (3 000 avis + 1 226 tweets) |
| F1 sur les tweets de test : production v2 → candidat | 0,758 → 0,666 | 0,758 → **0,825** (+6,7 points) |
| F1 sur les avis Allociné : production v2 → candidat | 0,935 → 0,916 | 0,935 → 0,923 (−1,1 point) |
| Décision automatique | **refusé** : moins bon sur les tweets | **refusé** : baisse sur Allociné de 0,011, au-dessus de la tolérance de 0,010 |

Ce qu'il faut retenir :
- **Le garde-fou fonctionne** : il a refusé deux candidats, pour deux raisons différentes.
  La baseline ne comprend pas mieux les tweets ; CamemBERT les comprend nettement mieux,
  mais perd un peu sur les avis.
- Le refus de CamemBERT se joue **de justesse** (0,011 contre 0,010). Le gain sur les tweets
  étant net, la v6 a été **promue à la main** : c'est une décision humaine, notée dans le
  registre MLflow (tag `decision` de la version 6). Le retour arrière reste possible :
  `python -m src.models.register rollback` remet la v2.
- La baisse sur Allociné vient en partie des réglages : la v2 a été entraînée avec les
  anciens réglages, qui donnaient déjà 0,935 contre 0,930 (voir l'étape 4).

**Après la promotion de la v6 :**

| Trafic envoyé à l'API (v6) | Résultat |
|---|---|
| 500 tweets | **Pas de drift** : 0 colonne sur 7 par rapport à la référence « tweets » de la v6 |
| 300 avis Allociné | **Pas de drift** : 0 colonne sur 7 par rapport aux avis d'entraînement ; précision 95,7 % |

- La précision affichée par le simulateur sur ces 500 tweets (93,7 %) est **trompeuse** :
  ils viennent du même fichier que les tweets annotés, donc le modèle les a déjà vus. Le
  vrai score est celui du test : **F1 0,825**.
- **Un défaut corrigé grâce à ce test :** au début, la nouvelle référence **remplaçait**
  les avis d'entraînement. Les avis Allociné, pourtant bien classés par la v6, donnaient
  alors un drift de 7 colonnes sur 7 : une fausse alerte. Maintenant, Evidently compare le
  trafic à chaque référence que le modèle connaît et retient la plus proche.
- **Limite :** une fenêtre qui **mélange** les deux sources (par exemple 500 tweets puis
  300 avis) ne ressemble à aucune des deux références. Elle est vue comme un drift
  (5 colonnes sur 7). Dans ce cas, le réentraînement attend : les avis Allociné ne sont pas
  annotables, il n'y a donc pas assez de nouveaux textes.

**Tests :** 11 tests de plus (62 au total) :
- l'annotation garde seulement les textes connus, positifs ou négatifs, sans doublon ;
- la règle de promotion : meilleur, pas meilleur, oubli, pas encore de production ;
- une petite baisse sur Allociné, sous la tolérance, est acceptée ;
- le mélange de données garde les avis d'origine et convertit les étiquettes ;
- le journal ne garde que les prédictions reçues après une date ;
- la date du dernier réentraînement est lue dans le rapport ;
- un Pushgateway arrêté ne bloque pas la tâche ;
- le drift est jugé par rapport à la référence la plus proche.

### Étape 10 : intégration continue avec GitHub Actions

À chaque `push` et à chaque *pull request* sur `main`, GitHub lance
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) (le badge en haut de ce README
montre le dernier résultat) :

| Job | Ce qu'il vérifie |
|---|---|
| **Ruff et pytest** | `uv sync --frozen` (versions exactes de `uv.lock`), `ruff format --check`, `ruff check`, puis `pytest -m "not slow"` |
| **Image Docker de l'API** | Construit l'image de l'API avec le `Dockerfile` (sans la publier), avec un cache entre deux runs |

**Les choix :**
- Les tests **lents** (marqueur `slow` : téléchargement et entraînement d'un Transformer)
  sont exclus : la CI doit répondre en quelques minutes.
- La CI n'a besoin **ni des données ni de MLflow** : les tests utilisent de petits jeux
  créés à la volée et des modèles factices.
- Un nouveau push annule le run en cours sur la même branche (`concurrency`).
- On peut aussi la lancer à la main (onglet **Actions → CI → Run workflow**).

### Bonus : tests de comportement (cas difficiles)

En testant l'application, on a vu des erreurs nettes : « Ce film n'est pas mauvais du
tout. » → **négatif à 92 %**, « Bravo, deux heures de ma vie que je ne récupérerai
jamais. » → **positif à 98 %**. Le F1 global (0,92) ne montre pas ce genre d'erreur.

| Fichier | Rôle |
|---|---|
| `data/cas_difficiles/test.yaml` | 50 phrases piégeuses (négations, ironie, contrastes, expressions, style familier) : **jamais** utilisées à l'entraînement |
| `data/cas_difficiles/train.yaml` | 143 autres phrases, formulées autrement, ajoutées au réentraînement (chacune compte 3 fois) |
| `src/models/behavior.py` | Mesure un modèle du registre, catégorie par catégorie, et liste les phrases ratées |
| `tests/test_behavior.py` | Vérifie les fichiers ; aucune phrase de test ne doit se trouver dans l'entraînement |

**Résultat du modèle en production (v6) : 37 cas réussis sur 50 (74 %).**

| Catégorie | Réussite |
|---|---|
| Contrastes (« mais », « malgré ») | 100 % |
| Style familier | 90 % |
| Expressions toutes faites | 80 % |
| Négations | 58 % |
| Ironie | 38 % |

**Ce que ça change dans le réentraînement (étape 9) :**
- un 3e test : un candidat n'est **jamais** promu s'il réussit moins de cas difficiles
  que la production (`retrain.max_regression.comportement: 0.0`) ;
- les textes annotés des réentraînements précédents sont gardés (relus dans MLflow) :
  le modèle n'oublie pas les tweets déjà appris ;
- `--force` réentraîne sans attendre un drift, avec les cas difficiles comme objectif.

```powershell
python -m src.models.behavior                         # tests de comportement de la production
python -m src.monitoring.retrain_on_drift --force     # réentraîner avec les cas difficiles (~1 h 30)
```

### Bonus : une application mobile (React Native)

Le dossier [`mobile/`](mobile/) contient une application Android / iOS (React Native avec
Expo, en TypeScript) qui utilise la même API que l'interface web :
- **Analyser** : saisir un avis et voir le verdict (sentiment, confiance, version du modèle) ;
- **Historique** : les 50 dernières analyses, gardées sur le téléphone ;
- **Réglages** : l'adresse de l'API et un test de connexion (`/health`).

L'API n'a pas changé : une application native n'est pas soumise au CORS des navigateurs.
L'adresse de l'API se règle dans `mobile/.env` (jamais committé) ou dans l'application.
Installation et lancement avec Expo Go : voir [`mobile/README.md`](mobile/README.md).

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
| `src/models/` | Entraînement (baseline, CamemBERT), recherche Optuna (`tune.py`), évaluation, registre (`register.py`) |
| `models/*.json` | Fiches de run : identifiant du run MLflow et adresse du modèle (gérées par DVC) |
| `reports/` | Petits rapports versionnés dans Git : `data_stats.json`, `evaluation.json`, `tuning_*.json`, `comparison.*`, `registry.json` |
| `mlflow.db`, `mlartifacts/` | Base et fichiers du serveur MLflow local (jamais committés) |
| `src/api/` | API FastAPI (`main.py`, `model.py`, `metrics.py`) et interface web (`static/`) |
| `Dockerfile`, `.dockerignore` | L'image Docker de l'API |
| `docker-compose.yml` | Les 5 services : api, mlflow, prometheus, pushgateway, grafana |
| `monitoring/` | Configuration de Prometheus et de Grafana |
| `src/monitoring/` | Surveillance des données : journal des prédictions, indicateurs de texte, rapport Evidently, simulateur de trafic, réentraînement après drift |
| `logs/predictions.jsonl` | Journal des prédictions de l'API (jamais committé) |
| `logs/feedback.jsonl` | Retours « verdict juste ou faux » de l'interface web (jamais committé) |
| `reports/drift.json`, `reports/drift_report.html` | Résumé du dernier rapport de drift (versionné) et rapport complet (hors de Git) |
| `reports/retrain.json` | Résumé du dernier réentraînement automatique : scores et décision (versionné) |
| `tests/` | Tests automatiques |
| `data/` | Les données, **gérées par DVC**, jamais par Git ; sauf `data/cas_difficiles/` (quelques phrases écrites à la main, versionnées dans Git) |
| `dvc-storage/` | Le remote DVC local (copie de sauvegarde des données) |
| `mobile/` | L'application mobile React Native (Expo) qui appelle l'API |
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
python -m uv sync          # crée/met à jour .venv à partir de uv.lock (tout, y compris l'entraînement)
```

Les dépendances sont rangées en trois groupes dans `pyproject.toml` :

| Groupe | Contenu | Où |
|---|---|---|
| (base) | Ce qu'il faut pour **servir** le modèle : torch, transformers, MLflow, FastAPI… | Partout, y compris dans l'image Docker |
| `train` | DVC, Optuna, `datasets`, `accelerate`, matplotlib, Evidently | En local (installé par défaut) |
| `dev` | pytest, ruff, httpx | En local (installé par défaut) |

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
> (§ 4.10) doit être lancé **avant** `dvc repro`.

### 4.4 Entraîner et évaluer les modèles

Avec le serveur MLflow lancé (§ 4.10), les deux façons de faire :

```powershell
dvc repro                               # tout le pipeline, seules les étapes modifiées
dvc repro train_baseline                # une seule étape (et ce dont elle dépend)

python -m src.models.train_baseline     # baseline seule (~2 min avec l'envoi à MLflow)
python -m src.models.train_transformer  # CamemBERT seul (~35 min sur CPU)
python -m src.models.evaluate           # scores sur le jeu de test → reports/evaluation.json
```

Pour aller plus vite pendant les essais, baisse `transformer.max_train_samples` dans
`params.yaml`, par exemple à 500 (environ 10 minutes).

Recherche d'hyperparamètres (étape 4) :

```powershell
dvc repro tune_baseline                 # 30 essais Optuna sur la baseline (~13 min)
dvc repro tune_transformer              # 4 essais Optuna sur CamemBERT (~40 min)
python -m src.models.tune baseline      # même chose sans DVC
dvc repro compare_models                # bonus : 7 algorithmes comparés (~3 min)
```

Ensuite :
1. Lis `reports/tuning_*.json` (ou le run parent `optuna-*` dans MLflow).
2. Recopie les meilleurs réglages dans les sections `baseline` et `transformer` de
   `params.yaml`.
3. Lance `dvc repro` : seuls les entraînements et l'évaluation sont relancés.

Pour comparer les modèles :
- `dvc metrics show` affiche les scores de test dans le terminal ;
- l'interface MLflow les montre aussi. Ouvre l'expérience `allocine-sentiment`, coche les
  deux runs, puis clique sur **Compare**.

Registre de modèles (étape 5). Le serveur MLflow doit être lancé.

```powershell
python -m src.models.register status         # qui est en staging, qui est en production
python -m src.models.register promote 4      # mettre la version 4 en production (décision humaine)
python -m src.models.register rollback       # revenir à la version précédente
python -m src.models.register add-run <ID>   # enregistrer un ancien run MLflow
dvc repro register                           # étape automatique du pipeline
```

Dans l'interface MLflow, l'onglet **Models**, puis `allocine-sentiment`, affiche les
versions, leurs tags et leurs alias.

### 4.5 Lancer l'API et l'interface web (étape 6)

Le serveur MLflow doit tourner (§ 4.10) : l'API y charge le modèle `@production`.

```powershell
uvicorn src.api.main:app --port 8000     # environ 20 s pour charger CamemBERT
```

| Adresse | Ce qu'on y trouve |
|---|---|
| <http://127.0.0.1:8000> | L'interface web |
| <http://127.0.0.1:8000/docs> | Swagger : tester `/predict` à la main (« Try it out ») |
| <http://127.0.0.1:8000/health> | L'état de l'API et la version du modèle |
| <http://127.0.0.1:8000/metrics> | Les métriques Prometheus |

Appeler l'API depuis PowerShell, avec le texte bien encodé en UTF-8 pour les accents :

```powershell
$body = @{ text = "Un chef-d'œuvre, j'ai pleuré à la fin !" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict `
  -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

Pour servir un autre alias sans toucher au code, par exemple le candidat :
`$env:MODEL_ALIAS = "staging"`, puis relancer uvicorn.

### 4.6 Docker : toute la plateforme (étape 7)

Il faut **Docker Desktop**, lancé (la baleine en bas à droite doit indiquer « Engine
running »). La première fois, copier `.env.example` en `.env` est optionnel : sans `.env`,
les valeurs par défaut sont utilisées.

> ⚠️ Arrêter d'abord le serveur MLflow et l'uvicorn lancés à la main (§ 4.5 et § 4.10) :
> Docker utilise les mêmes ports (5000 et 8000) et la même base `mlflow.db`.

```powershell
docker compose up -d --build     # construit l'image de l'API (~7 min la 1re fois) et lance tout
docker compose ps                # état des services : attendre « healthy » pour api (~30 s)
docker compose logs -f api       # journaux de l'API en direct (Ctrl + C pour quitter)
docker compose down              # arrête tout (les données Prometheus et Grafana sont gardées)
```

| Adresse | Service |
|---|---|
| <http://localhost:8000> | L'interface web (et `/docs`, `/health`, `/metrics`) |
| <http://localhost:5000> | MLflow : runs et registre |
| <http://localhost:9090> | Prometheus. Menu **Status**, puis **Target health** : `sentiment-api` doit être **up** |
| <http://localhost:3000> | Grafana (`admin` / `admin` par défaut, ou les valeurs de `.env`) |

Changer le modèle servi :

```powershell
python -m src.models.register promote 4   # déplacer l'alias (MLflow de Docker, port 5000)
docker compose restart api                # l'API recharge le modèle @production
```

Servir un autre alias sans toucher au registre :

```powershell
$env:MODEL_ALIAS = "staging"; docker compose up -d api   # ou MODEL_ALIAS=staging dans .env
Remove-Item Env:MODEL_ALIAS; docker compose up -d api    # revenir à params.yaml
```

Après une modification du code de l'API : `docker compose up -d --build api`.

### 4.7 Surveiller et réentraîner (étapes 8 et 9)

La plateforme Docker doit tourner (§ 4.6).

```powershell
python -m src.monitoring.simulate_traffic normal    # 300 avis Allociné (~2 min 30)
python -m src.monitoring.simulate_traffic drift     # 1 000 tweets français (~5 min)
python -m src.monitoring.drift_report               # Evidently : 500 dernières prédictions
python -m src.monitoring.drift_report --last 200    # ou un autre nombre
```

Puis ouvrir :
- <http://localhost:3000> : le tableau de bord Grafana (rafraîchi toutes les 10 s) ;
- `reports/drift_report.html` : le rapport Evidently, à ouvrir dans le navigateur ;
- <http://localhost:9090/alerts> : l'état des 5 règles d'alerte.

**Démonstration pour le jury, en 10 minutes :**
1. Lancer le trafic `normal`, puis `drift_report` : **pas de drift**.
2. Lancer le trafic `drift` en montrant Grafana : la confiance passe sous le seuil
   pointillé et les avis raccourcissent. Après 2 minutes, la tuile « Alertes actives »
   devient rouge.
3. Relancer `drift_report` : **drift détecté**, 7 colonnes sur 7. Ouvrir le rapport HTML.

Pour repartir d'un journal vide : supprimer `logs/predictions.jsonl` (l'API le recrée).

**Réentraînement automatique (étape 9)**, après avoir envoyé du trafic `drift` :

```powershell
python -m src.monitoring.retrain_on_drift --model baseline   # démonstration (~2 min)
python -m src.monitoring.retrain_on_drift                    # CamemBERT (~1 h 30 sur CPU)
python -m src.monitoring.retrain_on_drift --watch            # mode automatique, toutes les 30 min
python -m src.monitoring.retrain_on_drift --force            # sans drift : objectif = cas difficiles
python -m src.models.behavior                                # tests de comportement de la production
python -m src.models.register promote 6                      # promotion à la main (décision humaine)
python -m src.models.register rollback                       # revenir à la version précédente
docker compose restart api                                   # après une promotion ou un rollback à la main
```

Le résultat s'affiche à la fin (`PROMU` ou `NON PROMU`, avec la raison) et dans
`reports/retrain.json`. Dans Grafana, la rangée « Drift (Evidently) et réentraînement
automatique » montre la décision et les scores ; dans MLflow, le run porte le tag
`declencheur=drift`.

### 4.8 Qualité du code

```powershell
ruff format src tests      # met le code en forme automatiquement
ruff check src tests       # vérifie le style et les erreurs courantes
pytest                     # lance tous les tests (84 tests, ~1 min)
pytest --cov=src           # tests + taux de couverture
pytest tests/test_models.py -v   # un seul fichier de tests, en détail
```

Toujours lancer `ruff format` **puis** `ruff check` **puis** `pytest` avant un commit.

### 4.9 Git : committer proprement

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

### 4.10 MLflow (à partir de l'étape 3)

Dans un **second terminal** (environnement activé), lance le serveur et laisse-le tourner :

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

- L'interface est sur <http://127.0.0.1:5000>. On y trouve les runs, les paramètres, les
  métriques, les matrices de confusion et les modèles.
- L'adresse du serveur est déjà dans `params.yaml` (`mlflow.tracking_uri`).
- La variable `MLFLOW_TRACKING_URI` est donc **optionnelle**. Elle sert seulement à viser un
  autre serveur. Le MLflow de Docker (§ 4.6) écoute sur le même port, il n'y a donc rien à
  changer pour lui :

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
```

Dans chaque run MLflow, on trouve :

| Onglet | Contenu |
|---|---|
| Parameters | Les réglages venant de `params.yaml` (pour un run `optuna-*` : `best_*`) |
| Metrics | `accuracy`, `f1` (validation), `test_accuracy`, `test_f1`, `train_seconds` (et `train_loss` pour CamemBERT) |
| Artifacts | `confusion_matrix.png` (validation), `confusion_matrix_test.png` et le modèle (`model/`) |

### 4.11 Makefile (optionnel)

Le `Makefile` regroupe ces commandes (`make test`, `make repro`, `make up`, `make down`,
`make logs`, `make ps`, `make traffic-normal`, `make drift`, `make retrain-demo`,
`make retrain`…). Il faut installer `make` (`winget install ezwinports.make`). Sans `make`,
utilise les commandes ci-dessus.

### 4.12 Régénérer les PDF de documentation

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
| Entraînement bloqué, ou `Connection refused` sur le port 5000 | Le serveur MLflow n'est pas lancé (§ 4.10) |
| `AttributeError: '_thread.RLock' object has no attribute '_recursion_count'` à la fin d'un script | Sans gravité : bug connu de Python 3.12.0, et le résultat est bon. Pour le faire disparaître : `winget upgrade Python.Python.3.12`, puis `python -m uv sync` |
| `LOAD REPORT … UNEXPECTED lm_head … MISSING classifier` au chargement de CamemBERT | Normal : on remplace la tête « devine le mot » par une tête « positif/négatif », qui est entraînée ensuite |
| `Running stage … is locked` ou `Unable to acquire lock` | Un autre `dvc repro` tourne déjà. Attendre qu'il finisse : ne jamais en lancer deux à la fois |
| `log_model` lent (1 à 2 min) | Normal : MLflow sérialise et envoie le modèle au serveur |
| Entraînement long coupé en route, run MLflow resté « RUNNING » | Le terminal a été fermé ou le PC s'est mis en veille. Garder le terminal ouvert et désactiver la veille pendant `dvc repro`. Relancer `dvc repro` : les étapes déjà finies sont sautées. Supprimer ensuite le run vide dans MLflow (case à cocher, puis **Delete**) |
| `dvc repro -f une_etape` relance **tout** le pipeline (y compris CamemBERT, ~1 h) | `-f` force aussi toutes les étapes en amont. Pour forcer **une seule** étape : `dvc repro -f -s une_etape`. Ajouter `--dry` pour voir ce qui serait lancé sans rien exécuter |
| `/health` répond 503, badge « Modèle indisponible » | Le champ `error` de `/health` donne la raison. Le plus souvent, le serveur MLflow n'était pas lancé au démarrage de l'API : le lancer, puis relancer uvicorn |
| `{"detail": "There was an error parsing the body"}` avec curl | Le terminal n'a pas envoyé le texte en UTF-8 (accents, apostrophe `’`). Utiliser la commande PowerShell du § 4.5, Swagger (`/docs`) ou l'interface web |
| `[Errno 10048] ... address already in use` au lancement d'uvicorn | Une API tourne déjà sur le port 8000. La fermer, ou lancer sur un autre port : `--port 8001` |
| `docker compose` → `failed to connect to the docker API ... dockerDesktopLinuxEngine` | Docker Desktop n'est pas lancé. L'ouvrir depuis le menu Démarrer et attendre « Engine running » |
| `docker compose up` → `Bind for 0.0.0.0:5000 failed: port is already allocated` (ou 8000) | Un MLflow ou un uvicorn lancé à la main tourne encore. Le fermer, ou changer `MLFLOW_PORT` / `API_PORT` dans `.env` |
| `docker compose up` → `bind source path does not exist: .../mlflow.db` | Pas encore de base MLflow (projet tout juste cloné). Lancer d'abord le pipeline avec le MLflow local (§ 4.10 puis `dvc repro`) |
| Conteneur `api` en `unhealthy` | `docker compose logs api` donne la raison (souvent : alias absent du registre). Corriger, puis `docker compose restart api` |
| Grafana : « Invalid username or password » | Le mot de passe a été changé à la 1re connexion, ou `.env` a été modifié après. Il est gardé dans le volume : `docker compose down -v` remet tout à zéro (efface aussi l'historique Prometheus) |
| `drift_report` → « Seulement N prédiction(s) … il en faut au moins 50 » | Le journal est presque vide : envoyer du trafic (§ 4.7) ou utiliser l'interface web, puis relancer |
| Grafana : tuiles « pas de trafic récent » ou graphiques vides | Normal sans trafic : les moyennes portent sur les 2 dernières minutes. Envoyer du trafic (§ 4.7) |
| Alerte `APIIndisponible` juste après `docker compose up` | Normal : l'API ne répond pas pendant le chargement de CamemBERT (~30 s à 1 min). L'alerte se résout seule |
| `RuntimeError: Dataset scripts are no longer supported` | Le jeu de tweets utilise un ancien format de `datasets`. Le simulateur lit directement le fichier JSONL du dépôt (`monitoring.drift_dataset_file`) : ne pas utiliser `load_dataset` dessus |
| `retrain_on_drift` → « Il en faut au moins 100 : pas de réentraînement » | Pas assez de textes annotables reçus depuis le dernier réentraînement (les avis Allociné ne le sont pas). Envoyer du trafic `drift`, puis relancer |
| `retrain_on_drift` → `NON PROMU` | Le garde-fou a refusé le candidat (raison affichée). Il reste en staging : `python -m src.models.register promote N` pour le promouvoir quand même, puis `docker compose restart api` |
| `Redémarrage impossible` à la fin du réentraînement | La commande `docker` n'est pas accessible depuis ce terminal. Lancer `docker compose restart api` à la main |
| Les runs Optuna encombrent la liste MLflow | Dans l'interface, cliquer sur le **+** à gauche d'un run `optuna-*` pour déplier ses essais, ou filtrer avec `attributes.run_name LIKE 'optuna%'` |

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
