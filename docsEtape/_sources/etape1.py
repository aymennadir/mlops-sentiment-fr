"""Génère docsEtape/Etape1_Initialisation.pdf."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from reportlab.graphics.shapes import Drawing, Line  # noqa: E402
from reportlab.lib.colors import white  # noqa: E402
from reportlab.platypus import Spacer  # noqa: E402

from style import (  # noqa: E402
    AMBER, AMBER_LIGHT, BLUE, BLUE_LIGHT, BORDER, CONTENT_W, GREEN, GREY, GREY_LIGHT, NAVY,
    TEAL, TEAL_LIGHT, VIOLET, VIOLET_LIGHT, arrow, box, build, bullets, callout, code, cover,
    dot, figure, h1, h2, kpis, label, p, table,
)

OUT = Path(__file__).resolve().parents[1] / "Etape1_Initialisation.pdf"
W = CONTENT_W


# --- Schémas -----------------------------------------------------------------
def fig_roadmap() -> Drawing:
    d = Drawing(W, 118)
    phases = [
        ("A. Fondations\nÉtapes 1 – 2\nGit · uv · DVC\npipeline de données", True),
        ("B. Modélisation\nÉtapes 3 – 5\nbaseline · CamemBERT\nOptuna · registre", False),
        ("C. Service\nÉtapes 6 – 7\nAPI FastAPI\ndocker-compose", False),
        ("D. Monitoring\nÉtapes 8 – 9\nPrometheus · Grafana\nEvidently · drift", False),
        ("E. CI & doc\nÉtapes 10 – 11\nGitHub Actions\nREADME final", False),
    ]
    gap = 14
    bw = (W - 4 * gap) / 5
    for i, (txt, active) in enumerate(phases):
        x = i * (bw + gap)
        box(d, x, 34, bw, 76, txt,
            fill=TEAL_LIGHT if active else GREY_LIGHT,
            stroke=TEAL if active else BORDER,
            color=TEAL if active else NAVY, size=8.4)
        if i < 4:
            arrow(d, x + bw + 2, 72, x + bw + gap - 2, 72)
    # repère "on est ici"
    d.add(Line(bw / 2, 33, bw / 2, 22, strokeColor=TEAL, strokeWidth=1.2))
    box(d, 0, 2, bw * 1.55, 20, "Étape 1 terminée (ce document)", fill=TEAL, stroke=TEAL,
        color=GREY_LIGHT, size=8)
    return d


def fig_pillars() -> Drawing:
    d = Drawing(W, 150)
    pillars = [
        ("Code\nversionné par Git\nsrc/, tests/", BLUE, BLUE_LIGHT),
        ("Données\nversionnées par DVC\ndata/ (étape 2)", VIOLET, VIOLET_LIGHT),
        ("Paramètres\nparams.yaml\nhyperparamètres, seuils", AMBER, AMBER_LIGHT),
        ("Environnement\nuv.lock + Python 3.11\nversions exactes", TEAL, TEAL_LIGHT),
    ]
    gap = 16
    bw = (W - 3 * gap) / 4
    rw, rx = 250, (W - 250) / 2
    for i, (txt, c, bg) in enumerate(pillars):
        x = i * (bw + gap)
        box(d, x, 88, bw, 56, txt, fill=bg, stroke=c, color=c)
        arrow(d, x + bw / 2, 87, rx + rw * (i + 0.5) / 4, 50, color=c)
    box(d, rx, 6, rw, 42, "Expérience reproductible\nmêmes entrées  =  même modèle, chez tous",
        fill=NAVY, stroke=NAVY, color=TEAL_LIGHT, size=9.5, sub_color=GREY_LIGHT)
    return d


def fig_env() -> Drawing:
    d = Drawing(W, 118)
    bw, gap = 130, (W - 3 * 130) / 2
    xs = [0, bw + gap, 2 * (bw + gap)]
    box(d, xs[0], 56, bw, 56, "pyproject.toml\nce que l'on veut\n(dépendances + contraintes)",
        fill=BLUE_LIGHT, stroke=BLUE, color=BLUE)
    box(d, xs[1], 56, bw, 56, "uv.lock\nce que l'on obtient\n219 paquets, versions exactes",
        fill=AMBER_LIGHT, stroke=AMBER, color=AMBER)
    box(d, xs[2], 56, bw, 56, ".venv\nenvironnement isolé\nPython 3.11.18",
        fill=TEAL_LIGHT, stroke=TEAL, color=TEAL)
    arrow(d, xs[0] + bw + 3, 84, xs[1] - 3, 84, label="uv lock", color=NAVY)
    arrow(d, xs[1] + bw + 3, 84, xs[2] - 3, 84, label="uv sync", color=NAVY)
    sw = 118
    cx = xs[1] + bw / 2
    box(d, cx - sw - 6, 4, sw, 30, "PyPI\npaquets Python publics", size=8)
    box(d, cx + 6, 4, sw, 30, "Index PyTorch CPU\ntorch sans CUDA", size=8)
    arrow(d, cx - sw / 2 - 6, 35, cx - 20, 55)
    arrow(d, cx + sw / 2 + 6, 35, cx + 20, 55)
    return d


def fig_git_dvc() -> Drawing:
    d = Drawing(W, 210)
    box(d, 0, 112, W, 94, "", fill=GREY_LIGHT, stroke=BORDER, dashed=True)
    label(d, 10, 194, "Dossier de travail (ton PC)", size=8.5, color=GREY, font="Segoe-Bold",
          anchor="start")
    lw = 215
    rx = W - 15 - lw
    box(d, 15, 122, lw, 62, "Code & configuration (petits fichiers)\nsrc/, tests/, params.yaml\n"
        "dvc.yaml, dvc.lock, fichiers .dvc", fill=BLUE_LIGHT, stroke=BLUE, color=BLUE)
    box(d, rx, 122, lw, 62, "Données & modèles (gros fichiers)\ndata/, models/\n"
        "jamais dans Git", fill=VIOLET_LIGHT, stroke=VIOLET, color=VIOLET)
    # Git
    gw = 165
    box(d, 15, 8, gw, 60, "Git\nhistorique du code\net des empreintes (hash)",
        fill=white, stroke=BLUE, color=BLUE)
    arrow(d, 15 + gw / 2, 121, 15 + gw / 2, 69, color=BLUE, label="git commit", label_pos="right")
    # DVC
    cw = (lw - 14) / 2
    box(d, rx, 8, cw, 60, "Cache DVC\n.dvc/cache\n(local)", fill=white, stroke=VIOLET,
        color=VIOLET)
    box(d, rx + cw + 14, 8, cw, 60, "Remote DVC\ndvc-storage/\n« localstore »",
        fill=white, stroke=VIOLET, color=VIOLET)
    arrow(d, rx + cw / 2, 121, rx + cw / 2, 69, color=VIOLET, label="dvc add / repro",
          label_pos="right")
    arrow(d, rx + cw + 1, 38, rx + cw + 13, 38, color=VIOLET)
    label(d, rx + cw + 7, 72, "dvc push", size=7.6, font="Segoe-Italic")
    # lien hash
    arrow(d, 15 + gw + 2, 38, rx - 2, 38, color=GREY, dashed=True)
    label(d, (15 + gw + rx) / 2, 43, "le hash", size=7.4, font="Segoe-Italic")
    label(d, (15 + gw + rx) / 2, 27, "pointe vers", size=7.4, font="Segoe-Italic")
    return d


def fig_timeline() -> Drawing:
    d = Drawing(W, 112)
    commits = [
        ("c70352d", "structure du dépôt"),
        ("9937869", "environnement uv"),
        ("3b44ed7", "fins de ligne LF"),
        ("c09cc35", "initialisation DVC"),
        ("2354391", "params.yaml + config"),
        ("baa308d", "Makefile + .env.example"),
    ]
    x0, x1, y = 55, W - 62, 56
    d.add(Line(x0 - 20, y, x1 + 20, y, strokeColor=BORDER, strokeWidth=2))
    step = (x1 - x0) / (len(commits) - 1)
    for i, (h, msg) in enumerate(commits):
        x = x0 + i * step
        up = i % 2 == 0
        d.add(Line(x, y, x, y + (14 if up else -14), strokeColor=BORDER, strokeWidth=1))
        dot(d, x, y, color=TEAL if i < len(commits) - 1 else GREEN)
        ty = y + 22 if up else y - 26
        label(d, x, ty, h, size=8, color=NAVY, font="Mono-Bold")
        label(d, x, ty + (11 if up else -11), msg, size=8, color=GREY)
    label(d, x0 - 22, y - 12, "main", size=7.5, color=GREY, font="Segoe-Italic", anchor="start")
    return d


def fig_config() -> Drawing:
    d = Drawing(W, 160)
    lw = 108
    box(d, 0, 92, lw, 56, "params.yaml\nversionné dans Git\nce qui change le modèle",
        fill=AMBER_LIGHT, stroke=AMBER, color=AMBER)
    box(d, 0, 12, lw, 56, ".env (non versionné)\nmodèle : .env.example\nURL, mots de passe",
        fill=GREY_LIGHT, stroke=GREY, color=NAVY)
    cx, cw = 178, 122
    box(d, cx, 52, cw, 56, "src/config.py\nload_params()\nsurchargeable : PARAMS_PATH",
        fill=TEAL_LIGHT, stroke=TEAL, color=TEAL)
    box(d, cx, 124, cw, 30, "dvc.yaml (étape 2)\nrelance si un param change", size=8,
        fill=VIOLET_LIGHT, stroke=VIOLET, color=VIOLET)
    arrow(d, lw + 2, 125, cx - 2, 139, color=VIOLET)
    arrow(d, lw + 2, 115, cx - 2, 90, color=AMBER, label="lu par", label_pos="below")
    arrow(d, lw + 2, 40, cx - 2, 66, color=GREY)
    label(d, (lw + cx) / 2 + 10, 30, "variables d'env.", size=7.6, font="Segoe-Italic")
    mods = ["src/data (étape 2)", "src/models (étapes 3 – 5)", "src/api (étape 6)",
            "src/monitoring (étapes 8 – 9)"]
    mx, mw, mh = W - 140, 140, 26
    for i, m in enumerate(mods):
        my = 124 - i * 36
        box(d, mx, my, mw, mh, m, size=8.2)
        arrow(d, cx + cw + 2, 80, mx - 2, my + mh / 2, color=TEAL)
    return d


# --- Contenu -----------------------------------------------------------------
def story() -> list:
    s: list = [
        cover(
            "ÉTAPE 1 SUR 11  ·  PHASE A : FONDATIONS",
            "Initialisation du projet",
            "Dépôt Git, environnement Python, DVC, configuration centralisée et outillage qualité",
            "Projet MLOps · Classification de sentiment d'avis Allociné · 23 novembre 2026",
        ),
        Spacer(1, 16),
        h2("En bref"),
        p("Cette première étape ne contient pas encore de machine learning. Elle pose les "
          "<b>fondations</b> qui rendront toutes les étapes suivantes <b>reproductibles</b>, "
          "<b>traçables</b> et <b>propres</b> : un dépôt Git bien configuré, un environnement "
          "Python verrouillé, DVC prêt à versionner les données, un fichier de paramètres "
          "unique et des outils de qualité (lint et tests)."),
        Spacer(1, 4),
        kpis([
            ("3.11.18", "version de Python<br/>isolée par uv"),
            ("219", "paquets verrouillés<br/>dans uv.lock"),
            ("5 / 5", "tests réussis<br/>couverture 100 %"),
            ("6", "commits atomiques<br/>sur main"),
        ]),
        Spacer(1, 10),
        h2("Où en est-on dans le projet ?"),
        p("Le projet est découpé en 11 étapes regroupées en 5 phases. L'étape 1 ouvre la "
          "phase A, avant le pipeline de données de l'étape 2."),
        figure(fig_roadmap(), "Figure 1 : feuille de route du projet, l'étape 1 est la "
               "première brique de la phase A."),

        h1("1. Pourquoi une étape d'initialisation ?"),
        p("En MLOps, un modèle n'est utile que si l'on sait <b>le reproduire</b> : refaire "
          "exactement le même entraînement, sur une autre machine, six mois plus tard, ou dans "
          "la CI. Pour cela, quatre éléments doivent être figés et versionnés. L'étape 1 met "
          "en place un outil pour chacun d'eux."),
        callout("À retenir", "Si un seul pilier manque (par exemple une version de "
                "bibliothèque différente), le même code peut donner un modèle différent. "
                "C'est exactement ce que l'étape 1 empêche.", "why"),
        figure(fig_pillars(), "Figure 2 : les quatre piliers de la reproductibilité et "
               "l'outil qui garantit chacun d'eux."),

        h1("2. L'environnement Python avec uv"),
        h2("Ce qui a été fait"),
        *bullets([
            "Installation de <b>uv</b> (0.13.9), un gestionnaire de paquets et d'environnements "
            "Python très rapide qui remplace à la fois <i>pip</i>, <i>venv</i> et <i>pyenv</i>.",
            "Le cahier des charges impose <b>Python 3.11</b> alors que la machine avait Python "
            "3.12. uv a installé <b>Python 3.11.18</b> à part, <b>sans toucher</b> au 3.12 "
            "existant. Le fichier <font face='Mono'>.python-version</font> fixe ce choix.",
            "Toutes les dépendances sont déclarées dans <font face='Mono'>pyproject.toml</font>, "
            "puis résolues dans <font face='Mono'>uv.lock</font>, qui fige la version exacte "
            "des 219 paquets.",
        ]),
        figure(fig_env(), "Figure 3 : de la déclaration des dépendances à l'environnement "
               "installé."),
        h2("Les dépendances principales"),
        table([
            ["Rôle", "Bibliothèques", "Version installée"],
            ["Données", "datasets, pandas, pyarrow", "datasets 5.2 · pandas 2.3.3"],
            ["ML classique", "scikit-learn", "1.9.1"],
            ["Deep learning", "torch (CPU), transformers, sentencepiece", "torch 2.15 · "
             "transformers 5.24"],
            ["Suivi & registre", "mlflow", "3.18.0"],
            ["Optimisation", "optuna", "5.1.0"],
            ["Versionnage données", "dvc", "3.67.1"],
            ["API", "fastapi, uvicorn, pydantic, prometheus-client", "fastapi 0.165"],
            ["Monitoring", "evidently", "0.7.23"],
            ["Dev (qualité)", "pytest, pytest-cov, httpx, ruff", "pytest 9.2"],
        ], [0.22, 0.46, 0.32]),
        Spacer(1, 10),
        callout("Pourquoi PyTorch « CPU » ?", "Sous Linux (Docker, GitHub Actions), le torch "
                "standard embarque CUDA, soit environ 2 Go de plus. Le GPU de la machine "
                "(MX350, 2 Go) est trop faible pour du fine-tuning : on entraîne sur CPU. "
                "<font face='Mono'>pyproject.toml</font> force donc l'index "
                "<font face='Mono'>download.pytorch.org/whl/cpu</font> pour torch, ce qui "
                "allège les images Docker et la CI.", "why"),
        callout("Problème rencontré : evidently incompatible avec pandas 3", [
            "<b>Symptôme :</b> <font face='Mono'>import evidently</font> échouait avec "
            "<font face='Mono'>ImportError: cannot import name 'infer_dtype_from_object'</font>.",
            "<b>Cause :</b> uv avait installé pandas 3.1.1. Or evidently 0.7.23 utilise une "
            "fonction interne de pandas supprimée dans la version 3.",
            "<b>Solution :</b> contrainte <font face='Mono'>pandas&gt;=2.2,&lt;3</font> dans "
            "<font face='Mono'>pyproject.toml</font>, donc pandas 2.3.3. Tous les imports "
            "passent ensuite. C'est l'intérêt d'un lockfile : la correction est figée pour "
            "tout le monde.",
        ], "bug"),

        h1("3. La structure du dépôt"),
        p("L'arborescence suit celle demandée dans le cahier des charges. Chaque dossier de "
          "<font face='Mono'>src/</font> est un module Python, vide pour l'instant, qui sera "
          "rempli à l'étape correspondante."),
        code("""
.
├── .dvc/                  configuration DVC (config, .gitignore)
├── .github/workflows/     CI GitHub Actions            (étape 10)
├── data/                  données, gérées par DVC      (étape 2)
├── docsEtape/             documentation PDF de chaque étape
├── monitoring/            config Prometheus / Grafana  (étape 8)
├── src/
│   ├── config.py          chargement de params.yaml
│   ├── data/              téléchargement, nettoyage, split
│   ├── models/            baseline, Transformer, évaluation, registre
│   ├── api/               API FastAPI
│   └── monitoring/        drift Evidently, réentraînement
├── tests/                 tests pytest
├── .env.example           modèle de variables d'environnement
├── .gitattributes         fins de ligne LF
├── .gitignore             ce que Git ne doit jamais suivre
├── .python-version        3.11
├── Makefile               commandes du projet
├── params.yaml            TOUS les paramètres
├── pyproject.toml         dépendances + config ruff / pytest
├── uv.lock                versions exactes
└── README.md
"""),

        h1("4. Git : historique propre et sans secrets"),
        h2("Les fichiers de configuration Git"),
        table([
            ["Fichier", "Rôle"],
            [".gitignore", "Exclut l'environnement (<font face='Mono'>.venv/</font>), les "
             "caches, les <b>secrets</b> (<font face='Mono'>.env</font>), les artefacts "
             "MLflow locaux et le remote DVC. Les sorties de DVC (données, modèles) sont "
             "ignorées automatiquement par DVC lui-même."],
            [".gitattributes", "Force les fins de ligne <b>LF</b>. Windows utilise CRLF, ce qui "
             "casse les scripts shell dans Docker et provoque de faux diffs. La règle "
             "<font face='Mono'>* text=auto eol=lf</font> règle le problème."],
        ], [0.2, 0.8], mono_cols=(0,)),
        Spacer(1, 8),
        h2("Des commits atomiques"),
        p("Chaque commit fait <b>une seule chose</b> et son message suit la convention "
          "<i>Conventional Commits</i> (<font face='Mono'>chore</font> pour l'outillage, "
          "<font face='Mono'>build</font> pour l'environnement, <font face='Mono'>feat</font> "
          "pour une fonctionnalité). L'historique se lit comme un journal, et on peut annuler "
          "un changement précis sans toucher au reste."),
        figure(fig_timeline(), "Figure 4 : les 6 commits de l'étape 1 sur la branche main."),

        h1("5. DVC : versionner les données sans alourdir Git"),
        p("Git est fait pour du texte léger. Un jeu de données de plusieurs centaines de Mo "
          "le rendrait lent et inutilisable. <b>DVC</b> (Data Version Control) résout ce "
          "problème : les gros fichiers partent dans un <b>stockage séparé</b>, et Git ne "
          "garde qu'une petite <b>empreinte</b> (un hash) qui identifie la version exacte "
          "des données."),
        figure(fig_git_dvc(), "Figure 5 : Git versionne le code et les empreintes, DVC stocke "
               "les gros fichiers."),
        h2("Configuration réalisée"),
        code("""
$ dvc init
$ dvc config core.autostage true        # les fichiers DVC modifiés sont ajoutés à Git
$ dvc config core.analytics false       # pas de télémétrie envoyée
$ dvc remote add -d localstore dvc-storage

# résultat : .dvc/config
[core]
    autostage = true
    remote = localstore
    analytics = false
['remote "localstore"']
    url = ../dvc-storage
"""),
        callout("Pourquoi un remote local ?", "Le remote est un simple dossier "
                "(<font face='Mono'>dvc-storage/</font>, ignoré par Git) qui <b>simule</b> un "
                "stockage distant. Les commandes sont les mêmes qu'avec S3 ou MinIO "
                "(<font face='Mono'>dvc push</font>, <font face='Mono'>dvc pull</font>). "
                "Passer plus tard à MinIO ne demandera qu'un changement d'URL. Le dossier "
                "<font face='Mono'>data/</font> est encore vide : les données arrivent à "
                "l'étape&nbsp;2.", "info"),

        h1("6. Une configuration centralisée"),
        p("Règle du projet : <b>aucune valeur en dur dans le code</b>. Tout ce qui peut "
          "changer est rangé à l'un de ces deux endroits :"),
        *bullets([
            "<font face='Mono'>params.yaml</font> : tout ce qui <b>influence le modèle</b> "
            "(tailles d'échantillon, hyperparamètres, seuil de drift). Il est versionné dans "
            "Git et suivi par DVC.",
            "<font face='Mono'>.env</font> : tout ce qui <b>dépend de la machine</b> ou est "
            "<b>secret</b> (URL de MLflow, mot de passe Grafana). Il n'est <b>jamais "
            "committé</b>. Seul le modèle <font face='Mono'>.env.example</font> l'est.",
        ]),
        figure(fig_config(), "Figure 6 : circulation de la configuration dans le projet."),
        h2("Contenu de params.yaml"),
        table([
            ["Section", "Ce qu'elle règle", "Valeurs clés"],
            ["seed", "Graine aléatoire globale", "42"],
            ["data", "Source et sous-échantillonnage", "tblard/allocine · 20 000 / 2 000 / "
             "4 000 avis"],
            ["labels", "Correspondance des classes", "0 = négatif, 1 = positif"],
            ["baseline", "TF-IDF + régression logistique", "50 000 features, bigrammes, C = 1"],
            ["transformer", "Fine-tuning CPU", "camembert-base, 128 tokens, 3 000 avis, "
             "1 epoch"],
            ["optuna", "Espaces de recherche", "30 essais baseline, 4 essais Transformer"],
            ["mlflow", "Expérience et nom du modèle", "allocine-sentiment"],
            ["registry", "Promotion du meilleur modèle", "métrique F1, aliases staging / "
             "production"],
            ["monitoring", "Détection de drift", "seuil 0.5, tweets FR comme autre "
             "distribution"],
        ], [0.17, 0.38, 0.45], mono_cols=(0,)),
        Spacer(1, 10),
        h2("Le chargeur src/config.py"),
        code('''
def load_params(path: str | Path | None = None) -> dict[str, Any]:
    """Charge et renvoie les paramètres YAML sous forme de dictionnaire."""
    params_path = Path(path) if path is not None else get_params_path()
    if not params_path.is_file():
        raise FileNotFoundError(f"Fichier de paramètres introuvable : {params_path}")
    ...
'''),
        p("Le chemin peut être remplacé par la variable <font face='Mono'>PARAMS_PATH</font> : "
          "pratique pour les tests ou pour lancer une variante sans modifier le fichier."),

        h1("7. Qualité du code : ruff et pytest"),
        h2("ruff : lint et formatage"),
        p("<b>ruff</b> vérifie le style et détecte les erreurs courantes en quelques "
          "millisecondes. Règles activées : erreurs pyflakes et pycodestyle (E, F, W), tri "
          "des imports (I), bugs probables (B), syntaxe moderne (UP), simplifications (SIM) "
          "et nommage (N). Lignes de 100 caractères maximum."),
        callout("Corrections faites pendant la vérification", [
            "<b>I001, imports mal triés :</b> ruff ne reconnaissait pas le paquet "
            "<font face='Mono'>src</font> comme interne au projet. Correction : "
            "<font face='Mono'>src = [\".\"]</font> dans la config ruff.",
            "<b>SIM300, condition « Yoda » :</b> <font face='Mono'>REQUIRED &lt;= keys</font> "
            "réécrit en <font face='Mono'>keys &gt;= REQUIRED</font>, plus lisible.",
            "<b>Formatage :</b> un ensemble Python réécrit sur plusieurs lignes par "
            "<font face='Mono'>ruff format</font>.",
        ], "warn"),
        h2("pytest : les premiers tests"),
        table([
            ["Test", "Ce qu'il vérifie"],
            ["test_params_yaml_contains_all_sections", "Les 9 sections attendues existent"],
            ["test_data_split_sizes_are_positive", "Les tailles train / val / test sont > 0"],
            ["test_params_path_env_override", "PARAMS_PATH remplace bien le fichier par défaut"],
            ["test_missing_params_file_raises", "Fichier absent : FileNotFoundError explicite"],
            ["test_non_mapping_yaml_raises", "YAML qui n'est pas un dictionnaire : ValueError"],
        ], [0.52, 0.48], mono_cols=(0,)),
        Spacer(1, 6),
        p("Un marqueur <font face='Mono'>slow</font> est déclaré pour les futurs tests lents "
          "(téléchargement, entraînement du Transformer). La CI pourra les exclure."),

        h1("8. Le Makefile : une commande par action"),
        p("Le Makefile donne des raccourcis courts et documentés. Il sera enrichi à chaque "
          "étape (entraînement, API, Docker, drift)."),
        table([
            ["Commande", "Action"],
            ["make help", "Liste toutes les commandes disponibles"],
            ["make install", "Installe Python 3.11 et toutes les dépendances"],
            ["make lint", "ruff check + vérification du formatage"],
            ["make format", "Corrige et formate automatiquement"],
            ["make test", "Tests rapides avec rapport de couverture"],
            ["make test-all", "Tous les tests, y compris les lents"],
            ["make repro / dag", "Exécute ou affiche le pipeline DVC"],
            ["make push / pull", "Envoie ou récupère les données sur le remote DVC"],
            ["make mlflow-ui", "Lance un serveur MLflow local sur le port 5000"],
            ["make clean", "Supprime les caches Python, pytest et ruff"],
        ], [0.3, 0.7], mono_cols=(0,)),

        h1("9. Vérification finale"),
        p("Résultats des commandes de vérification lancées à la fin de l'étape :"),
        code("""
$ uv run ruff check src tests
All checks passed!

$ uv run ruff format --check src tests
8 files already formatted

$ uv run pytest -m "not slow" --cov=src
tests/test_config.py .....                                  [100%]
Name                Stmts   Miss  Cover
src/config.py          18      0   100%
5 passed in 0.24s

$ uv run dvc doctor
DVC version: 3.67.1 (pip)
Platform: Python 3.11.18 on Windows
Repo: dvc, git

$ git status
(rien à committer, arbre de travail propre)
"""),
        callout("Étape 1 validée", "Environnement fonctionnel, tous les imports OK, lint "
                "propre, 5 tests sur 5 réussis, DVC opérationnel, historique Git propre.", "ok"),

        h1("10. Points d'attention et suite"),
        table([
            ["Point", "Impact", "Solution proposée"],
            ["uv absent du PATH", "Il faut taper <font face='Mono'>python -m uv</font> au lieu "
             "de <font face='Mono'>uv</font>", "<font face='Mono'>winget install "
             "astral-sh.uv</font>"],
            ["make non installé", "Les cibles du Makefile ne se lancent pas directement",
             "<font face='Mono'>winget install ezwinports.make</font>, ou lancer les commandes "
             "à la main"],
            ["Projet dans OneDrive", "Synchronisation du .venv, des caches DVC et MLflow : "
             "lenteurs, fichiers verrouillés", "Déplacer le dossier hors de OneDrive si des "
             "lenteurs apparaissent"],
        ], [0.22, 0.4, 0.38]),
        Spacer(1, 12),
        h2("Prochaine étape : le pipeline de données (étape 2)"),
        *bullets([
            "Téléchargement du dataset Allociné depuis Hugging Face.",
            "Nettoyage (avis trop courts ou trop longs, doublons) et sous-échantillonnage "
            "stratifié.",
            "Découpage train / validation / test, sauvegarde en Parquet.",
            "Stage <font face='Mono'>prepare</font> dans <font face='Mono'>dvc.yaml</font>, "
            "reproductible avec <font face='Mono'>dvc repro</font>, puis "
            "<font face='Mono'>dvc push</font> vers le remote local.",
            "Tests du module <font face='Mono'>src/data</font>.",
        ]),

        h1("Glossaire"),
        table([
            ["Terme", "Définition"],
            ["uv", "Gestionnaire Python ultra-rapide : versions de Python, environnements "
             "virtuels et dépendances."],
            ["Lockfile (uv.lock)", "Fichier qui fige la version exacte de chaque paquet, y "
             "compris les dépendances indirectes."],
            ["DVC", "Data Version Control : versionne données et modèles à côté de Git, et "
             "décrit le pipeline (dvc.yaml)."],
            ["Remote DVC", "Stockage où DVC envoie les gros fichiers (dossier local, S3, "
             "MinIO…)."],
            ["Hash / empreinte", "Identifiant unique calculé à partir du contenu d'un fichier "
             "(MD5 pour DVC)."],
            ["Lint", "Analyse statique du code pour détecter erreurs et écarts de style."],
            ["Couverture", "Pourcentage de lignes de code exécutées par les tests."],
            ["Commit atomique", "Commit qui contient un seul changement logique, facile à "
             "relire et à annuler."],
        ], [0.25, 0.75]),
    ]
    return s


if __name__ == "__main__":
    build(OUT, story(), "Étape 1 · Initialisation", "Étape 1 : Initialisation du projet")
    print(f"PDF généré : {OUT}")
