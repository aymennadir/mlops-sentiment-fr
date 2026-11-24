"""Génère docsEtape/Etape2_Pipeline_Donnees.pdf."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from reportlab.graphics.shapes import Drawing, Line, Rect  # noqa: E402
from reportlab.lib.colors import white  # noqa: E402
from reportlab.platypus import Spacer  # noqa: E402

from style import (  # noqa: E402
    AMBER, AMBER_LIGHT, BLUE, BLUE_LIGHT, BORDER, CONTENT_W, GREEN, GREEN_LIGHT, GREY,
    GREY_LIGHT, NAVY, TEAL, TEAL_LIGHT, VIOLET, VIOLET_LIGHT, arrow, box, build, bullets,
    callout, code, cover, dot, figure, h1, h2, kpis, label, p, roadmap, table,
)

OUT = Path(__file__).resolve().parents[1] / "Etape2_Pipeline_Donnees.pdf"
W = CONTENT_W


# --- Schémas -----------------------------------------------------------------
def fig_pipeline() -> Drawing:
    d = Drawing(W, 132)
    y, h = 62, 62
    items = [  # (largeur, texte, fond, bord, couleur titre)
        (84, "Hugging Face\ntblard/allocine\n200 000 avis", GREY_LIGHT, BORDER, NAVY),
        (70, "stage\ndownload", VIOLET_LIGHT, VIOLET, VIOLET),
        (84, "data/raw/\n3 fichiers Parquet\n70 Mo", BLUE_LIGHT, BLUE, BLUE),
        (98, "stage prepare\n1. nettoyer\n2. anti-fuite\n3. échantillonner", VIOLET_LIGHT, VIOLET,
         VIOLET),
        (92, "data/processed/\ntrain · val · test\n26 000 avis · 9 Mo", TEAL_LIGHT, TEAL, TEAL),
    ]
    gap = (W - sum(i[0] for i in items)) / (len(items) - 1)
    x = 0.0
    xs = []
    for i, (w, txt, bg, st, col) in enumerate(items):
        box(d, x, y, w, h, txt, fill=bg, stroke=st, color=col, size=8.4)
        xs.append((x, w))
        if i < len(items) - 1:
            arrow(d, x + w + 2, y + h / 2, x + w + gap - 2, y + h / 2)
        x += w + gap
    # métriques
    px, pw = xs[3]
    box(d, px, 6, pw, 34, "reports/\ndata_stats.json", fill=AMBER_LIGHT, stroke=AMBER,
        color=AMBER, size=8)
    arrow(d, px + pw / 2, y - 1, px + pw / 2, 41, color=AMBER)
    label(d, px + pw / 2 + 5, 48, "métriques", size=7.4, font="Segoe-Italic", anchor="start")
    label(d, xs[1][0] + xs[1][1] / 2, y + h + 6, "python -m src.data.download", size=7,
          font="Mono", color=GREY)
    label(d, xs[3][0] + xs[3][1] / 2, y + h + 6, "python -m src.data.prepare", size=7,
          font="Mono", color=GREY)
    return d


def fig_funnel() -> Drawing:
    d = Drawing(W, 124)
    rows = [
        ("Avis bruts", 200_000, "3 splits officiels Allociné", GREY),
        ("Après nettoyage", 199_219, "− 781 : 156 trop courts, 625 doublons", BLUE),
        ("Après anti-fuite", 199_174, "− 45 avis présents dans 2 splits", VIOLET),
        ("Échantillon final", 26_000, "20 000 train · 2 000 val · 4 000 test", TEAL),
    ]
    lx, bx, bmax = 0, 112, 250
    for i, (name, n, note, col) in enumerate(rows):
        y = 96 - i * 31
        label(d, lx, y + 7, name, size=8.8, color=NAVY, font="Segoe-Bold", anchor="start")
        bw = bmax * n / 200_000
        d.add(Rect(bx, y, bw, 22, fillColor=col, strokeColor=None, rx=3, ry=3))
        txt = f"{n:,}".replace(",", " ")
        inside = bw > 60
        label(d, bx + (bw - 6 if inside else bw + 5), y + 7, txt, size=8.6,
              color=white if inside else NAVY, font="Segoe-Bold",
              anchor="end" if inside else "start")
        label(d, bx + bmax + 12, y + 7, note, size=8, color=GREY, anchor="start")
    return d


def fig_leakage() -> Drawing:
    d = Drawing(W, 96)
    bw, y, h = 112, 8, 52
    xs = [0, (W - bw) / 2, W - bw]
    box(d, xs[0], y, bw, h, "train\n159 370 avis nettoyés\n− 33 avis", fill=BLUE_LIGHT,
        stroke=BLUE, color=BLUE)
    box(d, xs[1], y, bw, h, "val\n19 935 avis nettoyés\n− 12 avis", fill=VIOLET_LIGHT,
        stroke=VIOLET, color=VIOLET)
    box(d, xs[2], y, bw, h, "test\n19 914 avis\nintact (référence)", fill=TEAL_LIGHT, stroke=TEAL,
        color=TEAL)
    arrow(d, xs[2] - 2, y + h / 2, xs[1] + bw + 2, y + h / 2, color=VIOLET,
          label="retire de val", label_pos="above")
    arrow(d, xs[1] - 2, y + h / 2, xs[0] + bw + 2, y + h / 2, color=BLUE,
          label="retire de train", label_pos="above")
    label(d, (xs[1] + bw + xs[2]) / 2, y + h / 2 - 13, "les avis du test", size=7.4,
          font="Segoe-Italic")
    label(d, (xs[0] + bw + xs[1]) / 2, y + h / 2 - 13, "ceux de val et test", size=7.4,
          font="Segoe-Italic")
    label(d, W / 2, 82, "Priorité : test  >  val  >  train   (le test n'est jamais modifié)",
          size=8.6, color=NAVY, font="Segoe-Bold")
    return d


def fig_dvc_decision() -> Drawing:
    d = Drawing(W, 236)
    lw = 150
    box(d, 0, 202, lw, 28, "dvc repro", fill=NAVY, stroke=NAVY, color=TEAL_LIGHT, size=9.5)
    box(d, 0, 150, lw, 38, "Calcule le hash\ndu code, des données, des params", fill=GREY_LIGHT,
        stroke=BORDER)
    box(d, 0, 96, lw, 38, "Identique à\nce que dit dvc.lock ?", fill=AMBER_LIGHT, stroke=AMBER,
        color=AMBER)
    box(d, 0, 38, lw, 38, "Résultat déjà présent\ndans le cache DVC ?", fill=AMBER_LIGHT,
        stroke=AMBER, color=AMBER)
    arrow(d, lw / 2, 201, lw / 2, 189)
    arrow(d, lw / 2, 149, lw / 2, 135)
    arrow(d, lw / 2, 95, lw / 2, 77, label="non", label_pos="right")
    rx, rw = 245, W - 245
    box(d, rx, 92, rw, 46, "OUI : on saute le stage\n« didn't change, skipping »\n"
        "vu avec : relance sans changement", fill=GREEN_LIGHT, stroke=GREEN, color=GREEN)
    box(d, rx, 46, rw, 40, "OUI : restauration depuis le cache\n« is cached - checking out »  ·  "
        "vu avec : retour à 20 000", fill=BLUE_LIGHT, stroke=BLUE, color=BLUE)
    box(d, rx, 0, rw, 40, "NON : exécute la commande\npuis met à jour dvc.lock  ·  vu avec : "
        "n_train = 15 000", fill=VIOLET_LIGHT, stroke=VIOLET, color=VIOLET)
    arrow(d, lw + 2, 115, rx - 2, 115, color=GREEN, label="oui")
    arrow(d, lw + 2, 60, rx - 2, 66, color=BLUE, label="oui")
    arrow(d, lw + 2, 52, rx - 2, 20, color=VIOLET, label="non", label_pos="below")
    return d


def fig_storage() -> Drawing:
    d = Drawing(W, 120)
    gw = 200
    box(d, 0, 8, gw, 104, "", fill=BLUE_LIGHT, stroke=BLUE)
    label(d, gw / 2, 96, "Git (quelques Ko)", size=9.5, color=BLUE, font="Segoe-Bold")
    for i, t in enumerate(["dvc.yaml : la recette", "dvc.lock : les empreintes (hash)",
                           "reports/data_stats.json", "data/.gitignore"]):
        label(d, 14, 76 - i * 17, "•  " + t, size=8.4, color=NAVY, anchor="start")
    rx = W - gw
    box(d, rx, 8, gw, 104, "", fill=VIOLET_LIGHT, stroke=VIOLET)
    label(d, rx + gw / 2, 96, "DVC (≈ 80 Mo)", size=9.5, color=VIOLET, font="Segoe-Bold")
    for i, t in enumerate(["data/raw/ : 70 Mo", "data/processed/ : 9 Mo",
                           "cache .dvc/cache", "remote dvc-storage/ (8 fichiers)"]):
        label(d, rx + 14, 76 - i * 17, "•  " + t, size=8.4, color=NAVY, anchor="start")
    arrow(d, gw + 4, 60, rx - 4, 60, color=GREY, dashed=True)
    label(d, W / 2, 66, "le hash", size=7.6, font="Segoe-Italic")
    label(d, W / 2, 46, "désigne", size=7.6, font="Segoe-Italic")
    return d


def fig_timeline() -> Drawing:
    d = Drawing(W, 100)
    commits = [
        ("e1f9824", "feat(data) : téléchargement"),
        ("2092c5d", "feat(data) : nettoyage + échantillonnage"),
        ("6232d31", "test(data) : tests"),
        ("bc36e87", "build(dvc) : pipeline"),
    ]
    x0, x1, y = 70, W - 70, 50
    d.add(Line(x0 - 40, y, x1 + 40, y, strokeColor=BORDER, strokeWidth=2))
    step = (x1 - x0) / (len(commits) - 1)
    for i, (hsh, msg) in enumerate(commits):
        x = x0 + i * step
        up = i % 2 == 0
        d.add(Line(x, y, x, y + (14 if up else -14), strokeColor=BORDER, strokeWidth=1))
        dot(d, x, y, color=TEAL if i < len(commits) - 1 else GREEN)
        ty = y + 22 if up else y - 26
        label(d, x, ty, hsh, size=8, color=NAVY, font="Mono-Bold")
        label(d, x, ty + (11 if up else -11), msg, size=8, color=GREY)
    return d


# --- Contenu -----------------------------------------------------------------
def story() -> list:
    return [
        cover(
            "ÉTAPE 2 SUR 11  ·  PHASE A : FONDATIONS",
            "Pipeline de données",
            "Téléchargement, nettoyage, anti-fuite, échantillonnage stratifié et versionnage DVC",
            "Projet MLOps · Classification de sentiment d'avis Allociné · 23 novembre 2026",
        ),
        Spacer(1, 16),
        h2("En bref"),
        p("L'étape 2 transforme les <b>200 000 avis bruts</b> d'Allociné en <b>trois jeux de "
          "données propres</b> (train, validation, test), prêts pour l'entraînement. Tout le "
          "traitement est décrit dans un <b>pipeline DVC</b> : une seule commande, "
          "<font face='Mono'>dvc repro</font>, le rejoue à l'identique, et DVC ne recalcule "
          "que ce qui a changé."),
        Spacer(1, 4),
        kpis([
            ("200 000", "avis bruts<br/>téléchargés"),
            ("26 000", "avis préparés<br/>20 000 / 2 000 / 4 000"),
            ("45", "fuites de données<br/>évitées"),
            ("9 / 9", "tests réussis<br/>couverture 89 %"),
        ]),
        Spacer(1, 10),
        h2("Où en est-on dans le projet ?"),
        p("L'étape 2 termine la phase A. Les fondations sont posées : la suite peut "
          "entraîner des modèles sur des données versionnées et reproductibles."),
        figure(roadmap(0, "Étape 2 terminée (ce document)"),
               "Figure 1 : feuille de route, la phase A (étapes 1 et 2) est terminée."),

        h1("1. Vue d'ensemble du pipeline"),
        p("Le pipeline compte <b>deux stages</b> DVC. Un <i>stage</i> est une étape du "
          "pipeline, avec ses entrées et ses sorties :"),
        *bullets([
            "<b>download</b> récupère le dataset sur Hugging Face et l'enregistre tel quel "
            "dans <font face='Mono'>data/raw/</font>.",
            "<b>prepare</b> nettoie les avis, élimine les fuites entre splits, tire un "
            "échantillon stratifié et l'écrit dans <font face='Mono'>data/processed/</font>, "
            "avec un fichier de statistiques.",
        ]),
        figure(fig_pipeline(), "Figure 2 : les deux stages du pipeline et leurs sorties."),
        callout("Pourquoi deux stages et pas un seul ?", "Le cahier des charges ne cite que "
                "<font face='Mono'>prepare</font>. Mais si l'on change une taille "
                "d'échantillon dans <font face='Mono'>params.yaml</font>, il serait absurde de "
                "retélécharger 200 000 avis. En séparant les stages, DVC ne relance que "
                "<font face='Mono'>prepare</font>. C'est démontré en section 5.", "why"),

        h1("2. Le stage download"),
        p("Le script <font face='Mono'>src/data/download.py</font> fait une seule chose : "
          "télécharger le dataset et écrire un fichier <b>Parquet</b> par split. Parquet "
          "est un format compressé et typé, bien plus compact et rapide qu'un CSV."),
        code('''
def download(dataset_name: str, folder: str) -> None:
    """Télécharge le dataset et écrit un fichier .parquet par split."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(dataset_name)  # contient 3 splits : train, validation, test
    for split_name, split in dataset.items():
        split.to_pandas().to_parquet(f"{folder}/{split_name}.parquet")
        print(f"{split_name} : {len(split)} avis")
'''),
        table([
            ["Split officiel", "Avis", "Positifs", "Fichier"],
            ["train", "160 000", "50,4 %", "data/raw/train.parquet"],
            ["validation", "20 000", "49,0 %", "data/raw/validation.parquet"],
            ["test", "20 000", "48,0 %", "data/raw/test.parquet"],
        ], [0.2, 0.16, 0.16, 0.48], mono_cols=(3,)),
        Spacer(1, 6),
        p("Le nom du dataset (<font face='Mono'>tblard/allocine</font>) et le dossier de "
          "sortie viennent de <font face='Mono'>params.yaml</font>. Il n'y a aucune valeur "
          "en dur dans le code."),

        h1("3. Le stage prepare"),
        p("Le script <font face='Mono'>src/data/prepare.py</font> enchaîne trois "
          "opérations. L'entonnoir ci-dessous montre leur effet réel sur les données."),
        figure(fig_funnel(), "Figure 3 : de 200 000 avis bruts à 26 000 avis prêts pour "
               "l'entraînement."),
        h2("3.1 Nettoyer"),
        code('''
def clean(df, min_chars, max_chars):
    """Normalise les espaces, coupe les avis trop longs, retire les trop courts et les doublons."""
    df = df.dropna().copy()
    df["review"] = df["review"].apply(lambda text: " ".join(text.split())[:max_chars])
    df = df[df["review"].str.len() >= min_chars]
    return df.drop_duplicates(subset="review")
'''),
        table([
            ["Règle", "Comment", "train", "val", "test"],
            ["Avis vides", "dropna()", "0", "0", "0"],
            ["Espaces multiples", "\" \".join(text.split())", "tous", "tous", "tous"],
            ["Trop longs (&gt; 5 000 car.)", "coupés à max_chars", "0", "0", "0"],
            ["Trop courts (&lt; 10 car.)", "supprimés", "128", "13", "15"],
            ["Doublons exacts", "drop_duplicates()", "502", "52", "71"],
        ], [0.3, 0.3, 0.14, 0.13, 0.13]),
        Spacer(1, 6),
        callout("Ce que l'on ne fait volontairement PAS", "Pas de passage en minuscules ni de "
                "suppression des accents ou de la ponctuation. CamemBERT a été pré-entraîné "
                "sur du texte naturel et utilise ces indices (« Génial !!! »). Le TF-IDF de "
                "la baseline gère lui-même la casse.", "info"),
        h2("3.2 Éviter les fuites de données"),
        p("Une <b>fuite de données</b> (<i>data leakage</i>) se produit quand un avis du jeu "
          "de test se retrouve aussi dans le train. Le modèle l'a alors « déjà vu », et son "
          "score de test est <b>artificiellement gonflé</b>. Sur Allociné, <b>45 avis</b> "
          "apparaissaient dans deux splits à la fois."),
        figure(fig_leakage(), "Figure 4 : règle anti-fuite appliquée entre les splits."),
        code('''
val = val[~val["review"].isin(test["review"])]
train = train[~train["review"].isin(test["review"]) & ~train["review"].isin(val["review"])]
'''),
        p("Le <font face='Mono'>~</font> signifie « NON ». On garde seulement les avis "
          "<b>absents</b> de l'autre split. Le retrait a lieu <b>avant</b> l'échantillonnage, "
          "donc les tailles finales restent exactes."),
        h2("3.3 Échantillonner en conservant l'équilibre des classes"),
        p("Pour entraîner sur CPU en un temps raisonnable, on ne garde qu'une partie des "
          "avis. L'échantillonnage est <b>stratifié</b> : il conserve la proportion de "
          "positifs et de négatifs de chaque split. Il est aussi <b>déterministe</b> grâce à "
          "la graine <font face='Mono'>seed: 42</font>."),
        code('''
def sample(df, n, seed):
    """Tire n avis en gardant la même proportion de positifs et de négatifs."""
    sampled, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    return sampled
'''),
        table([
            ["Split", "Avis disponibles", "Positifs (brut)", "Échantillon", "Positifs (final)"],
            ["train", "159 337", "50,37 %", "20 000", "50,38 %"],
            ["val", "19 923", "48,98 %", "2 000", "48,95 %"],
            ["test", "19 914", "47,96 %", "4 000", "48,00 %"],
        ], [0.14, 0.24, 0.2, 0.2, 0.22]),
        Spacer(1, 6),
        p("Les proportions sont conservées à 0,05 point près. L'échantillon est "
          "<b>représentatif</b> du dataset complet."),

        h1("4. Le fichier dvc.yaml"),
        p("<font face='Mono'>dvc.yaml</font> est la <b>recette</b> du pipeline. Pour chaque "
          "stage, il déclare tout ce dont le résultat dépend."),
        code("""
stages:
  download:
    cmd: python -m src.data.download
    deps:   [src/data/download.py]
    params: [data.hf_dataset]
    outs:   [data/raw]

  prepare:
    cmd: python -m src.data.prepare
    deps:   [src/data/prepare.py, data/raw]
    params: [seed, data]
    outs:   [data/processed]
    metrics:
      - reports/data_stats.json:
          cache: false
"""),
        table([
            ["Clé", "Signification", "Effet"],
            ["cmd", "Commande à exécuter", "Lancée par dvc repro"],
            ["deps", "Fichiers dont le stage dépend (code, données)", "Si l'un change, le stage "
             "est relancé"],
            ["params", "Clés de params.yaml lues par le stage", "Changer seed ou data.* relance "
             "prepare, mais pas download"],
            ["outs", "Ce que le stage produit", "Stocké dans le cache DVC, exclu de Git"],
            ["metrics", "Petits fichiers de résultats", "Affichés par dvc metrics show ; "
             "cache: false les garde dans Git"],
        ], [0.12, 0.44, 0.44], mono_cols=(0,)),

        h1("5. La preuve de reproductibilité"),
        p("À chaque exécution, DVC calcule une <b>empreinte</b> (hash) de tout ce dont dépend "
          "un stage et la compare à celle enregistrée dans <font face='Mono'>dvc.lock</font>. "
          "Trois expériences ont été faites pour le vérifier."),
        figure(fig_dvc_decision(), "Figure 5 : comment dvc repro décide de relancer, sauter ou "
               "restaurer un stage."),
        code("""
# a) Relance sans aucun changement
$ dvc repro
Stage 'download' didn't change, skipping
Stage 'prepare' didn't change, skipping
Data and pipelines are up to date.

# b) n_train passé de 20000 à 15000 dans params.yaml
$ dvc status
prepare:  changed deps:  params.yaml:  modified: data
$ dvc repro
Stage 'download' didn't change, skipping
Running stage 'prepare':
train : 15000 avis, 50% positifs

# c) Retour à n_train = 20000
$ dvc repro
Stage 'download' didn't change, skipping
Stage 'prepare' is cached - skipping run, checking out outputs
"""),
        callout("À retenir", "Le téléchargement n'a jamais été refait. Revenir à "
                "l'ancienne valeur a été <b>instantané</b> : DVC avait gardé le résultat "
                "dans son cache. C'est exactement ce que l'on attend d'un pipeline MLOps.",
                "ok"),

        h1("6. Ce qui va dans Git, ce qui va dans DVC"),
        figure(fig_storage(), "Figure 6 : Git garde la recette et les empreintes, DVC garde "
               "les données."),
        p("Après <font face='Mono'>dvc push</font> (8 fichiers envoyés vers "
          "<font face='Mono'>dvc-storage/</font>), <font face='Mono'>git status</font> ne "
          "montre <b>aucun fichier Parquet</b>. DVC a créé <font face='Mono'>data/.gitignore"
          "</font> (<font face='Mono'>/raw</font>, <font face='Mono'>/processed</font>) et, "
          "grâce à l'<i>autostage</i>, l'a ajouté à Git automatiquement. Une autre personne "
          "qui clone le dépôt récupère les données exactes avec <font face='Mono'>dvc pull"
          "</font>."),
        callout("Piège évité", "Entre la préparation et la création de "
                "<font face='Mono'>dvc.yaml</font>, <font face='Mono'>data/raw/</font> et "
                "<font face='Mono'>data/processed/</font> apparaissaient comme « non suivis » "
                "dans Git. Un <font face='Mono'>git add .</font> à ce moment-là aurait "
                "committé 80 Mo de données. D'où la règle : <b>toujours ajouter les fichiers "
                "un par un</b>.", "warn"),

        h1("7. Les tests"),
        p("Les tests tournent sur de <b>fausses petites données</b> créées à la volée. Ils "
          "n'ont besoin ni d'Internet ni des vraies données, et s'exécutent en quelques "
          "secondes, ce qui sera indispensable pour la CI (étape 10)."),
        table([
            ["Test", "Ce qu'il vérifie"],
            ["test_clean", "Espaces corrigés ; doublon, avis trop court et avis vide retirés"],
            ["test_sample_keeps_balance", "Taille exacte et proportion 50 / 50 conservée"],
            ["test_prepare_removes_leakage", "Fuite volontaire (5 avis du test copiés dans le "
             "train) bien éliminée"],
            ["test_download", "Écriture des fichiers Parquet, Hugging Face remplacé par un faux "
             "dataset"],
        ], [0.4, 0.6], mono_cols=(0,)),
        Spacer(1, 8),
        callout("Astuce : monkeypatch", "Dans <font face='Mono'>test_download</font>, "
                "<font face='Mono'>monkeypatch.setattr(download_module, \"load_dataset\", "
                "...)</font> remplace temporairement la vraie fonction de téléchargement par "
                "une fausse qui renvoie un mini-dataset. On teste ainsi notre code sans "
                "dépendre du réseau.", "info"),
        table([
            ["Module", "Couverture", "Lignes non couvertes"],
            ["src/config.py", "100 %", "—"],
            ["src/data/download.py", "83 %", "bloc if __name__ == \"__main__\""],
            ["src/data/prepare.py", "86 %", "bloc if __name__ == \"__main__\""],
            ["Total", "89 %", "exécutés par dvc repro"],
        ], [0.36, 0.18, 0.46], mono_cols=(0,)),

        h1("8. Choix de simplicité"),
        p("Le code a été volontairement <b>simplifié au maximum</b> pour être lisible et "
          "facile à expliquer :"),
        *bullets([
            "<b>2 fichiers</b> seulement (<font face='Mono'>download.py</font>, "
            "<font face='Mono'>prepare.py</font>). Le nettoyage tient en une fonction de 5 "
            "lignes.",
            "<font face='Mono'>print</font> plutôt qu'un système de logs, suffisant pour un "
            "script lancé par DVC.",
            "Les noms de colonnes (<font face='Mono'>review</font>, "
            "<font face='Mono'>label</font>) sont écrits directement : c'est le format fixe "
            "du dataset, pas un réglage. Les clés <font face='Mono'>text_column</font> et "
            "<font face='Mono'>label_column</font> de <font face='Mono'>params.yaml</font> "
            "ne sont plus lues et pourront être supprimées.",
        ]),

        h1("9. Historique et vérification finale"),
        figure(fig_timeline(), "Figure 7 : les 4 commits atomiques de l'étape 2."),
        code("""
$ dvc dag
+----------+
| download |
+----------+
      *
+---------+
| prepare |
+---------+

$ dvc metrics show          (colonnes regroupées par split)
           n       positive_ratio
train      20000   0.5038
val        2000    0.4895
test       4000    0.48

$ dvc status
Data and pipelines are up to date.

$ ruff check src tests          ->  All checks passed!
$ pytest --cov=src              ->  9 passed, couverture 89 %
"""),
        callout("Étape 2 validée", "Pipeline download → prepare reproductible, données "
                "versionnées et poussées sur le remote, aucune donnée dans Git, 9 tests sur 9 "
                "réussis.", "ok"),

        h1("10. Points d'attention et suite"),
        table([
            ["Point", "Explication"],
            ["Avertissement HF_TOKEN", "Téléchargement anonyme depuis Hugging Face : plus lent "
             "mais sans conséquence. Un token gratuit le supprimerait."],
            ["uv absent du PATH", "Avec l'environnement activé, lancer directement "
             "<font face='Mono'>python</font>, <font face='Mono'>pytest</font>, "
             "<font face='Mono'>dvc</font>. Sinon : <font face='Mono'>winget install "
             "astral-sh.uv</font>."],
            ["Jamais git add .", "Ajouter les fichiers un par un pour ne jamais committer de "
             "données par erreur."],
        ], [0.28, 0.72]),
        Spacer(1, 10),
        h2("Prochaine étape : entraînement avec MLflow (étape 3)"),
        *bullets([
            "Baseline <b>TF-IDF + régression logistique</b> : rapide, sert de référence.",
            "Fine-tuning de <b>CamemBERT</b> sur un sous-échantillon (3 000 avis, CPU).",
            "Suivi <b>MLflow</b> : paramètres, accuracy, F1, matrice de confusion et modèle.",
            "Nouveaux stages <font face='Mono'>train_baseline</font>, "
            "<font face='Mono'>train_transformer</font> et <font face='Mono'>evaluate</font> "
            "dans <font face='Mono'>dvc.yaml</font>.",
        ]),

        h1("Glossaire"),
        table([
            ["Terme", "Définition"],
            ["Stage DVC", "Étape d'un pipeline : une commande, ses dépendances, ses paramètres "
             "et ses sorties."],
            ["dvc.lock", "Fichier généré qui enregistre l'empreinte exacte de chaque entrée et "
             "sortie. Versionné dans Git."],
            ["Parquet", "Format de fichier en colonnes, compressé et typé, standard en data "
             "engineering."],
            ["Data leakage", "Fuite d'information du test vers l'entraînement, qui fausse "
             "l'évaluation."],
            ["Stratification", "Échantillonnage qui conserve la proportion de chaque classe."],
            ["Graine (seed)", "Nombre qui fixe le hasard, pour obtenir toujours le même tirage."],
            ["Cache DVC", "Stockage local de toutes les versions des sorties, permettant une "
             "restauration instantanée."],
            ["monkeypatch", "Outil pytest qui remplace temporairement une fonction, par exemple "
             "pour simuler un téléchargement."],
        ], [0.22, 0.78]),
    ]


if __name__ == "__main__":
    build(OUT, story(), "Étape 2 · Pipeline de données", "Étape 2 : Pipeline de données")
    print(f"PDF généré : {OUT}")
