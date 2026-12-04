"""Bonus - étape compare_models : pourquoi la régression logistique ? On compare les preuves.

Tous les algorithmes reçoivent exactement les mêmes vecteurs TF-IDF que la baseline et
sont jugés sur la validation (le jeu de test reste réservé à l'évaluation finale).
Dans MLflow : un run parent « comparaison-algos » et un run enfant par algorithme.
"""

import json
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.config import load_params, setup_mlflow
from src.models.metrics import compute_metrics
from src.models.train_baseline import build_model


def build_classifiers(cfg: dict, baseline: dict, seed: int) -> dict:
    """Les classifieurs supervisés à comparer (réglages dans params.yaml, section compare)."""
    return {
        "logistic_regression": LogisticRegression(C=baseline["C"], max_iter=baseline["max_iter"]),
        "linear_svm": LinearSVC(C=cfg["linear_svm"]["C"], random_state=seed),
        "naive_bayes": MultinomialNB(alpha=cfg["naive_bayes"]["alpha"]),
        "decision_tree": DecisionTreeClassifier(
            max_depth=cfg["decision_tree"]["max_depth"], random_state=seed
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=cfg["random_forest"]["n_estimators"],
            max_depth=cfg["random_forest"]["max_depth"],
            n_jobs=-1,
            random_state=seed,
        ),
        "knn": KNeighborsClassifier(n_neighbors=cfg["knn"]["n_neighbors"], metric="cosine"),
    }


class KMeansClassifier:
    """K-means ne connaît pas les étiquettes : il forme des groupes d'avis « qui se
    ressemblent ». Pour pouvoir le noter, on nomme chaque groupe d'après l'étiquette
    majoritaire de ses avis d'entraînement."""

    def __init__(self, n_clusters: int, n_init: int, seed: int) -> None:
        self.kmeans = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=seed)

    def fit(self, x, y) -> "KMeansClassifier":
        clusters = self.kmeans.fit_predict(x)  # y n'est PAS utilisé ici
        y = np.asarray(y)
        self.cluster_label = {
            c: np.bincount(y[clusters == c]).argmax() for c in np.unique(clusters)
        }
        return self

    def predict(self, x) -> np.ndarray:
        return np.array([self.cluster_label[c] for c in self.kmeans.predict(x)])


DISPLAY_NAMES = {
    "logistic_regression": "Régression logistique (baseline)",
    "linear_svm": "SVM linéaire",
    "naive_bayes": "Naive Bayes",
    "decision_tree": "Arbre de décision",
    "random_forest": "Random Forest",
    "knn": "KNN (plus proches voisins)",
    "kmeans": "K-means (non supervisé)",
}
# Couleurs : baseline mise en avant, les autres en gris ; textes et grille discrets
ACCENT, MUTED, TEXT, TEXT_2, GRID = "#257de0", "#949494", "#191919", "#666666", "#e6e6e6"


def comparison_figure(
    results: dict[str, dict[str, float]], highlight: str = "logistic_regression"
) -> Figure:
    """Deux panneaux alignés : F1 de validation (barres) et temps total (points)."""
    names = sorted(results, key=lambda n: results[n]["f1"])  # le meilleur en haut
    labels = [DISPLAY_NAMES.get(n, n) for n in names]
    colors = [ACCENT if n == highlight else MUTED for n in names]
    f1 = [results[n]["f1"] for n in names]
    # Temps total : le KNN n'apprend rien (fit instantané) mais paie tout à la prédiction
    seconds = [
        max(results[n]["train_seconds"] + results[n]["predict_seconds"], 0.1)  # log : pas de 0
        for n in names
    ]

    fig = Figure(figsize=(11, 0.55 * len(names) + 2.2))  # sans pyplot : pas de fenêtre
    ax_f1, ax_time = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [3, 2]})

    # Panneau 1 : F1 (barres partant de 0, valeur écrite au bout)
    ax_f1.barh(labels, f1, height=0.62, color=colors)
    for y, value in enumerate(f1):
        ax_f1.text(value + 0.01, y, f"{value:.3f}", va="center", fontsize=10, color=TEXT)
    ax_f1.set_xlim(0, 1.08)
    ax_f1.set_xlabel("F1 sur la validation\n(plus haut = mieux)", color=TEXT_2)

    # Panneau 2 : temps total, échelle log (de 0,1 s à plusieurs minutes)
    ax_time.hlines(range(len(names)), 0.05, seconds, color=GRID, linewidth=2)
    ax_time.scatter(seconds, range(len(names)), s=70, color=colors, zorder=3)
    for y, value in enumerate(seconds):
        text = f"{value:.1f} s" if value < 10 else f"{value:.0f} s"
        ax_time.text(value * 1.5, y, text, va="center", fontsize=10, color=TEXT)
    ax_time.set_xscale("log")
    ax_time.set_xlim(0.05, max(seconds) * 15)
    ax_time.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g} s"))
    ax_time.set_xlabel(
        "Temps entraînement + prédiction\n(échelle log, plus bas = mieux)", color=TEXT_2
    )

    for ax in (ax_f1, ax_time):
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT_2, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    ax_f1.tick_params(axis="y", colors=TEXT, labelsize=11)

    fig.suptitle(
        "Quel algorithme pour classer le sentiment ? (mêmes vecteurs TF-IDF pour tous)",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.01,
        0.01,
        "En bleu : notre baseline. Jeu de validation : 2 000 avis Allociné.",
        fontsize=9,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def compare(params: dict) -> dict[str, dict[str, float]]:
    """Entraîne chaque algorithme, le note sur val et enregistre tout dans MLflow."""
    seed, cfg, baseline = params["seed"], params["compare"], params["baseline"]
    data = params["data"]["processed_dir"]
    train = pd.read_parquet(f"{data}/train.parquet")
    val = pd.read_parquet(f"{data}/val.parquet")

    # Mêmes vecteurs pour tous : on réutilise la partie TF-IDF de la baseline
    vectorizer = build_model(baseline)[0]
    x_train = vectorizer.fit_transform(train["review"])
    x_val = vectorizer.transform(val["review"])

    models = build_classifiers(cfg, baseline, seed)
    models["kmeans"] = KMeansClassifier(**cfg["kmeans"], seed=seed)  # non supervisé
    logged_params = cfg | {"logistic_regression": {"C": baseline["C"]}}

    results: dict[str, dict[str, float]] = {}
    setup_mlflow(params)
    with mlflow.start_run(run_name="comparaison-algos"):
        for name, model in models.items():
            with mlflow.start_run(run_name=name, nested=True):
                start = time.perf_counter()
                model.fit(x_train, train["label"])
                train_seconds = time.perf_counter() - start
                start = time.perf_counter()
                preds = model.predict(x_val)
                predict_seconds = time.perf_counter() - start
                metrics = compute_metrics(val["label"], preds)
                results[name] = metrics | {
                    "train_seconds": round(train_seconds, 2),
                    "predict_seconds": round(predict_seconds, 2),
                }
                mlflow.log_param("algorithme", type(model).__name__)
                mlflow.log_params(logged_params[name])
                mlflow.log_metrics(results[name])
            print(
                f"{name:20s} F1 val = {metrics['f1']:.3f}   "
                f"(entraînement {train_seconds:.1f} s, prédiction {predict_seconds:.1f} s)"
            )
        fig = comparison_figure(results)
        mlflow.log_figure(fig, "comparaison.png")
    # Même graphique dans reports/ (versionné dans Git, affiché dans le README)
    fig.savefig(params["outputs"]["comparison_plot"], dpi=150)
    return results


if __name__ == "__main__":
    params = load_params()
    Path(params["outputs"]["comparison_report"]).parent.mkdir(parents=True, exist_ok=True)
    results = compare(params)
    Path(params["outputs"]["comparison_report"]).write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
