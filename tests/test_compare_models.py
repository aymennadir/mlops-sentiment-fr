"""Tests de la comparaison d'algorithmes (rapides, sans MLflow)."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.models.compare_models import KMeansClassifier, build_classifiers, comparison_figure

CFG = {
    "linear_svm": {"C": 1.0},
    "naive_bayes": {"alpha": 1.0},
    "decision_tree": {"max_depth": 5},
    "random_forest": {"n_estimators": 5, "max_depth": None},
    "knn": {"n_neighbors": 1},
}
BASELINE = {"C": 1.0, "max_iter": 200}
TEXTS = ["super film génial", "génial bravo super", "nul ennuyeux", "ennuyeux et nul"] * 3
LABELS = [1, 1, 0, 0] * 3


def test_every_classifier_learns_a_simple_sentiment():
    x = TfidfVectorizer().fit_transform(TEXTS)
    for name, model in build_classifiers(CFG, BASELINE, seed=0).items():
        assert list(model.fit(x, LABELS).predict(x)) == LABELS, name


def test_kmeans_names_clusters_with_majority_label():
    x = np.array([[0.0, 0.0], [0.1, 0.0], [10.0, 10.0], [10.1, 10.0]])
    model = KMeansClassifier(n_clusters=2, n_init=1, seed=0).fit(x, [1, 1, 0, 0])
    assert list(model.predict(x)) == [1, 1, 0, 0]


def test_comparison_figure_has_one_bar_per_model():
    results = {
        "a": {"f1": 0.9, "train_seconds": 1.0, "predict_seconds": 0.1},
        "b": {"f1": 0.7, "train_seconds": 2.0, "predict_seconds": 0.0},
    }
    fig = comparison_figure(results)
    assert len(fig.axes[0].patches) == 2
