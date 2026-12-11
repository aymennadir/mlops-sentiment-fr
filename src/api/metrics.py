"""Métriques Prometheus exposées sur /metrics (lues par Prometheus, affichées par Grafana).

Les seuils des histogrammes (« buckets ») découpent les valeurs en tranches lisibles
dans Grafana : ce sont des choix d'affichage, pas des réglages du modèle.
"""

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("api_requests_total", "Requêtes HTTP reçues", ["method", "path", "status"])
PREDICTIONS = Counter(
    "sentiment_predictions_total", "Prédictions renvoyées, par étiquette", ["label"]
)
ERRORS = Counter("sentiment_prediction_errors_total", "Prédictions en échec")
LOG_ERRORS = Counter(
    "sentiment_prediction_log_errors_total", "Prédictions non écrites dans le journal (drift)"
)
LATENCY = Histogram(
    "sentiment_prediction_latency_seconds",
    "Temps de calcul d'une prédiction",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
CONFIDENCE = Histogram(
    "sentiment_prediction_confidence",
    "Score de confiance des prédictions (une baisse peut signaler un drift)",
    buckets=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)
TEXT_LENGTH = Histogram(
    "sentiment_text_length_chars",
    "Longueur des avis reçus, en caractères (un changement peut signaler un drift)",
    buckets=(25, 50, 100, 200, 400, 800, 1600, 3200, 5000),
)
FEEDBACK = Counter(
    "sentiment_feedback_total",
    "Avis des utilisateurs sur le verdict (correct ou incorrect)",
    ["verdict"],
)
MODEL_INFO = Gauge(
    "sentiment_model_info",
    "Modèle actuellement servi (valeur 1)",
    ["name", "version", "model_type"],
)
