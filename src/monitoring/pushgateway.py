"""Envoi de métriques au Pushgateway Prometheus.

Prometheus va lire les métriques chez les services qui tournent en continu (l'API). Un
rapport de drift ou un réentraînement est une tâche ponctuelle : elle DÉPOSE ses résultats
au Pushgateway, où Prometheus les récupère ensuite. Grafana peut alors les afficher.
"""

from __future__ import annotations

import os
from typing import Any

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway


def gateway_url(params: dict[str, Any]) -> str:
    """Adresse du Pushgateway : variable PUSHGATEWAY_URL, sinon monitoring.pushgateway_url."""
    return os.environ.get("PUSHGATEWAY_URL", params["monitoring"]["pushgateway_url"])


def push(params: dict[str, Any], job: str, values: dict[str, tuple[str, float]]) -> bool:
    """Dépose des jauges {nom: (description, valeur)} ; renvoie False si le Pushgateway est
    injoignable (le monitoring ne doit jamais faire échouer la tâche elle-même)."""
    registry = CollectorRegistry()
    for name, (description, value) in values.items():
        Gauge(name, description, registry=registry).set(value)
    try:
        push_to_gateway(gateway_url(params), job=job, registry=registry, timeout=5)
    except OSError as exc:
        print(f"(Pushgateway injoignable, métriques non envoyées : {exc})")
        return False
    return True
