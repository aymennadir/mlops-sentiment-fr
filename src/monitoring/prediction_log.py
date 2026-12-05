"""Journal des prédictions : une ligne JSON par avis analysé par l'API.

C'est la matière première d'Evidently (étape 8) : on compare les avis reçus en production
aux avis d'entraînement. Le fichier reste hors de Git (dossier logs/).
"""

from __future__ import annotations

import json
import os
import threading
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()  # l'API traite plusieurs requêtes en parallèle (threads)


def log_path(params: dict[str, Any]) -> Path:
    """Chemin du journal : variable PREDICTION_LOG, sinon monitoring.prediction_log."""
    return Path(os.environ.get("PREDICTION_LOG", params["monitoring"]["prediction_log"]))


def append(path: Path, text: str, label: str, score: float, model_version: int) -> None:
    """Ajoute une prédiction à la fin du journal (crée le dossier si besoin)."""
    record = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "text": text,
        "label": label,
        "score": round(score, 4),
        "model_version": model_version,
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line)


def read_last(path: Path, n: int, since: str | None = None) -> list[dict[str, Any]]:
    """Les n dernières prédictions du journal (les plus récentes).

    since : date ISO ; seules les prédictions postérieures comptent (par exemple, celles
    reçues depuis le dernier réentraînement)."""
    if not path.is_file():
        return []
    last: deque[dict[str, Any]] = deque(maxlen=n)
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                if since is None or record["timestamp"] > since:
                    last.append(record)
    return list(last)
