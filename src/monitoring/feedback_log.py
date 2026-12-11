"""Journal des retours utilisateurs : une ligne JSON par clic 👍/👎 dans l'interface web.

Chaque ligne donne le texte, le verdict du modèle et la vraie étiquette selon l'utilisateur.
Ces textes corrigés pourront remplacer l'annotateur simulé du réentraînement.
Le fichier reste hors de Git (dossier logs/).
"""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()  # l'API traite plusieurs requêtes en parallèle (threads)


def log_path(params: dict[str, Any]) -> Path:
    """Chemin du journal : variable FEEDBACK_LOG, sinon monitoring.feedback_log."""
    return Path(os.environ.get("FEEDBACK_LOG", params["monitoring"]["feedback_log"]))


def true_label(predicted: str, correct: bool, labels: list[str]) -> str:
    """La vraie étiquette : celle du modèle si le verdict est juste, sinon l'autre."""
    if correct:
        return predicted
    (other,) = (label for label in labels if label != predicted)
    return other


def append(
    path: Path, text: str, predicted: str, correct: bool, label: str, model_version: int
) -> None:
    """Ajoute un retour à la fin du journal (crée le dossier si besoin)."""
    record = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "text": text,
        "predicted": predicted,
        "correct": correct,
        "label": label,
        "model_version": model_version,
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
