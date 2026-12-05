"""Rapport de drift Evidently : les avis reçus par l'API ressemblent-ils encore à ceux
de l'entraînement ?

    python -m src.monitoring.drift_report            # les N dernières prédictions du journal
    python -m src.monitoring.drift_report --last 300

Compare, sans avoir besoin des vraies étiquettes :
- quelques indicateurs de texte (longueur, nombre de mots, part de #/@/emojis...) ;
- le texte brut lui-même (Evidently entraîne un petit classifieur qui essaie de distinguer
  les deux groupes : s'il y arrive trop bien, les textes ont changé) ;
- la répartition positif/négatif.

Les références : les avis d'entraînement et, après un réentraînement (étape 9), les données
récentes enregistrées avec le modèle en production. Il y a drift seulement si les textes
reçus ne ressemblent à aucune d'elles : la comparaison retenue est la plus proche.

Sorties : un rapport HTML à ouvrir dans le navigateur, un résumé JSON (utilisé à l'étape 9
pour décider d'un réentraînement) et des métriques déposées au Pushgateway pour Grafana.
"""

from __future__ import annotations

import argparse
import json
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_params
from src.monitoring import prediction_log, pushgateway
from src.monitoring.features import FEATURES, text_features

TEXT, LABEL = "texte", "etiquette"


def to_frame(texts: list[str], labels: list[str]) -> pd.DataFrame:
    """Indicateurs de texte + étiquette + texte brut : le format comparé par Evidently."""
    frame = text_features(pd.Series(texts))
    frame[LABEL] = labels
    frame[TEXT] = texts
    return frame


REFERENCE_ARTIFACT = "reference/reference.parquet"  # colonnes text, label (noms)


def production_reference(params: dict[str, Any]) -> tuple[pd.DataFrame, str] | None:
    """Référence enregistrée avec le modèle en production (étape 9), ou None.

    Après un réentraînement sur des données nouvelles, ces données deviennent une « normale »
    de plus : sans cela, le drift resterait détecté et relancerait l'entraînement en boucle.
    Comme la référence est rangée avec le modèle, un rollback la retire aussi."""
    import mlflow  # imports locaux : inutiles quand on teste le reste du module
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    from src.config import tracking_uri

    name = params["mlflow"]["registered_model_name"]
    alias = params["registry"]["production_alias"]
    try:
        mlflow.set_tracking_uri(tracking_uri(params))
        version = MlflowClient().get_model_version_by_alias(name, alias)
        run_id = version.tags.get("run_id") or version.run_id
        path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=REFERENCE_ARTIFACT)
    except (MlflowException, OSError):  # ancien modèle sans référence, ou MLflow arrêté
        return None
    return pd.read_parquet(path), f"données du réentraînement de la version {version.version}"


def reference_frames(params: dict[str, Any]) -> list[tuple[pd.DataFrame, str]]:
    """Les références d'Evidently (ce que le modèle en production a appris), décrites.

    Toujours un échantillon des avis d'entraînement (vraies étiquettes : le modèle a ~93 %
    de F1, sa répartition prédite est donc très proche de la vraie). Après un
    réentraînement, en plus les données récentes enregistrées avec le modèle : il a été
    entraîné sur les deux, les avis Allociné restent donc « normaux »."""
    data, labels, size = params["data"], params["labels"], params["monitoring"]["reference_size"]
    train = pd.read_parquet(Path(data["processed_dir"]) / "train.parquet")
    found = [
        (
            pd.DataFrame(
                {
                    "text": train[data["text_column"]],
                    "label": train[data["label_column"]].map(labels),
                }
            ),
            "avis Allociné d'entraînement (train.parquet)",
        )
    ]
    recent = production_reference(params)
    if recent is not None:
        found.append(recent)
    frames = []
    for reference, source in found:
        sample = reference.sample(min(size, len(reference)), random_state=params["seed"])
        frames.append((to_frame(sample["text"].tolist(), sample["label"].tolist()), source))
    return frames


def closest(results: list[tuple[dict[str, Any], Any]]) -> tuple[dict[str, Any], Any]:
    """La comparaison avec la référence la plus proche (la plus faible part de colonnes en
    drift). En cas d'égalité, la première : les avis d'entraînement."""
    return min(results, key=lambda result: result[0]["part_colonnes_en_drift"])


def column_verdicts(snapshot_dict: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Verdict par colonne. Pour un test statistique (p-value), il y a drift quand la
    p-value passe SOUS le seuil ; pour une distance ou le texte, quand le score le DÉPASSE."""
    verdicts = {}
    for metric in snapshot_dict["metrics"]:
        config = metric["config"]
        if not config["type"].endswith("ValueDrift"):
            continue
        score, threshold, method = metric["value"], config["threshold"], config["method"]
        drift = score < threshold if "p_value" in method else score >= threshold
        verdicts[config["column"]] = {
            "methode": method,
            "score": round(float(score), 6),
            "seuil": threshold,
            "drift": bool(drift),
        }
    return verdicts


def run_drift(
    reference: pd.DataFrame, current: pd.DataFrame, drift_share: float
) -> tuple[Any, dict[str, dict[str, Any]]]:
    """Lance Evidently ; renvoie le rapport (pour le HTML) et le verdict par colonne."""
    from evidently import DataDefinition, Dataset, Report  # import lourd : seulement ici
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(
        numerical_columns=list(FEATURES), categorical_columns=[LABEL], text_columns=[TEXT]
    )
    with warnings.catch_warnings():  # avertissements internes d'Evidently, sans effet
        warnings.simplefilter("ignore")
        snapshot = Report([DataDriftPreset(drift_share=drift_share)]).run(
            Dataset.from_pandas(current, data_definition=definition),
            Dataset.from_pandas(reference, data_definition=definition),
        )
    return snapshot, column_verdicts(snapshot.dict())


def summarize(
    verdicts: dict[str, dict[str, Any]],
    records: list[dict[str, Any]],
    reference_size: int,
    cfg: dict[str, Any],
    reference_source: str = "",
) -> dict[str, Any]:
    """Résumé lisible : part des colonnes en drift et décision par rapport au seuil."""
    drifted = [col for col, v in verdicts.items() if v["drift"]]
    share = len(drifted) / len(verdicts) if verdicts else 0.0
    scores = [r["score"] for r in records]
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "reference": reference_source,
        "taille_reference": reference_size,
        "taille_courante": len(records),
        "periode_courante": [records[0]["timestamp"], records[-1]["timestamp"]],
        "versions_modele": sorted({r["model_version"] for r in records}),
        "part_colonnes_en_drift": round(share, 3),
        "seuil_drift": cfg["drift_threshold"],
        "drift_detecte": share >= cfg["drift_threshold"],
        "colonnes_en_drift": drifted,
        "confiance_moyenne": round(sum(scores) / len(scores), 4),
        "part_faible_confiance": round(
            sum(s < cfg["low_confidence"] for s in scores) / len(scores), 4
        ),
        "part_positifs": round(sum(r["label"] == "positif" for r in records) / len(records), 4),
        "colonnes": verdicts,
    }


def drift_report(
    params: dict[str, Any], last: int | None = None, since: str | None = None
) -> dict[str, Any] | None:
    """Compare les dernières prédictions du journal à la référence.

    since : ne garder que les prédictions reçues après cette date (étape 9 : depuis le
    dernier réentraînement). Renvoie le résumé, ou None s'il n'y a pas assez de prédictions
    pour conclure."""
    cfg = params["monitoring"]
    log = prediction_log.log_path(params)
    records = prediction_log.read_last(log, last or cfg["current_window"], since)
    if len(records) < cfg["min_current"]:
        after = f" reçues après {since}" if since else ""
        print(
            f"Seulement {len(records)} prédiction(s){after} dans {log} : il en faut au moins "
            f"{cfg['min_current']} pour un test statistique fiable. "
            "Envoyer du trafic : python -m src.monitoring.simulate_traffic normal"
        )
        return None

    current = to_frame([r["text"] for r in records], [r["label"] for r in records])
    results = []
    for reference, source in reference_frames(params):
        snapshot, verdicts = run_drift(reference, current, cfg["drift_threshold"])
        results.append((summarize(verdicts, records, len(reference), cfg, source), snapshot))
    summary, snapshot = closest(results)
    summary["part_par_reference"] = {
        s["reference"]: s["part_colonnes_en_drift"] for s, _ in results
    }

    html, report = Path(cfg["report_html"]), Path(cfg["report_json"])
    html.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html))
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pushgateway.push(
        params,
        "drift_report",
        {
            "evidently_drift_share": (
                "Part des colonnes en drift",
                summary["part_colonnes_en_drift"],
            ),
            "evidently_drift_detected": ("1 si drift détecté", int(summary["drift_detecte"])),
            "evidently_current_size": ("Prédictions comparées", summary["taille_courante"]),
        },
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--last", type=int, help="nombre de prédictions récentes à comparer")
    args = parser.parse_args()

    params = load_params()
    summary = drift_report(params, args.last)
    if summary is None:
        return
    verdict = "DRIFT DÉTECTÉ" if summary["drift_detecte"] else "pas de drift"
    for source, share in summary["part_par_reference"].items():
        print(f"Comparé à {source} : {share:.0%} des colonnes en drift")
    print(f"Référence la plus proche : {summary['reference']}")
    print(
        f"{verdict} : {len(summary['colonnes_en_drift'])}/{len(summary['colonnes'])} "
        f"colonnes ({summary['part_colonnes_en_drift']:.0%}, seuil "
        f"{summary['seuil_drift']:.0%}) sur {summary['taille_courante']} prédictions."
    )
    for col, v in summary["colonnes"].items():
        print(
            f"  {'DRIFT' if v['drift'] else 'ok   '}  {col:22} {v['methode']:32} {v['score']:.4g}"
        )
    print(
        f"Confiance moyenne {summary['confiance_moyenne']:.3f}, "
        f"{summary['part_faible_confiance']:.0%} de prédictions peu sûres."
    )
    print(f"Rapport : {params['monitoring']['report_html']}")


if __name__ == "__main__":
    main()
