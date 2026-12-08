// Mise en mots du verdict du modèle.
import type { Prediction } from "./api";

/** Probabilité que l'avis soit positif (0 = négatif sûr, 0,5 = hésitation, 1 = positif sûr). */
export function positiveProbability(prediction: Pick<Prediction, "label" | "score">): number {
  return prediction.label === "positif" ? prediction.score : 1 - prediction.score;
}

/** Phrase qui accompagne le score de confiance. */
export function confidenceMessage(score: number): string {
  if (score >= 0.9) return "Le modèle est catégorique.";
  if (score >= 0.7) return "Le modèle est assez sûr de lui.";
  return "Le modèle hésite : l'avis est sans doute nuancé.";
}

export function labelText(label: Prediction["label"]): string {
  return label === "positif" ? "Positif" : "Négatif";
}

export function percent(value: number): string {
  return `${Math.round(value * 100)} %`;
}

const NUMBER = new Intl.NumberFormat("fr-FR");

/** 5000 -> « 5 000 ». */
export function formatNumber(value: number): string {
  return NUMBER.format(value);
}

/** Texte entre guillemets français, avec espaces insécables (pas de « seul en bout de ligne). */
export function quoted(text: string): string {
  return `« ${text} »`;
}

/** « 1,5 s » ou « 249 ms ». */
export function duration(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1).replace(".", ",")} s` : `${Math.round(ms)} ms`;
}
