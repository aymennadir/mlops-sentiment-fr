// Appels à l'API FastAPI du projet (src/api/main.py) : GET /health et POST /predict.

export type Health = {
  status: string; // « ok » si le modèle est chargé, sinon « indisponible »
  model_name: string;
  model_alias: string;
  model_version: number | null;
  model_type: string | null;
  model_test_f1: number | null;
  max_chars: number;
  error: string | null;
};

export type Prediction = {
  label: "positif" | "negatif";
  score: number; // confiance, entre 0,5 et 1
  model_version: number;
  model_type: string;
  latency_ms: number;
};

export class ApiError extends Error {}

// CamemBERT sur CPU : la première prédiction après un démarrage peut prendre quelques secondes.
const TIMEOUT_MS = 30_000;

/** « http://ip:8000/ » + « /predict » -> « http://ip:8000/predict ». */
export function endpoint(baseUrl: string, path: string): string {
  return `${baseUrl.trim().replace(/\/+$/, "")}${path}`;
}

/** Message d'erreur renvoyé par FastAPI (texte, ou liste d'erreurs de validation). */
function detailOf(body: unknown): string | null {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail) && detail.length > 0 && typeof detail[0]?.msg === "string") {
      return detail[0].msg;
    }
  }
  return null;
}

async function request(url: string, init?: RequestInit): Promise<{ ok: boolean; status: number; body: unknown }> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const response = await fetch(url, { ...init, signal: controller.signal });
    const body = await response.json().catch(() => null);
    return { ok: response.ok, status: response.status, body };
  } catch {
    if (controller.signal.aborted) {
      throw new ApiError("L'API ne répond pas (délai de 30 s dépassé).");
    }
    throw new ApiError(
      "Impossible de joindre l'API. Vérifiez l'adresse dans Réglages, et que le téléphone " +
        "est sur le même Wi-Fi que l'ordinateur."
    );
  } finally {
    clearTimeout(timer);
  }
}

/** État de l'API. Un 503 renvoie aussi un état (modèle indisponible), pas une erreur. */
export async function getHealth(baseUrl: string): Promise<Health> {
  const { status, body } = await request(endpoint(baseUrl, "/health"));
  if ((status === 200 || status === 503) && body && typeof body === "object" && "status" in body) {
    return body as Health;
  }
  throw new ApiError(detailOf(body) ?? `Réponse inattendue de l'API (code ${status}).`);
}

/** Analyse un avis. */
export async function predict(baseUrl: string, text: string): Promise<Prediction> {
  const { ok, status, body } = await request(endpoint(baseUrl, "/predict"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!ok) throw new ApiError(detailOf(body) ?? `Erreur de l'API (code ${status}).`);
  return body as Prediction;
}
