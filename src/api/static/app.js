// Interface web : appelle /health et /predict de l'API, garde un historique local.
"use strict";

let maxChars = 5000;             // remplacé par la vraie limite renvoyée par /health (params.yaml)
const HISTORY_KEY = "sentiment-history";
const HISTORY_SIZE = 8;
const EXAMPLES = {
  pos: "Un film magnifique ! Les acteurs sont bouleversants, la photographie est sublime et la musique m'a donné des frissons. Je le reverrai avec plaisir.",
  neg: "Deux heures d'ennui. Le scénario est creux, les dialogues sonnent faux et la fin est bâclée. Je me suis endormi avant le générique.",
  tricky: "Pas mauvais du tout, franchement une bonne surprise : je n'en attendais rien et j'ai passé un bon moment.",
};

const $ = (id) => document.getElementById(id);
const els = {
  form: $("form"), text: $("text"), counter: $("counter"), submit: $("submit"),
  clear: $("clear"), alert: $("alert"), result: $("result"),
  health: $("health"), healthText: $("health-text"), footerModel: $("footer-model"),
  list: $("history-list"), historyEmpty: $("history-empty"), clearHistory: $("clear-history"),
  theme: $("theme"),
};

// ---------- état du modèle (/health) ----------
async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (data.max_chars) {
      maxChars = data.max_chars;
      els.text.maxLength = maxChars;
      updateCounter();
    }
    if (res.ok) {
      els.health.className = "health ok";
      els.healthText.textContent = `En ligne · v${data.model_version} ${data.model_type}`;
      els.footerModel.textContent = `Modèle : ${data.model_name}@${data.model_alias} (version ${data.model_version})`;
    } else {
      els.health.className = "health down";
      els.healthText.textContent = "Modèle indisponible";
      els.health.title = data.error || "";
    }
  } catch {
    els.health.className = "health down";
    els.healthText.textContent = "API injoignable";
  }
}

// ---------- saisie ----------
function updateCounter() {
  const n = els.text.value.length;
  els.counter.textContent = `${n} / ${maxChars}`;
  els.counter.classList.toggle("warn", n > maxChars * 0.9);
}

function showError(message) {
  els.alert.innerHTML = '<i class="fa-solid fa-circle-exclamation"></i><span></span>';
  els.alert.querySelector("span").textContent = message;
  els.alert.hidden = false;
}

function setLoading(loading) {
  els.submit.disabled = loading;
  els.submit.innerHTML = loading
    ? '<i class="fa-solid fa-spinner fa-spin"></i><span>Analyse…</span>'
    : '<i class="fa-solid fa-wand-magic-sparkles"></i><span>Analyser</span>';
}

// ---------- appel à /predict ----------
async function analyze() {
  const text = els.text.value.trim();
  els.alert.hidden = true;
  if (!text) {
    showError("Écrivez d'abord un avis à analyser.");
    els.text.focus();
    return;
  }
  setLoading(true);
  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = Array.isArray(data.detail) ? data.detail[0]?.msg : data.detail;
      throw new Error(detail || `Erreur ${res.status}`);
    }
    renderResult(data);
    addToHistory(text, data);
  } catch (err) {
    showError(err.message === "Failed to fetch" ? "L'API ne répond pas. Est-elle lancée ?" : err.message);
  } finally {
    setLoading(false);
  }
}

// ---------- affichage du verdict ----------
function renderResult(data) {
  const positive = data.label === "positif";
  const pct = Math.round(data.score * 100);
  els.result.innerHTML = `
    <div class="verdict ${positive ? "positif" : "negatif"}">
      <div class="verdict-main">
        <div class="verdict-icon"><i class="fa-solid ${positive ? "fa-face-smile-beam" : "fa-face-frown"}"></i></div>
        <div>
          <div class="verdict-label">${positive ? "Positif" : "Négatif"}</div>
          <div class="verdict-sub">${confidenceWords(data.score)}</div>
        </div>
      </div>
      <div class="confidence">
        <div class="confidence-row"><span>Confiance du modèle</span><b>${pct} %</b></div>
        <div class="bar" role="progressbar" aria-valuemin="50" aria-valuemax="100" aria-valuenow="${pct}"><span></span></div>
      </div>
      <div class="meta">
        <span><i class="fa-solid fa-stopwatch"></i>${data.latency_ms} ms</span>
        <span><i class="fa-solid fa-cube"></i>${data.model_type} · v${data.model_version}</span>
      </div>
    </div>`;
  // la barre se remplit après l'affichage (animation)
  requestAnimationFrame(() => { els.result.querySelector(".bar span").style.width = `${pct}%`; });
}

function confidenceWords(score) {
  if (score >= 0.95) return "Le modèle est très sûr de lui.";
  if (score >= 0.8) return "Le modèle est plutôt sûr de lui.";
  if (score >= 0.65) return "Avis nuancé : le modèle hésite un peu.";
  return "Avis ambigu : le modèle hésite beaucoup.";
}

// ---------- historique (localStorage, reste sur l'appareil) ----------
function loadHistory() {
  try { return JSON.parse(localStorage.getItem(HISTORY_KEY)) || []; } catch { return []; }
}

function addToHistory(text, data) {
  const items = [{ text, label: data.label, score: data.score }, ...loadHistory()].slice(0, HISTORY_SIZE);
  localStorage.setItem(HISTORY_KEY, JSON.stringify(items));
  renderHistory();
}

function renderHistory() {
  const items = loadHistory();
  els.list.replaceChildren();
  items.forEach((item) => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.title = "Réanalyser cet avis";
    const icon = document.createElement("i");
    icon.className = `h-icon ${item.label} fa-solid ${item.label === "positif" ? "fa-face-smile" : "fa-face-frown"}`;
    const text = document.createElement("span");
    text.className = "h-text";
    text.textContent = item.text;          // textContent : aucun HTML injecté
    const score = document.createElement("span");
    score.className = "h-score";
    score.textContent = `${Math.round(item.score * 100)} %`;
    btn.append(icon, text, score);
    btn.addEventListener("click", () => { els.text.value = item.text; updateCounter(); analyze(); });
    li.append(btn);
    els.list.append(li);
  });
  els.historyEmpty.hidden = items.length > 0;
  els.clearHistory.hidden = items.length === 0;
}

// ---------- thème clair / sombre ----------
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  els.theme.innerHTML = `<i class="fa-solid fa-${theme === "dark" ? "sun" : "moon"}"></i>`;
  localStorage.setItem("sentiment-theme", theme);
}

// ---------- branchements ----------
els.form.addEventListener("submit", (e) => { e.preventDefault(); analyze(); });
els.text.addEventListener("input", updateCounter);
els.text.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); analyze(); }
});
els.clear.addEventListener("click", () => {
  els.text.value = ""; updateCounter(); els.alert.hidden = true; els.text.focus();
});
document.querySelectorAll("[data-example]").forEach((chip) =>
  chip.addEventListener("click", () => {
    els.text.value = EXAMPLES[chip.dataset.example]; updateCounter(); analyze();
  }));
els.clearHistory.addEventListener("click", () => { localStorage.removeItem(HISTORY_KEY); renderHistory(); });
els.theme.addEventListener("click", () =>
  setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

setTheme(localStorage.getItem("sentiment-theme")
  || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
updateCounter();
renderHistory();
checkHealth();
setInterval(checkHealth, 30000);

// Lien partageable : /?q=texte lance directement l'analyse
const shared = new URLSearchParams(location.search).get("q");
if (shared) { els.text.value = shared.slice(0, maxChars); updateCounter(); analyze(); }
