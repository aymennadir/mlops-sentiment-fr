// Interface web : appelle /health et /predict de l'API, garde un historique local.
"use strict";

let maxChars = 5000;             // remplacé par la vraie limite renvoyée par /health (params.yaml)
const HISTORY_KEY = "sentiment-history";
const HISTORY_SIZE = 8;
const GAUGE_RADIUS = 52;         // rayon du cercle de la jauge (viewBox 120 x 120)
const GAUGE_LENGTH = 2 * Math.PI * GAUGE_RADIUS;
const EXAMPLES = {
  pos: "Un film magnifique ! Les acteurs sont bouleversants, la photographie est sublime et la musique m'a donné des frissons. Je le reverrai avec plaisir.",
  neg: "Deux heures d'ennui. Le scénario est creux, les dialogues sonnent faux et la fin est bâclée. Je me suis endormi avant le générique.",
  tricky: "Pas mauvais du tout, franchement une bonne surprise : je n'en attendais rien et j'ai passé un bon moment.",
  mixed: "De belles images et une bonne première heure, mais la suite s'essouffle et la fin m'a laissé sur ma faim.",
};

const $ = (id) => document.getElementById(id);
const els = {
  form: $("form"), text: $("text"), counter: $("counter"), words: $("words"), submit: $("submit"),
  clear: $("clear"), result: $("result"), copy: $("copy"), toasts: $("toasts"),
  health: $("health"), healthText: $("health-text"), footerModel: $("footer-model"),
  statModel: $("stat-model"), statF1: $("stat-f1"), statLatency: $("stat-latency"),
  list: $("history-list"), historyEmpty: $("history-empty"), clearHistory: $("clear-history"),
  summary: $("summary"), sumCount: $("sum-count"), sumPos: $("sum-pos"),
  splitPos: $("split-pos"), splitNeg: $("split-neg"), theme: $("theme"),
};
let lastResult = null;

const percent = (x) => `${Math.round(x * 100)} %`;
const percent1 = (x) => `${(x * 100).toFixed(1).replace(".", ",")} %`;   // ex. 93,5 %
const duration = (ms) => (ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1).replace(".", ",")} s`);
const plural = (n, word) => `${n} ${word}${n > 1 ? "s" : ""}`;
const escapeHtml = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

// ---------- notifications ----------
function toast(message, type = "error") {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.innerHTML = `<i class="fa-solid ${type === "ok" ? "fa-circle-check" : "fa-circle-exclamation"}"></i><span></span>`;
  el.querySelector("span").textContent = message;
  els.toasts.append(el);
  setTimeout(() => { el.classList.add("leaving"); setTimeout(() => el.remove(), 300); }, 4000);
}

// ---------- état du modèle (/health) ----------
async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (data.max_chars) { maxChars = data.max_chars; els.text.maxLength = maxChars; updateCounter(); }
    if (res.ok) {
      els.health.className = "status ok";
      els.healthText.textContent = `En ligne · v${data.model_version}`;
      els.health.title = els.healthText.textContent;
      els.statModel.textContent = `${data.model_type} · version ${data.model_version}`;
      els.statF1.textContent = data.model_test_f1 ? `F1 test ${percent1(data.model_test_f1)}` : "F1 test : n.c.";
      els.footerModel.textContent = `${data.model_name}@${data.model_alias} · v${data.model_version}`;
    } else {
      els.health.className = "status down";
      els.healthText.textContent = "Modèle indisponible";
      els.health.title = data.error || "";
    }
  } catch {
    els.health.className = "status down";
    els.healthText.textContent = "API injoignable";
    els.health.title = "API injoignable";
  }
}

// ---------- saisie ----------
function updateCounter() {
  const value = els.text.value;
  const n = value.length;
  const words = value.trim() ? value.trim().split(/\s+/).length : 0;
  els.counter.textContent = `${n} / ${maxChars}`;
  els.counter.classList.toggle("warn", n > maxChars * 0.9);
  els.words.textContent = plural(words, "mot");
}

function setLoading(loading) {
  els.submit.disabled = loading;
  els.submit.innerHTML = loading
    ? '<i class="fa-solid fa-circle-notch fa-spin"></i><span>Analyse en cours…</span>'
    : '<i class="fa-solid fa-wand-magic-sparkles"></i><span>Analyser le sentiment</span>';
  if (loading) {
    els.copy.hidden = true;
    els.result.innerHTML = `
      <div class="skeleton" aria-label="Analyse en cours">
        <div class="sk circle"></div>
        <div class="sk-lines"><div class="sk l1"></div><div class="sk l2"></div><div class="sk l3"></div></div>
      </div>`;
  }
}

// ---------- appel à /predict ----------
async function analyze() {
  const text = els.text.value.trim();
  if (!text) {
    toast("Écrivez d'abord un avis à analyser.");
    els.text.focus();
    return;
  }
  const previous = els.result.innerHTML;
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
    renderResult(text, data);
    addToHistory(text, data);
  } catch (err) {
    els.result.innerHTML = previous;
    toast(err.message === "Failed to fetch" ? "L'API ne répond pas. Est-elle lancée ?" : err.message);
  } finally {
    setLoading(false);
  }
}

// ---------- affichage du verdict ----------
function renderResult(text, data) {
  const positive = data.label === "positif";
  const pPositive = positive ? data.score : 1 - data.score;   // position sur l'échelle négatif → positif
  lastResult = { text, ...data };
  els.result.innerHTML = `
    <div class="verdict ${positive ? "positif" : "negatif"}">
      <div class="verdict-top">
        <div class="gauge" role="img" aria-label="Confiance ${percent(data.score)}">
          <svg viewBox="0 0 120 120">
            <defs><linearGradient id="gauge-grad" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0" style="stop-color: var(--c)"/><stop offset="1" style="stop-color: var(--c2)"/>
            </linearGradient></defs>
            <circle class="track" cx="60" cy="60" r="${GAUGE_RADIUS}" fill="none" stroke-width="12"/>
            <circle class="value" cx="60" cy="60" r="${GAUGE_RADIUS}" fill="none" stroke-width="12"
              stroke-dasharray="${GAUGE_LENGTH}" stroke-dashoffset="${GAUGE_LENGTH}"/>
          </svg>
          <div class="gauge-center"><div><b>${percent(data.score)}</b><small>confiance</small></div></div>
        </div>
        <div class="verdict-text">
          <div class="verdict-badge"><i class="fa-solid ${positive ? "fa-face-grin-stars" : "fa-face-frown-open"}"></i>${positive ? "Positif" : "Négatif"}</div>
          <p class="verdict-sub">${confidenceWords(data.score)}</p>
        </div>
      </div>
      <div class="spectrum" aria-hidden="true">
        <div class="spectrum-bar"><span class="marker"></span></div>
        <div class="spectrum-labels"><span>Négatif</span><span>Neutre</span><span>Positif</span></div>
      </div>
      <blockquote class="quote">« ${escapeHtml(text)} »</blockquote>
      <div class="meta">
        <span><i class="fa-solid fa-stopwatch"></i>${duration(data.latency_ms)}</span>
        <span><i class="fa-solid fa-cube"></i>${data.model_type} · v${data.model_version}</span>
      </div>
      <div class="feedback" id="feedback">
        <span class="feedback-q"><i class="fa-solid fa-comment-dots"></i><span class="feedback-text">Le verdict est-il juste ?</span></span>
        <div class="feedback-btns">
          <button type="button" class="fb-btn up" data-correct="true" title="Oui, le verdict est juste">
            <i class="fa-solid fa-thumbs-up"></i><span>Oui</span></button>
          <button type="button" class="fb-btn down" data-correct="false" title="Non, le verdict est faux">
            <i class="fa-solid fa-thumbs-down"></i><span>Non</span></button>
        </div>
      </div>
    </div>`;
  els.result.querySelectorAll(".fb-btn").forEach((btn) =>
    btn.addEventListener("click", () => sendFeedback(btn.dataset.correct === "true", btn)));
  els.statLatency.textContent = `${duration(data.latency_ms)} (dernier avis)`;
  els.copy.hidden = false;
  // les animations démarrent juste après l'affichage
  requestAnimationFrame(() => requestAnimationFrame(() => {
    els.result.querySelector(".value").style.strokeDashoffset = GAUGE_LENGTH * (1 - data.score);
    els.result.querySelector(".marker").style.left = `${pPositive * 100}%`;
  }));
}

// ---------- retour utilisateur (/feedback) ----------
async function sendFeedback(correct, btn) {
  if (!lastResult) return;
  const box = $("feedback");
  box.querySelectorAll(".fb-btn").forEach((b) => { b.disabled = true; });
  btn.classList.add("chosen");
  try {
    const res = await fetch("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: lastResult.text, label: lastResult.label,
        correct, model_version: lastResult.model_version,
      }),
    });
    if (!res.ok) throw new Error(`Erreur ${res.status}`);
    box.classList.add("done");
    box.querySelector(".feedback-text").textContent = correct
      ? "Merci ! Verdict confirmé."
      : "Merci ! Cette erreur aidera à améliorer le modèle.";
  } catch {
    box.querySelectorAll(".fb-btn").forEach((b) => { b.disabled = false; });
    btn.classList.remove("chosen");
    toast("Votre avis n'a pas pu être enregistré.");
  }
}

function confidenceWords(score) {
  if (score >= 0.95) return "Le modèle est catégorique.";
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
  items.forEach((item, i) => {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.title = "Réanalyser cet avis";
    btn.style.animationDelay = `${i * 40}ms`;
    const dot = document.createElement("span");
    dot.className = `h-dot ${item.label}`;
    dot.innerHTML = `<i class="fa-solid ${item.label === "positif" ? "fa-face-smile" : "fa-face-frown"}"></i>`;
    const text = document.createElement("span");
    text.className = "h-text";
    text.textContent = item.text;           // textContent : aucun HTML injecté
    const score = document.createElement("span");
    score.className = "h-score";
    score.textContent = percent(item.score);
    btn.append(dot, text, score);
    btn.addEventListener("click", () => { els.text.value = item.text; updateCounter(); analyze(); });
    li.append(btn);
    els.list.append(li);
  });

  const positives = items.filter((it) => it.label === "positif").length;
  const share = items.length ? positives / items.length : 0;
  els.summary.hidden = items.length === 0;
  els.sumCount.textContent = plural(items.length, "analyse");
  els.sumPos.textContent = percent(share);
  els.splitPos.style.width = `${share * 100}%`;
  els.splitNeg.style.width = `${(1 - share) * 100}%`;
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
els.clear.addEventListener("click", () => { els.text.value = ""; updateCounter(); els.text.focus(); });
document.querySelectorAll("[data-example]").forEach((chip) =>
  chip.addEventListener("click", () => { els.text.value = EXAMPLES[chip.dataset.example]; updateCounter(); analyze(); }));
els.copy.addEventListener("click", async () => {
  if (!lastResult) return;
  const line = `${lastResult.label.toUpperCase()} (${percent(lastResult.score)}) : « ${lastResult.text} »`;
  try { await navigator.clipboard.writeText(line); toast("Résultat copié.", "ok"); }
  catch { toast("Copie impossible dans ce navigateur."); }
});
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
