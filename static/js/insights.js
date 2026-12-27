// Model Insights: headline numbers, per-class recall and the confusion matrix.

import { getClasses, getMetrics } from "./api.js";
import { plantColor } from "./colors.js";
import { countTo, revealAll } from "./fx.js";
import { isLite } from "./perf.js";
import { $, cssVar, emptyState, h, modelName, nextFrame, pct, skeletons } from "./ui.js";

let metrics = null;
let charts = [];

/** "#5f9a56" + 0.5 -> "rgba(95,154,86,0.5)" (canvas-safe colour). */
function rgba(hex, alpha) {
  const value = hex.replace("#", "");
  const full = value.length === 3 ? [...value].map((c) => c + c).join("") : value;
  const [r, g, b] = [0, 2, 4].map((i) => parseInt(full.slice(i, i + 2), 16));
  return `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(2)})`;
}

function destroyCharts() {
  charts.forEach((chart) => chart.destroy());
  charts = [];
}

/** KPI tile. `fraction` (0..1) draws a ring; `format` decides how the number counts up. */
function stat(label, value, help, { fraction = null, format = "pct" } = {}) {
  const number = h("div", { class: "stat__value" }, "0");
  const target = format === "pct" ? value * 100 : value;
  nextFrame(() => countTo(number, target, { decimals: format === "f1" ? 3 : format === "pct" && !Number.isInteger(Math.round(target * 10) / 10) ? 1 : 0, suffix: format === "pct" ? "%" : "" }));
  let ring = null;
  if (fraction != null) {
    const r = 26, c = 2 * Math.PI * r;
    ring = h("div", { class: "stat__ring" });
    ring.innerHTML = `<svg viewBox="0 0 62 62"><circle class="bg" cx="31" cy="31" r="${r}"/><circle class="fg" cx="31" cy="31" r="${r}" stroke-dasharray="${c}" stroke-dashoffset="${c}"/></svg>`;
    const fill = () => (ring.querySelector(".fg").style.strokeDashoffset = `${c * (1 - fraction)}`);
    if (document.hidden) fill();
    else nextFrame(() => nextFrame(fill));
  }
  return h("div", { class: "stat glass", "data-tilt": true }, h("div", { class: "stat__label mono" }, label), number, ring, h("p", { class: "stat__help" }, help));
}

function chartCard(title, explain, body, foot) {
  return h("section", { class: "chart-card glass reveal" }, h("h2", {}, title), h("p", { class: "explain" }, explain), body, foot ? h("p", { class: "chart-foot" }, foot) : null);
}

// ---------------------------------------------------------- recall --
function recallChart(perClass) {
  const height = Math.max(220, perClass.length * 30 + 60);
  const canvas = h("canvas", { "aria-label": "Recall for each species" });
  const box = h("div", { class: "chart-box", style: { height: `${height}px` } }, canvas);
  if (!window.Chart) return fallbackBars(perClass);
  nextFrame(() => {
    const ink = cssVar("--ink-soft");
    const grid = cssVar("--line");
    charts.push(
      new window.Chart(canvas, {
        type: "bar",
        data: {
          labels: perClass.map((c) => c.display_name),
          datasets: [{
            label: "Recall",
            data: perClass.map((c) => c.recall),
            backgroundColor: perClass.map((c) => rgba(plantColor(c.label), 0.9)),
            borderRadius: 6,
            barThickness: 14,
          }],
        },
        options: {
          indexAxis: "y",
          maintainAspectRatio: false,
          animation: document.hidden || isLite() ? false : { duration: 900 },
          scales: {
            x: { min: 0, max: 1, ticks: { color: ink, callback: (v) => pct(v) }, grid: { color: grid } },
            y: { ticks: { color: ink, font: { weight: 700 } }, grid: { display: false } },
          },
          plugins: {
            legend: { display: false },
            tooltip: { callbacks: { label: (ctx) => ` Spotted correctly ${pct(ctx.raw)} of the time (${perClass[ctx.dataIndex].support} test photos)` } },
          },
        },
      }),
    );
  });
  return box;
}

function fallbackBars(perClass) {
  // Used if the Chart.js CDN can't be reached (e.g. offline).
  return h(
    "div",
    { class: "plant-card__facts" },
    perClass.map((c) =>
      h("div", { style: { display: "grid", gridTemplateColumns: "minmax(90px, 160px) 1fr 3.5em", gap: "0.6rem", alignItems: "center" } },
        h("span", {}, c.display_name),
        h("span", { style: { height: "8px", borderRadius: "8px", background: cssVar("--line-strong"), overflow: "hidden" } },
          h("span", { style: { display: "block", height: "100%", width: pct(c.recall), background: plantColor(c.label) } })),
        h("b", {}, pct(c.recall))),
    ),
  );
}

// ------------------------------------------------- confusion matrix --
function matrixChart(names, matrix) {
  const n = names.length;
  const max = Math.max(1, ...matrix.flat());
  const hasMatrixPlugin = window.Chart && window.Chart.registry?.controllers?.get?.("matrix");
  if (!hasMatrixPlugin || n > 40) return matrixTable(names, matrix, max);

  const size = Math.min(640, Math.max(280, n * 44 + 120));
  const canvas = h("canvas", { "aria-label": "Confusion matrix" });
  const box = h("div", { class: "chart-box", style: { height: `${size}px`, maxWidth: `${size + 80}px`, margin: "0 auto" } }, canvas);
  const data = [];
  matrix.forEach((row, y) => row.forEach((v, x) => data.push({ x: names[x], y: names[y], v })));
  nextFrame(() => {
    const ink = cssVar("--ink-soft");
    const good = cssVar("--accent");
    const bad = cssVar("--danger");
    charts.push(
      new window.Chart(canvas, {
        type: "matrix",
        data: {
          datasets: [{
            data,
            backgroundColor: (ctx) => {
              const d = ctx.dataset.data[ctx.dataIndex];
              if (!d || !d.v) return "transparent";
              const alpha = 0.15 + 0.85 * (d.v / max);
              const base = d.x === d.y ? good : bad;
              return rgba(base, alpha);
            },
            borderWidth: 0,
            borderRadius: 4,
            width: ({ chart }) => (chart.chartArea || {}).width / n - 3,
            height: ({ chart }) => (chart.chartArea || {}).height / n - 3,
          }],
        },
        options: {
          maintainAspectRatio: false,
          animation: document.hidden || isLite() ? false : { duration: 700 },
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                title: () => "",
                label: (ctx) => {
                  const d = ctx.raw;
                  return d.x === d.y ? ` ${d.v} × ${d.y} correctly identified` : ` ${d.v} × ${d.y} mistaken for ${d.x}`;
                },
              },
            },
          },
          scales: {
            x: { type: "category", labels: names, position: "top", offset: true, title: { display: true, text: "What the model said", color: ink }, ticks: { color: ink, maxRotation: 60, minRotation: 45 }, grid: { display: false } },
            y: { type: "category", labels: names, offset: true, title: { display: true, text: "What it really was", color: ink }, ticks: { color: ink }, grid: { display: false } },
          },
        },
      }),
    );
  });
  return box;
}

function matrixTable(names, matrix, max) {
  const cell = (v, diagonal) => {
    const colour = diagonal ? cssVar("--accent") : cssVar("--danger");
    const share = v ? Math.round((0.15 + 0.85 * (v / max)) * 100) : 0;
    return h("td", { style: { background: v ? `color-mix(in srgb, ${colour} ${share}%, transparent)` : cssVar("--glass-hi") }, title: `${v}` }, v || "");
  };
  return h(
    "div",
    { class: "cm-table-wrap" },
    h(
      "table",
      { class: "cm-table" },
      h("thead", {}, h("tr", {}, h("th", {}, ""), names.map((n) => h("th", { scope: "col" }, n)))),
      h("tbody", {}, matrix.map((row, i) => h("tr", {}, h("th", { scope: "row" }, names[i]), row.map((v, j) => cell(v, i === j))))),
    ),
  );
}

// ------------------------------------------------------------ render --
function render() {
  destroyCharts();
  const body = $("#insights-body");
  if (!metrics) return;
  if (!metrics.available) {
    body.replaceChildren(
      emptyState({ title: "No results yet", text: "Train a model, then run: python -m src.evaluate. The charts will appear here.", art: "i-chart" }),
    );
    return;
  }
  const names = metrics.per_class.map((c) => c.display_name);
  const worst = [...metrics.per_class].sort((a, b) => a.recall - b.recall)[0];
  const parts = [];
  if (metrics.demo) {
    parts.push(h("div", { class: "insights-note" }, h("strong", {}, "Sample data"), h("span", {}, "No model has been evaluated yet, so these charts show made-up example numbers to preview the page.")));
  }
  parts.push(
    h(
      "div",
      { class: "stats" },
      stat("Accuracy", metrics.accuracy, "Out of every 100 test photos, how many it got right.", { fraction: metrics.accuracy }),
      stat("Macro-F1", metrics.macro_f1 ?? 0, "A fair overall score (0 to 1) where every species counts equally.", { fraction: metrics.macro_f1, format: "f1" }),
      metrics.top3_accuracy != null ? stat("Top-3 accuracy", metrics.top3_accuracy, "How often the right answer is among the 3 guesses.", { fraction: metrics.top3_accuracy }) : null,
      stat("Test photos", metrics.num_test_images, "Photos kept aside and never used for learning.", { format: "int" }),
    ),
  );
  parts.push(
    chartCard(
      "Recall per species",
      "Recall = how often we correctly spot this plant.",
      recallChart(metrics.per_class),
      worst && worst.recall < 1 ? `Hardest species: ${worst.display_name} (${pct(worst.recall)}). More, varied photos of it would help most.` : "Every species was recognised perfectly on the test photos.",
    ),
  );
  parts.push(
    chartCard(
      "Confusion matrix",
      "Each row is the real plant and each column is the model's answer. Green squares on the diagonal are correct; orange squares show which plants get mixed up.",
      matrixChart(names, metrics.confusion_matrix),
    ),
  );
  if (metrics.images?.length && !metrics.demo) {
    parts.push(
      chartCard(
        "Saved report images",
        "The same results as images, saved in the reports folder.",
        h("div", { class: "report-images" }, metrics.images.map((src) => h("img", { src: `reports/${src}?t=${encodeURIComponent(metrics.created_at || "")}`, alt: src, loading: "lazy" }))),
        metrics.created_at ? `Evaluated ${new Date(metrics.created_at).toLocaleString()} · model: ${modelName(metrics.model)}` : null,
      ),
    );
  }
  body.replaceChildren(...parts);
  revealAll(body);
}

export async function renderInsights() {
  const body = $("#insights-body");
  body.replaceChildren(h("div", { class: "stats" }, skeletons(4, "skeleton--tile")), ...skeletons(1, "skeleton--chart"));
  try {
    const [results, classes] = await Promise.all([getMetrics(), getClasses().catch(() => null)]);
    metrics = results;
    // Show the same plant names here as in the library.
    const names = new Map(classes?.species.map((s) => [s.label, s.display_name]));
    metrics.per_class?.forEach((c) => (c.display_name = names.get(c.label) || c.display_name));
  } catch (error) {
    destroyCharts();
    body.replaceChildren(
      emptyState({
        title: "Couldn't load the results",
        text: error.message,
        action: { label: "Try again", href: "#/insights", onclick: (e) => { e.preventDefault(); renderInsights(); } },
        art: "i-chart",
      }),
    );
    return;
  }
  render();
}

// Re-colour charts when the theme changes.
window.addEventListener("leaflens:theme", () => {
  if (metrics && !$("#view-insights").hidden) render();
});
