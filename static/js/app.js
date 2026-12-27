// LeafLens front end: routing, theme, live model status, keyboard shortcuts.

import { getClasses, getHealth } from "./api.js";
import { renderBloom } from "./bloom.js";
import { countTo, initFx, moveNavIndicator, revealAll } from "./fx.js";
import { initPerf } from "./perf.js";
import { initHistory, renderHistory } from "./history.js";
import { renderInsights } from "./insights.js";
import { closeDrawer, initLibrary, renderLibrary } from "./library.js";
import { initScan, isScanIdle, leaveScan, pickFile, resetScan, startWebcam } from "./scan.js";
import { $, modelName, toast } from "./ui.js";

const ROUTES = {
  scan: { title: "Scan", onShow: () => {} },
  history: { title: "My Scans", onShow: renderHistory },
  library: { title: "Plant Library", onShow: () => renderLibrary() },
  insights: { title: "Model Insights", onShow: renderInsights },
  about: { title: "About", onShow: () => {} },
};

function currentRoute() {
  const name = location.hash.replace(/^#\/?/, "").split("?")[0];
  return ROUTES[name] ? name : "scan";
}

function navigate() {
  const route = currentRoute();
  closeDrawer();
  if (route !== "scan") leaveScan();
  document.querySelectorAll(".view").forEach((view) => (view.hidden = view.dataset.view !== route));
  document.querySelectorAll(".nav__link").forEach((link) => {
    const active = link.dataset.route === route;
    link.classList.toggle("is-active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  document.documentElement.dataset.page = route; // each page has its own accent colour
  moveNavIndicator();
  document.title = `${ROUTES[route].title} · LeafLens`;
  window.scrollTo({ top: 0 });
  ROUTES[route].onShow();
  revealAll($(`#view-${route}`));
}

function initTheme() {
  $("#theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("leaflens-theme", next);
    document.querySelector('meta[name="theme-color"]').content = next === "dark" ? "#060d0a" : "#f4f0e6";
    window.dispatchEvent(new CustomEvent("leaflens:theme"));
  });
}

// ---------------------------------------------------- live status --
function setStatus(kind, text) {
  const chip = $("#status-chip");
  chip.classList.remove("is-live", "is-demo", "is-down");
  chip.classList.add(kind);
  $("#status-text").textContent = text;
}

async function checkHealth() {
  try {
    const health = await getHealth();
    $("#demo-banner").hidden = !health.demo_mode;
    setStatus(health.demo_mode ? "is-demo" : "is-live", health.demo_mode ? "Demo mode" : `${modelName(health.backend)} · live`);
    $("#status-chip").title = health.reason;
    countTo($("#stat-species"), health.num_classes, { duration: 1200 });
  } catch {
    setStatus("is-down", "Offline");
  }
  try {
    renderBloom((await getClasses()).species);
  } catch {
    /* shown on the library page */
  }
}

window.addEventListener("leaflens:offline", (e) => {
  $("#offline-banner").hidden = !e.detail;
  if (e.detail) setStatus("is-down", "Offline");
});

// -------------------------------------------------------- shortcuts --
function initShortcuts() {
  document.addEventListener("keydown", (e) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName);
    if (e.key === "Escape") {
      if (closeDrawer()) return;
      if (currentRoute() === "scan" && !isScanIdle()) resetScan();
      return;
    }
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      if (currentRoute() !== "library") location.hash = "#/library";
      setTimeout(() => $("#library-search").focus(), 60);
      return;
    }
    if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
    if (currentRoute() !== "scan" || !isScanIdle()) return;
    if (e.key.toLowerCase() === "u") pickFile();
    if (e.key.toLowerCase() === "c") startWebcam();
  });
}

// Chart.js: match the app's fonts once it has loaded from the CDN.
window.addEventListener("load", () => {
  if (window.Chart) {
    window.Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    window.Chart.defaults.font.size = 12;
  }
});

initPerf({ toast });
initTheme();
initScan();
initHistory();
initLibrary();
initShortcuts();
initFx();
window.addEventListener("hashchange", navigate);
navigate();
checkHealth();
document.fonts?.ready.then(moveNavIndicator);
if (!sessionStorage.getItem("leaflens-tip")) {
  sessionStorage.setItem("leaflens-tip", "1");
  setTimeout(() => window.matchMedia("(hover: hover)").matches && toast("Tip: press U to upload, C for webcam, ⌘K to search"), 1800);
}
