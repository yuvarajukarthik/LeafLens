// Adaptive performance: keeps LeafLens smooth on slow, hot or low-refresh laptops.
//
// Two visual tiers, set as <html data-perf="rich|lite">:
//   rich - full ambience (moving light, pollen, tilt, glass blur)
//   lite - same layout and colours, but no continuous background effects
//
// Mode (saved in localStorage): "auto" (default), "lite" or "rich".
// In auto mode we start rich on capable machines and drop to lite when:
//   * frames are being DROPPED (judged against the display's own refresh
//     rate, so a 30/48/60 Hz screen is not mistaken for a slow computer),
//   * the CPU reports "serious" pressure (Compute Pressure API: hot laptops),
//   * the battery is low and not charging,
//   * the machine is clearly low-end, or the user prefers reduced motion.
// Ambient effects also pause when the page is idle or the window loses focus.

const KEY = "leaflens-perf";
const root = document.documentElement;
const listeners = new Set();
let mode = localStorage.getItem(KEY) || "auto";
let autoReason = "";

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

export const isLite = () => root.dataset.perf === "lite";
export const perfMode = () => mode;
export const perfReason = () => autoReason;
export function onPerfChange(fn) { listeners.add(fn); }

function apply(tier, reason = "") {
  if (reason) autoReason = reason;
  if (root.dataset.perf === tier) return;
  root.dataset.perf = tier;
  listeners.forEach((fn) => fn(tier));
}

function lowEndHardware() {
  const cores = navigator.hardwareConcurrency || 4;
  const memory = navigator.deviceMemory || 8; // GB, Chrome only
  const saveData = navigator.connection?.saveData;
  if (reducedMotion.matches) return "reduced motion is switched on";
  if (saveData) return "data saver is on";
  if (cores <= 2 || memory <= 2) return "this computer has limited power";
  return "";
}

/** Called by the auto-detectors. Never overrides a manual choice. */
function downgrade(reason) {
  if (mode !== "auto" || isLite()) return;
  apply("lite", reason);
  console.info(`[LeafLens] Smooth mode on: ${reason}`);
}

export function setPerfMode(next) {
  mode = next;
  localStorage.setItem(KEY, next);
  if (next === "lite") apply("lite", "chosen by you");
  else if (next === "rich") apply("rich", "chosen by you");
  else {
    const reason = lowEndHardware();
    apply(reason ? "lite" : "rich", reason || "this computer is keeping up");
    frameWatch.reset();
  }
}

// --------------------------------------------------------- frame watchdog --
// Measures the gap between animation frames. A steady 33 ms gap is just a
// 30 Hz display; what matters is frames that take much longer than usual.
const frameWatch = (() => {
  let last = 0, samples = [], refresh = 0, running = false, strikes = 0;
  const WINDOW = 90; // frames per check (~1.5 s at 60 Hz)

  function tick(now) {
    if (!running) return;
    if (last) samples.push(now - last);
    last = now;
    if (samples.length >= WINDOW) evaluate();
    requestAnimationFrame(tick);
  }

  function evaluate() {
    const sorted = [...samples].sort((a, b) => a - b);
    const median = sorted[Math.floor(sorted.length / 2)];
    // Learn the display's refresh interval from the fastest steady frames.
    const p10 = sorted[Math.floor(sorted.length * 0.1)];
    refresh = refresh ? Math.min(refresh, p10) : p10;
    const dropped = samples.filter((gap) => gap > refresh * 1.7).length / samples.length;
    samples = [];
    const slow = median > 45 || dropped > 0.18; // under ~22 fps, or >18% frames dropped
    strikes = slow ? strikes + 1 : Math.max(0, strikes - 1);
    if (strikes >= 2) downgrade(median > 45 ? "the screen was updating slowly" : "frames were being dropped");
  }

  return {
    start() {
      if (running || document.hidden) return;
      running = true; last = 0; samples = [];
      requestAnimationFrame(tick);
    },
    stop() { running = false; },
    reset() { strikes = 0; samples = []; refresh = 0; },
  };
})();

// Only watch frames while rich effects are running and the page is in use:
// the watchdog itself must never cost anything on a struggling machine.
function updateWatch() {
  if (mode === "auto" && !isLite() && !document.hidden && !root.classList.contains("is-idle")) frameWatch.start();
  else frameWatch.stop();
}

// ------------------------------------------------- heat & battery signals --
function watchPressure() {
  if (!("PressureObserver" in window)) return;
  try {
    const observer = new window.PressureObserver((records) => {
      const state = records.at(-1)?.state;
      if (state === "serious" || state === "critical") downgrade("the computer is running hot");
    });
    observer.observe("cpu", { sampleInterval: 2000 }).catch(() => {});
  } catch {
    /* not supported */
  }
}

async function watchBattery() {
  try {
    const battery = await navigator.getBattery?.();
    if (!battery) return;
    const check = () => {
      if (!battery.charging && battery.level <= 0.2) downgrade("the battery is low");
    };
    battery.addEventListener("levelchange", check);
    battery.addEventListener("chargingchange", check);
    check();
  } catch {
    /* not supported */
  }
}

// -------------------------------------------------------------- idle pause --
// After 25 s without input, or when the window is in the background,
// ambient motion pauses (CSS + canvas). Any input resumes it instantly.
function watchIdle() {
  const IDLE_MS = 25000;
  let timer;
  const setIdle = (idle) => {
    if (root.classList.contains("is-idle") === idle) return;
    root.classList.toggle("is-idle", idle);
    listeners.forEach((fn) => fn(root.dataset.perf));
    updateWatch();
  };
  const wake = () => {
    setIdle(false);
    clearTimeout(timer);
    timer = setTimeout(() => setIdle(true), IDLE_MS);
  };
  ["pointermove", "pointerdown", "keydown", "wheel", "touchstart", "scroll"].forEach((type) =>
    window.addEventListener(type, wake, { passive: true }));
  window.addEventListener("blur", () => setIdle(true));
  window.addEventListener("focus", wake);
  document.addEventListener("visibilitychange", () => (document.hidden ? setIdle(true) : wake()));
  wake();
}

// -------------------------------------------------------------- the switch --
const LABELS = { auto: "Auto", lite: "Smooth", rich: "Rich" };
const NEXT = { auto: "lite", lite: "rich", rich: "auto" };

function initSwitch(toast) {
  const button = document.getElementById("perf-toggle");
  if (!button) return;
  const render = () => {
    const tier = isLite() ? "Smooth" : "Rich";
    button.querySelector("span").textContent = mode === "auto" ? `Auto · ${tier}` : LABELS[mode];
    button.title = `Visual quality: ${LABELS[mode]}${mode === "auto" ? ` (now ${tier.toLowerCase()}: ${autoReason || "detecting"})` : ""}. Click to change.`;
    button.dataset.mode = mode;
  };
  button.addEventListener("click", () => {
    setPerfMode(NEXT[mode]);
    render();
    const text = {
      auto: "Visual quality: Auto. LeafLens adapts to your laptop.",
      lite: "Smooth mode: background effects off for maximum smoothness.",
      rich: "Rich mode: all effects on.",
    }[mode];
    toast?.(text);
  });
  onPerfChange(render);
  render();
}

// -------------------------------------------------------------------- init --
export function initPerf({ toast } = {}) {
  const forced = new URLSearchParams(location.search).get("perf");
  if (forced === "lite" || forced === "rich") mode = forced;
  if (mode === "lite" || mode === "rich") apply(mode, "chosen by you");
  else {
    const reason = lowEndHardware();
    apply(reason ? "lite" : "rich", reason || "this computer is keeping up");
  }
  reducedMotion.addEventListener?.("change", () => reducedMotion.matches && downgrade("reduced motion is switched on"));
  onPerfChange(updateWatch);
  watchIdle();
  watchPressure();
  watchBattery();
  initSwitch(toast);
  updateWatch();
}
