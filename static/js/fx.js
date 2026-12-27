// Visual effects, written to stay cheap on slow or hot laptops:
//   * pointer effects are batched to one update per frame (no layout thrash)
//   * motion is time-based, so 30 Hz and 144 Hz screens move at the same speed
//   * the pollen canvas draws pre-rendered sprites at max 30 fps
//   * everything stops in Smooth mode, when idle, or in a background tab

import { isLite, onPerfChange } from "./perf.js";

const root = document.documentElement;
const finePointer = window.matchMedia("(hover: hover) and (pointer: fine)").matches;
const motionAllowed = () => !isLite() && !root.classList.contains("is-idle") && !document.hidden;

// --------------------------------------------- pointer effects (batched) --
// One pointermove listener feeds tilt, magnetic buttons and the cursor glow.
function initPointerEffects() {
  if (!finePointer) return;
  const glow = document.querySelector(".cursor-glow");
  let pointer = null;
  let queued = false;
  let tilted = null;
  let magnet = null;

  const resetTilt = () => {
    if (!tilted) return;
    tilted.style.removeProperty("--rx");
    tilted.style.removeProperty("--ry");
    tilted.classList.remove("is-tilting");
    tilted = null;
  };
  const resetMagnet = () => {
    if (!magnet) return;
    magnet.style.transform = "";
    magnet = null;
  };

  function update() {
    queued = false;
    if (!pointer || isLite()) { resetTilt(); resetMagnet(); return; }
    const { x, y, target } = pointer;
    glow.style.transform = `translate3d(${x - 260}px, ${y - 260}px, 0)`;

    const card = target.closest?.("[data-tilt]");
    if (card !== tilted) resetTilt();
    if (card) {
      const r = card.getBoundingClientRect(); // one read per frame, for one element
      const px = (x - r.left) / r.width;
      const py = (y - r.top) / r.height;
      const strength = r.width > 500 ? 2.5 : 5;
      card.classList.add("is-tilting");
      card.style.setProperty("--rx", `${((0.5 - py) * strength).toFixed(2)}deg`);
      card.style.setProperty("--ry", `${((px - 0.5) * strength).toFixed(2)}deg`);
      card.style.setProperty("--mx", `${(px * 100).toFixed(1)}%`);
      card.style.setProperty("--my", `${(py * 100).toFixed(1)}%`);
      tilted = card;
    }

    const button = target.closest?.("[data-magnetic]");
    if (button !== magnet) resetMagnet();
    if (button) {
      const r = button.getBoundingClientRect();
      const dx = x - (r.left + r.width / 2);
      const dy = y - (r.top + r.height / 2);
      button.style.transform = `translate3d(${(dx * 0.12).toFixed(1)}px, ${(dy * 0.2).toFixed(1)}px, 0)`;
      magnet = button;
    }
  }

  document.addEventListener("pointermove", (e) => {
    pointer = { x: e.clientX, y: e.clientY, target: e.target };
    if (!queued) {
      queued = true;
      requestAnimationFrame(update);
    }
  }, { passive: true });
  document.addEventListener("pointerleave", () => { pointer = null; resetTilt(); resetMagnet(); });
  onPerfChange(() => { resetTilt(); resetMagnet(); });
}

// ----------------------------------------------------------- reveal --
let observer = null;
export function revealAll(rootEl = document) {
  const items = rootEl.querySelectorAll(".reveal:not(.is-in)");
  // Background tabs never run observer callbacks: show content straight away.
  if (document.hidden || !("IntersectionObserver" in window) || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    items.forEach((el) => el.classList.add("is-in"));
    return;
  }
  observer ??= new IntersectionObserver(
    (entries) => entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("is-in");
        observer.unobserve(entry.target);
      }
    }),
    { threshold: 0.12 },
  );
  items.forEach((el, i) => {
    el.style.transitionDelay = `${Math.min(i, 5) * 60}ms`;
    observer.observe(el);
  });
  // Safety net: nothing may stay invisible if the observer is slow to report.
  setTimeout(() => items.forEach((el) => {
    if (el.getBoundingClientRect().top < window.innerHeight) el.classList.add("is-in");
  }), 1200);
}

// ----------------------------------------------------------- pollen --
function initPollen() {
  const canvas = document.getElementById("pollen");
  if (!canvas) return;
  const ctx = canvas.getContext("2d", { alpha: true });
  const FRAME_MS = 1000 / 30; // 30 fps is plenty for slow drifting dots
  let w = 0, h = 0, dpr = 1, particles = [], sprite = null, mouse = { x: -999, y: -999 };
  let rafId = 0, lastDraw = 0, lastTime = 0;

  // Draw one soft glowing dot once; every particle reuses it (no per-frame blur).
  function makeSprite() {
    const dark = root.dataset.theme !== "light";
    const size = 32;
    const c = document.createElement("canvas");
    c.width = c.height = size;
    const g = c.getContext("2d");
    const grad = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
    grad.addColorStop(0, dark ? "rgba(225,255,210,1)" : "rgba(70,120,80,0.9)");
    grad.addColorStop(0.25, dark ? "rgba(184,242,160,0.55)" : "rgba(70,120,80,0.35)");
    grad.addColorStop(1, "rgba(184,242,160,0)");
    g.fillStyle = grad;
    g.fillRect(0, 0, size, size);
    sprite = c;
  }

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 1.5); // cap: retina pollen costs 4x for no gain
    w = canvas.clientWidth;
    h = canvas.clientHeight;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const count = Math.round(Math.min(36, (w * h) / 40000));
    particles = Array.from({ length: count }, () => ({
      x: Math.random() * w, y: Math.random() * h,
      s: Math.random() * 7 + 4, // sprite size in px
      vx: (Math.random() - 0.5) * 6, vy: -(Math.random() * 12 + 3), // px per second
      a: Math.random() * 0.45 + 0.2, t: Math.random() * Math.PI * 2,
    }));
  }

  function frame(now) {
    rafId = 0;
    if (!motionAllowed()) return stop();
    rafId = requestAnimationFrame(frame);
    if (now - lastDraw < FRAME_MS - 1) return; // skip: keeps CPU/GPU load at 30 fps
    const dt = Math.min(0.1, (now - (lastTime || now)) / 1000); // seconds, clamped after pauses
    lastDraw = lastTime = now;
    ctx.clearRect(0, 0, w, h);
    for (const p of particles) {
      p.t += dt * 0.6;
      p.x += (p.vx + Math.sin(p.t) * 7) * dt;
      p.y += p.vy * dt;
      const dx = p.x - mouse.x, dy = p.y - mouse.y;
      const d2 = dx * dx + dy * dy;
      if (d2 < 14400) { const d = Math.sqrt(d2) || 1; p.x += (dx / d) * 50 * dt; p.y += (dy / d) * 50 * dt; }
      if (p.y < -12) { p.y = h + 12; p.x = Math.random() * w; }
      if (p.x < -12) p.x = w + 12; else if (p.x > w + 12) p.x = -12;
      ctx.globalAlpha = p.a;
      ctx.drawImage(sprite, p.x - p.s / 2, p.y - p.s / 2, p.s, p.s);
    }
    ctx.globalAlpha = 1;
  }

  function start() {
    if (rafId || !motionAllowed()) return;
    lastTime = 0;
    rafId = requestAnimationFrame(frame);
  }
  function stop() {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = 0;
    if (isLite()) ctx.clearRect(0, 0, w, h); // lite: no pollen at all; idle: freeze in place
  }

  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(resize, 150);
  });
  window.addEventListener("pointermove", (e) => { mouse.x = e.clientX; mouse.y = e.clientY; }, { passive: true });
  window.addEventListener("leaflens:theme", makeSprite);
  document.addEventListener("visibilitychange", () => (document.hidden ? stop() : start()));
  onPerfChange(() => (motionAllowed() ? start() : stop()));
  makeSprite();
  resize();
  start();
}

// --------------------------------------------------- nav indicator --
export function moveNavIndicator() {
  const active = document.querySelector(".nav__link.is-active");
  const indicator = document.querySelector(".nav__indicator");
  if (!active || !indicator) return;
  indicator.style.width = `${active.offsetWidth}px`;
  indicator.style.transform = `translate3d(${active.offsetLeft}px, 0, 0)`;
}

/** Animate a number from 0 to `to` inside `el` (instant in Smooth mode). */
export function countTo(el, to, { decimals = 0, suffix = "", duration = 1400 } = {}) {
  const done = () => (el.textContent = `${to.toFixed(decimals)}${suffix}`);
  if (isLite() || document.hidden || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return done();
  const start = performance.now();
  let finished = false;
  const step = (now) => {
    if (finished) return;
    const t = Math.min(1, (now - start) / duration);
    el.textContent = `${(to * (1 - Math.pow(1 - t, 4))).toFixed(decimals)}${suffix}`;
    if (t < 1) requestAnimationFrame(step);
    else finished = true;
  };
  requestAnimationFrame(step);
  // Safety net: if animation frames are paused, still land on the right number.
  setTimeout(() => { if (!finished) { finished = true; done(); } }, duration + 250);
}

export function initFx() {
  initPointerEffects();
  initPollen();
  revealAll();
  let resizeTimer;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(moveNavIndicator, 100);
  });
}
