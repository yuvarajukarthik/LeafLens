// "My Scans": the last 10 results, stored in this browser only (localStorage).

import { getClasses } from "./api.js";
import { tint } from "./colors.js";
import { $, emptyState, h, pct, timeAgo, toast } from "./ui.js";

const KEY = "leaflens-scans";
const LIMIT = 10;

export function loadScans() {
  try {
    const scans = JSON.parse(localStorage.getItem(KEY) || "[]");
    return Array.isArray(scans) ? scans : [];
  } catch {
    return [];
  }
}

function saveScans(scans) {
  try {
    localStorage.setItem(KEY, JSON.stringify(scans.slice(0, LIMIT)));
  } catch {
    // Storage full: drop the oldest half and try once more.
    localStorage.setItem(KEY, JSON.stringify(scans.slice(0, Math.ceil(LIMIT / 2))));
  }
}

/** Shrink a photo to a small JPEG data URL so 10 of them fit in storage.
 *  createImageBitmap decodes and resizes off the main thread where supported. */
export async function makeThumbnail(blob, size = 260) {
  const full = await createImageBitmap(blob);
  const side = Math.min(full.width, full.height);
  const sx = (full.width - side) / 2;
  const sy = (full.height - side) / 2;
  full.close?.();
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob, sx, sy, side, side, { resizeWidth: size, resizeHeight: size, resizeQuality: "medium" });
  } catch {
    bitmap = await createImageBitmap(blob, sx, sy, side, side); // older browsers: no resize options
  }
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  canvas.getContext("2d").drawImage(bitmap, 0, 0, size, size);
  bitmap.close?.();
  return canvas.toDataURL("image/jpeg", 0.72);
}

export function addScan(result, thumbnail) {
  const top = result.guesses[0];
  const scan = {
    id: Date.now(),
    time: Date.now(),
    thumbnail,
    status: result.status,
    name: result.status === "ok" ? result.species.display_name : "Not sure",
    guess: top ? top.display_name : "",
    confidence: top ? top.confidence : 0,
    demo: result.demo,
  };
  saveScans([scan, ...loadScans()]);
}

function ring(value) {
  const r = 20, c = 2 * Math.PI * r;
  const svg = `<svg viewBox="0 0 46 46"><circle class="ring__bg" cx="23" cy="23" r="${r}"/><circle class="ring__fg" cx="23" cy="23" r="${r}" stroke-dasharray="${c}" stroke-dashoffset="${c * (1 - value)}"/></svg>`;
  const el = h("div", { class: "ring", title: `Confidence ${pct(value)}` }, h("span", {}, pct(value)));
  el.insertAdjacentHTML("afterbegin", svg); // static markup, no user text
  return el;
}

function scanCard(scan, index) {
  const sure = scan.status === "ok";
  const card = h(
    "article",
    { class: "scan-card glass", "data-tilt": true, style: { animationDelay: `${index * 50}ms` } },
    h("div", { class: "scan-card__img" },
      h("img", { src: scan.thumbnail, alt: sure ? scan.name : "Unidentified plant", loading: "lazy" }),
      ring(scan.confidence)),
    h(
      "div",
      { class: "scan-card__body" },
      h("div", { class: "scan-card__name" }, scan.name),
      h(
        "div",
        { class: "scan-card__meta" },
        h("span", { class: "mono" }, timeAgo(scan.time)),
        scan.demo ? h("span", { class: "pill pill--demo" }, "Demo") : null,
        sure ? null : h("span", { class: "pill pill--unsure" }, `Maybe ${scan.guess}`),
      ),
    ),
  );
  return sure ? tint(card, scan.name) : card;
}

export async function renderHistory() {
  await getClasses().catch(() => {}); // the plant colours; the page also works without them
  const grid = $("#history-grid");
  const clearBtn = $("#btn-clear-history");
  const scans = loadScans();
  grid.replaceChildren();
  clearBtn.hidden = scans.length === 0;
  if (!scans.length) {
    grid.append(
      emptyState({
        title: "No scans yet",
        text: "Photos you scan will appear here, so you can look back at your plants.",
        action: { label: "Scan a plant", href: "#/scan" },
      }),
    );
    return;
  }
  grid.append(...scans.map(scanCard));
}

export function initHistory() {
  $("#btn-clear-history").addEventListener("click", () => {
    if (!confirm("Remove all saved scans from this device?")) return;
    localStorage.removeItem(KEY);
    renderHistory();
    toast("Your scan history was cleared.");
  });
}
