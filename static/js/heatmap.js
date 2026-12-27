// "Why this plant?": colours the parts of the photo the model looked at most.

import { explain } from "./api.js";
import { $, h, icon, toast } from "./ui.js";

// Heat colours from "ignored" (clear) to "looked at most" (red): [position, r, g, b, alpha]
const RAMP = [
  [0, 20, 60, 160, 0],
  [0.25, 30, 150, 200, 0.25],
  [0.5, 120, 220, 110, 0.45],
  [0.75, 250, 200, 60, 0.6],
  [1, 240, 70, 40, 0.72],
];

function colour(value) {
  const next = Math.max(1, RAMP.findIndex(([at]) => value <= at));
  const [a, b] = [RAMP[next - 1], RAMP[next]];
  const t = (value - a[0]) / (b[0] - a[0]);
  return [1, 2, 3, 4].map((i) => a[i] + (b[i] - a[i]) * t);
}

/** Draw the small grid once, then let the browser stretch it smoothly over the photo. */
function draw(canvas, grid, img) {
  const rows = grid.length, cols = grid[0].length;
  const small = document.createElement("canvas");
  small.width = cols;
  small.height = rows;
  const pixels = new ImageData(cols, rows);
  grid.flat().forEach((value, i) => {
    const [r, g, b, alpha] = colour(value);
    pixels.data.set([r, g, b, alpha * 255], i * 4);
  });
  small.getContext("2d").putImageData(pixels, 0, 0);
  // Same proportions as the photo, so "object-fit: cover" crops both alike.
  const scale = 320 / Math.max(img.naturalWidth, img.naturalHeight);
  canvas.width = Math.round(img.naturalWidth * scale);
  canvas.height = Math.round(img.naturalHeight * scale);
  const context = canvas.getContext("2d");
  context.imageSmoothingQuality = "high";
  context.drawImage(small, 0, 0, canvas.width, canvas.height);
}

export function clearHeatmap() {
  $("#heatmap").classList.remove("is-on");
  $("#heatmap-panel").replaceChildren();
}

/** Add the button under the photo. The heatmap is only computed when asked for. */
export function offerHeatmap(blob, filename, species) {
  const canvas = $("#heatmap");
  let ready = false;
  const text = h("span", {}, "Why this plant?");
  const key = h("p", { class: "heat-key", hidden: true },
    h("span", { class: "heat-key__bar" }),
    `Red areas mattered most when the model chose ${species.display_name}. Clear areas were mostly ignored.`);
  const button = h("button", { class: "btn btn--glass btn--sm", type: "button", "aria-pressed": "false" }, icon("i-eye"), text);

  button.addEventListener("click", async () => {
    if (!ready) {
      button.disabled = true;
      text.textContent = "Looking…";
      try {
        const result = await explain(blob, filename, species.label);
        if (!button.isConnected) return; // a new scan started meanwhile
        if (!result.available) throw new Error("A heatmap needs a trained model.");
        draw(canvas, result.heatmap, $("#preview-img"));
        ready = true;
      } catch (error) {
        text.textContent = "Why this plant?";
        toast(error.message);
        return;
      } finally {
        button.disabled = false;
      }
    }
    const on = canvas.classList.toggle("is-on");
    key.hidden = !on;
    button.setAttribute("aria-pressed", String(on));
    text.textContent = on ? "Hide heatmap" : "Why this plant?";
  });
  $("#heatmap-panel").replaceChildren(button, key);
}
