// The flower on the Scan page: one petal for every species the model knows.

import { plantColor } from "./colors.js";
import { $, svgEl } from "./ui.js";

const CENTRE = 200;
const HINT = "One petal per plant";

/** A petal pointing up from the centre. */
function petalPath(inner, outer, halfWidth) {
  const at = (share) => CENTRE - inner - (outer - inner) * share;
  return `M200 ${at(0)} C ${200 + halfWidth * 0.7} ${at(0.3)}, ${200 + halfWidth * 1.35} ${at(0.86)}, 200 ${at(1)}`
    + ` C ${200 - halfWidth * 1.35} ${at(0.86)}, ${200 - halfWidth * 0.7} ${at(0.3)}, 200 ${at(0)} Z`;
}

function petal(item, angle, inner, outer, halfWidth, className) {
  const group = svgEl("g", { class: `petal ${className}`, transform: `rotate(${angle.toFixed(2)} 200 200)` });
  const shape = petalPath(inner, outer, halfWidth);
  group.append(
    svgEl("path", { d: shape, fill: plantColor(item.label) }),
    svgEl("path", { d: shape, fill: "url(#g-petal)" }),
    svgEl("path", { d: `M200 ${CENTRE - inner - 8} L 200 ${CENTRE - outer + 26}`, class: "petal__vein" }),
  );
  group.addEventListener("pointerenter", () => ($("#bloom-name").textContent = item.display_name));
  return group;
}

export function renderBloom(species) {
  if (!species.length) return;
  const step = 360 / species.length;
  const halfWidth = Math.min(46, Math.tan(Math.PI / species.length) * 150);
  const outerRing = species.map((item, i) => petal(item, i * step, 30, 170, halfWidth, ""));
  const innerRing = species.map((item, i) => petal(item, (i + 0.5) * step, 24, 104, halfWidth * 0.62, "petal--inner"));
  $("#bloom-petals").replaceChildren(...outerRing, ...innerRing);
  $("#bloom").addEventListener("pointerleave", () => ($("#bloom-name").textContent = HINT));
}
