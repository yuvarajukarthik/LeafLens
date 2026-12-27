// Safety badges, oxygen card and "Grow it right": shared by the scan result
// and the plant library. All text comes from data/plant_info.json.

import { h, icon, sourceLinks } from "./ui.js";

const SAFETY = {
  safe: "Safe",
  caution: "Take care",
  toxic: "Toxic",
  unknown: "Not confirmed",
};
const OXYGEN = { lower: [1, "Lower"], medium: [2, "Medium"], higher: [3, "Higher"] };

/** Source links tucked behind a small button, so they never clutter a card. */
function sources(urls) {
  if (!urls?.length) return null;
  return h("details", { class: "sources" }, h("summary", {}, "Sources"), h("p", {}, sourceLinks(urls)));
}

function safetyBadge(who, iconId, entry) {
  const level = entry && SAFETY[entry.level] ? entry.level : "unknown";
  return h("div", { class: `safety safety--${level}` },
    h("div", { class: "safety__head" }, icon(iconId), h("span", {}, who), h("strong", {}, SAFETY[level])),
    h("p", {}, entry?.text || "Not checked yet. Keep it out of reach to be safe."));
}

export function safetySection(info) {
  const safety = info.safety || {};
  return h("section", { class: "extra" },
    h("h3", { class: "extra__title" }, "Is it safe at home?"),
    h("div", { class: "extra__pair" },
      safetyBadge("Pets", "i-paw", safety.pets),
      safetyBadge("Children", "i-child", safety.children)),
    sources(safety.sources));
}

export function oxygenSection(info) {
  const [bars, name] = OXYGEN[info.oxygen?.level] || [];
  if (!bars) return null;
  return h("section", { class: "extra" },
    h("h3", { class: "extra__title" }, "Oxygen level"),
    h("div", { class: "oxygen" },
      h("div", { class: "oxygen__meter", role: "img", "aria-label": `${name} oxygen level, ${bars} out of 3` },
        [1, 2, 3].map((n) => h("span", { class: n <= bars ? "is-on" : "" }))),
      h("strong", {}, name),
      h("p", {}, info.oxygen.text)),
    h("p", { class: "extra__note" },
      info.oxygen.basis === "measured" ? "Based on published measurements of this kind of plant" : "Our estimate from the type of plant",
      ", not measured from your photo. One pot adds very little oxygen to a room."),
    sources(info.oxygen.sources));
}

function soilBar(soil) {
  const label = soil.map((part) => `${part.percent}% ${part.name}`).join(", ");
  return [
    h("div", { class: "soil", role: "img", "aria-label": label },
      soil.map((part, i) => h("span", { class: `soil__part soil__part--${i + 1}`, style: { flexGrow: part.percent } }))),
    h("ul", { class: "soil__list" },
      soil.map((part, i) => h("li", {}, h("i", { class: `soil__part--${i + 1}` }), h("b", {}, `${part.percent}%`), ` ${part.name}`))),
  ];
}

function growRow(title, text) {
  return text ? h("div", { class: "grow__row" }, h("dt", {}, title), h("dd", {}, text)) : null;
}

export function growSection(info) {
  const grow = info.grow;
  if (!grow?.soil?.length) return null;
  return h("section", { class: "extra" },
    h("h3", { class: "extra__title" }, "Grow it right"),
    h("p", { class: "extra__label" }, "Soil mix"),
    soilBar(grow.soil),
    h("p", { class: "extra__note" }, grow.soil_note),
    h("dl", { class: "grow" },
      growRow("Fertilizer", grow.fertilizer),
      growRow("Common pests", grow.pests),
      growRow("What to do", grow.treatment)),
    h("p", { class: "extra__note" }, "Using a spray? Follow the label, test one leaf first, and spray in the evening, away from children, pets and bees."),
    sources(grow.sources));
}

/** Everything above, in reading order. */
export function careExtras(info) {
  return [safetySection(info), growSection(info), oxygenSection(info)];
}
