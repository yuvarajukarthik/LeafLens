// Plant Library: searchable, filterable grid + a detail drawer per species.

import { getClasses } from "./api.js";
import { careExtras } from "./care.js";
import { tint } from "./colors.js";
import { $, emptyState, h, icon, skeletons, sourceLinks } from "./ui.js";

let species = [];
let filter = "all";
let lastFocus = null;

function badge(item, index) {
  const el = h("span", { class: "specimen-badge" }, icon("leaf-shape"));
  el.style.setProperty("--r", `${((index * 23) % 50) - 10}deg`);
  return el;
}

function fact(iconId, text) {
  return h("div", {}, icon(iconId), h("span", {}, text || "Not added yet"));
}

function plantCard(item, index) {
  const info = item.info || {};
  const card = h(
    "button",
    { class: "plant-card glass", type: "button", "data-tilt": true, style: { animationDelay: `${Math.min(index, 12) * 45}ms` }, onclick: () => openDrawer(item, index) },
    icon("leaf-shape", "plant-card__leaf"),
    h("div", { class: "plant-card__top" },
      badge(item, index),
      h("div", {}, h("h3", {}, item.display_name), info.scientific_name ? h("p", { class: "plant-card__sci" }, info.scientific_name) : h("p", { class: "plant-card__sci" }, item.label))),
    h("div", { class: "plant-card__facts" }, fact("i-drop", info.watering), fact("i-sun", info.sunlight)),
    h("div", { class: "plant-card__foot" },
      info.verified ? h("span", { class: "badge-ok" }, "Checked") : h("span", { class: "badge-draft" }, "Needs info"),
      h("span", { class: "plant-card__more" }, "Profile", icon("i-arrow"))),
  );
  return tint(card, item.label);
}

// ---------------------------------------------------------------- drawer --
function openDrawer(item, index) {
  const info = item.info || {};
  lastFocus = document.activeElement;
  $("#drawer-body").replaceChildren(
    badge(item, index),
    h("p", { class: "eyebrow" }, h("span", { class: "eyebrow__line" }), "Species profile"),
    h("h2", { id: "drawer-title" }, item.display_name),
    h("p", { class: "plant-card__sci" }, info.scientific_name || "Scientific name not added yet"),
    h("div", { class: "care", style: { marginTop: "1.6rem" } },
      careBlock("i-drop", "Watering", info.watering),
      careBlock("i-sun", "Sunlight", info.sunlight),
      careBlock("i-note", "Notes", info.notes)),
    ...careExtras(info).filter(Boolean),
    h("dl", { class: "drawer__facts" },
      h("dt", {}, "Label"), h("dd", {}, item.label),
      h("dt", {}, "Info status"), h("dd", {}, info.verified ? `Checked${info.verified_on ? ` on ${info.verified_on}` : ""}` : "Not checked yet"),
      info.sources?.length ? [h("dt", {}, "Sources"), h("dd", { class: "drawer__sources" }, sourceLinks(info.sources))] : null,
      h("dt", {}, "Edit in"), h("dd", {}, "data/plant_info.json")),
    h("div", { class: "passport__actions" },
      h("a", { class: "btn btn--primary", href: "#/scan", onclick: closeDrawer }, icon("i-scan"), "Scan a plant")),
  );
  tint($("#drawer-body"), item.label);
  $("#drawer").hidden = false;
  document.body.style.overflow = "hidden";
  $(".drawer__close").focus();
}

function careBlock(iconId, title, text) {
  return h("div", { class: "care__tile" }, h("h3", {}, icon(iconId), title), text ? h("p", {}, text) : h("p", { class: "care__empty" }, "Not added yet"));
}

export function closeDrawer() {
  if ($("#drawer").hidden) return false;
  $("#drawer").hidden = true;
  document.body.style.overflow = "";
  lastFocus?.focus?.();
  return true;
}

// ------------------------------------------------------------------ list --
function matches(item, query) {
  const info = item.info || {};
  const haystack = `${item.display_name} ${item.label} ${info.scientific_name || ""}`.toLowerCase();
  return query.split(/\s+/).every((word) => haystack.includes(word));
}

function renderList() {
  const grid = $("#library-grid");
  const query = $("#library-search").value.trim().toLowerCase();
  let shown = species;
  if (filter === "verified") shown = shown.filter((s) => s.info?.verified);
  if (filter === "draft") shown = shown.filter((s) => !s.info?.verified);
  if (query) shown = shown.filter((s) => matches(s, query));
  $("#count-all").textContent = species.length;
  $("#library-count").textContent = `Showing ${shown.length} of ${species.length} species`;
  grid.replaceChildren();
  if (!shown.length) {
    grid.append(
      emptyState({
        title: "No plants match",
        text: query ? `Nothing found for "${query}". Try a shorter word.` : "No species in this group yet.",
        action: { label: "Show all", href: "#/library", onclick: (e) => { e.preventDefault(); resetFilters(); } },
        art: "i-search",
      }),
    );
    return;
  }
  grid.append(...shown.map(plantCard));
}

function resetFilters() {
  $("#library-search").value = "";
  setFilter("all");
}

function setFilter(value) {
  filter = value;
  document.querySelectorAll("#library-filter button").forEach((b) => b.classList.toggle("is-active", b.dataset.filter === value));
  renderList();
}

export async function renderLibrary(reload = false) {
  const grid = $("#library-grid");
  if (!species.length || reload) {
    grid.replaceChildren(...skeletons(6, "skeleton--card"));
    $("#library-count").textContent = "Loading the collection";
    try {
      const data = await getClasses(reload);
      species = [...data.species].sort((a, b) => a.display_name.localeCompare(b.display_name));
    } catch (error) {
      $("#library-count").textContent = "";
      grid.replaceChildren(
        emptyState({
          title: "Couldn't load the plants",
          text: error.message,
          action: { label: "Try again", href: "#/library", onclick: (e) => { e.preventDefault(); renderLibrary(true); } },
        }),
      );
      return;
    }
  }
  if (!species.length) {
    grid.replaceChildren(emptyState({ title: "No species yet", text: "Add species folders to data/raw and run prepare_data." }));
    return;
  }
  renderList();
}

export function initLibrary() {
  $("#library-search").addEventListener("input", renderList);
  document.querySelectorAll("#library-filter button").forEach((b) => b.addEventListener("click", () => setFilter(b.dataset.filter)));
  document.querySelectorAll("#drawer [data-close]").forEach((el) => el.addEventListener("click", closeDrawer));
}
