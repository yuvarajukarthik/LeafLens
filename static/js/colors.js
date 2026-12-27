// Every plant has its own colour ("color" in data/plant_info.json).
// Species without one get a steady colour from this palette instead.

const PALETTE = ["#6fbf8b", "#e8718d", "#e9b44c", "#7fa8e0", "#b58be0", "#f28a5c", "#55b8b0", "#c9cf5e"];
const known = new Map(); // label and display name -> colour

const isHex = (value) => /^#[0-9a-f]{6}$/i.test(value || "");

/** Called once the species list has loaded. */
export function rememberColors(species) {
  for (const item of species) {
    if (!isHex(item.info?.color)) continue;
    known.set(item.label, item.info.color);
    known.set(item.display_name, item.info.color);
  }
}

/** The colour of a plant, by label or display name. */
export function plantColor(name) {
  if (known.has(name)) return known.get(name);
  let hash = 0;
  for (const ch of name || "") hash = (hash * 31 + ch.charCodeAt(0)) >>> 0;
  return PALETTE[hash % PALETTE.length];
}

/** Give an element (and everything inside it) a plant's colour. */
export function tint(el, name) {
  el.classList.add("tinted");
  el.style.setProperty("--plant", plantColor(name));
  return el;
}

export function untint(el) {
  el.classList.remove("tinted");
  el.style.removeProperty("--plant");
}
