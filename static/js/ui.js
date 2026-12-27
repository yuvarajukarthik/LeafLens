// Small DOM helpers shared by every page. All text goes through textContent,
// so names from plant_info.json can never inject HTML.

export const $ = (selector, root = document) => root.querySelector(selector);

const SVG_NS = "http://www.w3.org/2000/svg";

/** Create an element: h("div", {class: "card"}, "text", childNode, ...) */
export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === false || value == null) continue;
    if (key === "class") el.className = value;
    else if (key === "style" && typeof value === "object") Object.assign(el.style, value);
    else if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

/** An inline icon from the sprite in index.html, e.g. icon("i-drop"). */
export function icon(id, className = "") {
  const svg = document.createElementNS(SVG_NS, "svg");
  if (className) svg.setAttribute("class", className);
  if (id === "leaf-shape") svg.setAttribute("viewBox", "0 0 100 100");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(SVG_NS, "use");
  use.setAttribute("href", `#${id}`);
  svg.append(use);
  return svg;
}

export function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  return el;
}

export const pct = (x) => `${Math.round((x || 0) * 100)}%`;

export function timeAgo(timestamp) {
  const s = Math.max(1, Math.round((Date.now() - timestamp) / 1000));
  if (s < 60) return "just now";
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min ago`;
  const hrs = Math.round(m / 60);
  if (hrs < 24) return `${hrs} h ago`;
  const d = Math.round(hrs / 24);
  return d === 1 ? "yesterday" : `${d} days ago`;
}

let toastTimer;
export function toast(message, ms = 3200) {
  const el = $("#toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), ms);
}

/** A friendly "nothing here" block with an optional button. */
export function emptyState({ title, text, action, art = "leaf-shape" }) {
  return h(
    "div",
    { class: "empty" },
    icon(art, "empty__art"),
    h("h2", {}, title),
    h("p", {}, text),
    action ? h("a", { class: "btn btn--primary btn--lg", href: action.href, onclick: action.onclick }, action.label) : null,
  );
}

export function skeletons(count, className) {
  return Array.from({ length: count }, () => h("div", { class: `skeleton ${className}` }));
}

/** Read a CSS variable (used to colour charts to match the theme). */
export const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** Run after layout: on the next animation frame, or after 120 ms if frames are
 *  paused (hidden, minimised or covered windows) - whichever comes first. */
export function nextFrame(fn) {
  let done = false;
  const run = () => {
    if (done) return;
    done = true;
    fn();
  };
  if (!document.hidden) requestAnimationFrame(run);
  setTimeout(run, document.hidden ? 0 : 120);
}


/** "Checked against: rhs.org.uk · extension.psu.edu" with safe external links. */
export function sourceLinks(urls = []) {
  const links = [];
  for (const url of urls) {
    let host;
    try {
      const parsed = new URL(url);
      if (!/^https?:$/.test(parsed.protocol)) continue; // only web links
      host = parsed.hostname.replace(/^www\./, "");
    } catch {
      continue;
    }
    if (links.length) links.push(" · ");
    links.push(h("a", { href: url, target: "_blank", rel: "noopener noreferrer" }, host));
  }
  return links;
}

/** "both" -> "YOLO + Keras" (the app averages the two models). */
export const modelName = (backend) => (backend === "both" ? "YOLO + Keras" : backend);
