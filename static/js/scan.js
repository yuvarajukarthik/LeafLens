// Scan page: drop / upload / webcam -> HUD analysis -> Plant Passport.

import { predict, toJpg } from "./api.js";
import { careExtras } from "./care.js";
import { tint, untint } from "./colors.js";
import { countTo } from "./fx.js";
import { clearHeatmap, offerHeatmap } from "./heatmap.js";
import { addScan, makeThumbnail } from "./history.js";
import { $, h, icon, modelName, nextFrame, pct, sourceLinks, svgEl, toast } from "./ui.js";

const MIN_SCAN_MS = 1500; // let the beam sweep and the pipeline tick through
const STEPS = [
  { label: "Decode & verify image", key: "decode" },
  { label: "Colour correction to RGB", key: "color" },
  { label: "Resize & normalise", key: "resize" },
  { label: "Neural network inference", key: "infer" },
  { label: "Rank species & check confidence", key: "rank" },
];

let webcamStream = null;
let previewUrl = null;
let busy = false;
let stepTimers = [];

// ------------------------------------------------------------- states --
function setState(state) {
  $("#view-scan").dataset.state = state;
  $("#result").hidden = state !== "analysis";
}

function showConsole(part) {
  $("#dropzone").hidden = part !== "dropzone";
  $("#webcam").hidden = part !== "webcam";
}

export function resetScan() {
  stopWebcam();
  busy = false;
  stepTimers.forEach(clearTimeout);
  $("#passport-slot").replaceChildren();
  $("#result").classList.remove("is-scanning", "is-done");
  showConsole("dropzone");
  setState("idle");
}

// -------------------------------------------------------------- input --
export function pickFile() {
  if (!busy) $("#file-input").click();
}

async function handleFile(file) {
  if (!file || busy) return;
  // Some devices label iPhone photos as a generic file, so the name counts too.
  const isHeic = /\.hei[cf]$/i.test(file.name || "") || /^image\/hei[cf]/.test(file.type);
  if (!isHeic && file.type && !file.type.startsWith("image/")) {
    startAnalysisView(null);
    finishPipeline(false);
    renderError("That file isn't a photo. Please choose a JPG, PNG, WEBP or HEIC image.");
    return;
  }
  let photo = file;
  if (isHeic) {
    busy = true;
    toast("Converting your iPhone photo…");
    try {
      photo = await toJpg(file);
    } catch (error) {
      startAnalysisView(null);
      finishPipeline(false);
      renderError(error.message);
      return;
    } finally {
      busy = false;
    }
  }
  await runScan(photo, file.name?.replace(/\.hei[cf]$/i, ".jpg") || "photo.jpg");
}

function specimenId() {
  const now = new Date();
  const stamp = now.toLocaleString(undefined, { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });
  return `Specimen LL-${Date.now().toString(36).slice(-6).toUpperCase()} · ${stamp}`;
}

function startAnalysisView(blob) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = blob ? URL.createObjectURL(blob) : null;
  const img = $("#preview-img");
  img.hidden = !blob;
  if (blob) {
    img.decoding = "async"; // decode off the main thread: no hitch when the photo appears
    img.src = previewUrl;
  }
  $("#analysis-id").textContent = specimenId();
  $("#specimen-meta").replaceChildren();
  $("#hud-points").replaceChildren();
  clearHeatmap();
  untint($("#result"));
  $("#passport-slot").replaceChildren();
  setState("analysis");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// ----------------------------------------------------------- pipeline --
function renderPipeline() {
  const list = $("#pipeline-steps");
  list.replaceChildren(
    ...STEPS.map((s, i) =>
      h("li", { class: "pipeline__step", "data-key": s.key },
        h("span", { class: "pipeline__icon" }, icon("i-check")),
        h("span", {}, s.label),
        h("span", { class: "mono" }, `0${i + 1}`)),
    ),
  );
  $("#pipeline").classList.remove("is-collapsed");
  setPipelineState("Running", true);
}

function setPipelineState(text, live) {
  const el = $("#pipeline-state");
  el.replaceChildren(live ? h("span", { class: "live-dot" }) : icon("i-check"), text.toUpperCase());
}

function markStep(index, state, note) {
  const step = $("#pipeline-steps").children[index];
  if (!step) return;
  step.classList.remove("is-active", "is-done");
  step.classList.add(state);
  if (note) step.lastChild.textContent = note;
}

function animatePipeline() {
  stepTimers.forEach(clearTimeout);
  stepTimers = [];
  // Steps 1-3 are quick; step 4 stays active until the server answers.
  [0, 1, 2].forEach((i) => {
    stepTimers.push(setTimeout(() => markStep(i, "is-active"), i * 260));
    stepTimers.push(setTimeout(() => markStep(i, "is-done"), i * 260 + 240));
  });
  stepTimers.push(setTimeout(() => markStep(3, "is-active"), 780));
}

function finishPipeline(ok, latencyMs) {
  stepTimers.forEach(clearTimeout);
  const steps = $("#pipeline-steps").children;
  if (ok) {
    for (let i = 0; i < steps.length; i++) markStep(i, "is-done");
    if (latencyMs != null) markStep(3, "is-done", `${Math.round(latencyMs)} ms`);
    setPipelineState("Complete", false);
    setTimeout(() => $("#pipeline").classList.add("is-collapsed"), 1400);
  } else {
    setPipelineState("Stopped", false);
    [...steps].forEach((s) => s.classList.remove("is-active"));
  }
}

function sprinkleFeaturePoints() {
  const layer = $("#hud-points");
  layer.replaceChildren();
  const count = 9;
  for (let i = 0; i < count; i++) {
    const x = 18 + Math.random() * 64;
    const y = 16 + Math.random() * 66;
    const point = h("span", { "data-label": i % 3 === 0 ? `PT-${String(i + 1).padStart(2, "0")}` : "" });
    point.style.left = `${x}%`;
    point.style.top = `${y}%`;
    point.style.animationDelay = `${300 + i * 110}ms`;
    layer.append(point);
  }
}

// --------------------------------------------------------------- scan --
async function runScan(blob, filename) {
  busy = true;
  startAnalysisView(blob);
  const result = $("#result");
  result.classList.remove("is-done");
  result.classList.add("is-scanning");
  renderPipeline();
  animatePipeline();
  sprinkleFeaturePoints();

  try {
    const [response] = await Promise.all([
      predict(blob, filename),
      new Promise((resolve) => setTimeout(resolve, MIN_SCAN_MS)),
    ]);
    finishPipeline(true, response.latency_ms);
    result.classList.remove("is-scanning");
    result.classList.add("is-done");
    renderMeta(response);
    if (response.status === "ok") {
      renderPassport(response);
      if (!response.demo) offerHeatmap(blob, filename, response.species);
    } else {
      renderUnsure(response);
    }
    saveToHistory(response, blob);
  } catch (error) {
    finishPipeline(false);
    result.classList.remove("is-scanning");
    renderError(error.message);
  } finally {
    busy = false;
  }
}

function renderMeta(r) {
  const img = $("#preview-img");
  const item = (k, v) => h("span", {}, `${k} `, h("b", {}, v));
  const size = img.naturalWidth ? `${img.naturalWidth}×${img.naturalHeight}` : "–";
  $("#specimen-meta").replaceChildren(
    item("Model", r.demo ? "DEMO" : modelName(r.backend).toUpperCase()),
    item("Inference", `${Math.round(r.latency_ms)} ms`),
    item("Threshold", pct(r.threshold)),
    item("Input", size),
  );
}

/** Save to My Scans when the browser is idle, so it never competes with the result animation. */
function saveToHistory(response, blob) {
  const idle = window.requestIdleCallback || ((fn) => setTimeout(fn, 600));
  idle(async () => {
    try {
      addScan(response, await makeThumbnail(blob));
    } catch (error) {
      console.warn("Could not save scan", error);
    }
  }, { timeout: 3000 });
}

// ------------------------------------------------------------- webcam --
export async function startWebcam() {
  if (busy) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    toast("This browser can't use a webcam. Try uploading a photo instead.");
    return;
  }
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 960 } },
      audio: false,
    });
  } catch (error) {
    const blocked = error.name === "NotAllowedError";
    toast(blocked ? "Camera access was blocked. Allow it in your browser settings, or upload a photo." : "No camera found. Try uploading a photo instead.");
    return;
  }
  $("#webcam-video").srcObject = webcamStream;
  showConsole("webcam");
}

function stopWebcam() {
  webcamStream?.getTracks().forEach((track) => track.stop());
  webcamStream = null;
}

function capture() {
  const video = $("#webcam-video");
  if (!video.videoWidth) {
    toast("The camera is still starting. Try again in a moment.");
    return;
  }
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  stopWebcam();
  showConsole("dropzone");
  canvas.toBlob((blob) => runScan(blob, "webcam.jpg"), "image/jpeg", 0.92);
}

// ---------------------------------------------------------- vine meter --
// A glowing vine that grows to the confidence level, sprouting leaves.
function vineMeter(confidence, threshold) {
  const pathD = "M14 66 C 54 66, 64 30, 108 34 S 164 74, 208 56 S 272 20, 306 30";
  const svg = svgEl("svg", { viewBox: "0 0 320 96", role: "img", "aria-label": `Confidence ${pct(confidence)}` });
  const track = svgEl("path", { d: pathD, class: "vine__track" });
  const glow = svgEl("path", { d: pathD, class: "vine__glow" }); // cheap glow: a wide faint stroke
  const stem = svgEl("path", { d: pathD, class: "vine__stem" });
  svg.append(track, glow, stem);

  const number = h("span", {}, "0");
  const wrap = h(
    "div",
    { class: "vine" },
    h("div", { class: "vine__label" },
      h("div", {}, h("div", { class: "mono" }, "Confidence"), h("div", { class: "vine__hint mono", style: { marginTop: "0.3rem", opacity: 0.8 } }, "Longer vine = surer match")),
      h("span", { class: "vine__pct" }, number, h("small", {}, "%"))),
    svg,
    h("div", { class: "vine__scale mono" }, h("span", {}, "0"), h("span", {}, `Threshold ${pct(threshold)}`), h("span", {}, "100")),
  );

  nextFrame(() => {
    const length = stem.getTotalLength();
    for (const path of [stem, glow]) {
      path.style.strokeDasharray = `${length}`;
      path.style.strokeDashoffset = `${length}`;
    }
    [0.1, 0.23, 0.36, 0.49, 0.62, 0.75, 0.88].forEach((at, i) => {
      const p = stem.getPointAtLength(length * at);
      const ahead = stem.getPointAtLength(Math.min(length, length * at + 1));
      const angle = (Math.atan2(ahead.y - p.y, ahead.x - p.x) * 180) / Math.PI;
      const tilt = i % 2 ? angle + 50 : angle - 50; // alternate above / below the stem
      const g = svgEl("g", { transform: `translate(${p.x} ${p.y}) rotate(${tilt + 90})` });
      const leaf = svgEl("use", { href: "#leaf-shape", width: 26, height: 26, x: -13, y: -24, class: "vine__leaf" });
      g.append(leaf);
      svg.insertBefore(g, stem);
      if (at <= confidence) setTimeout(() => leaf.classList.add("is-grown"), 300 + at * 1600);
    });
    const tip = stem.getPointAtLength(length * Math.max(0.02, confidence));
    const bud = svgEl("circle", { cx: tip.x, cy: tip.y, r: 5.5, class: "vine__bud" });
    svg.append(bud);
    stem.getBoundingClientRect(); // commit the start position before animating
    stem.style.strokeDashoffset = glow.style.strokeDashoffset = `${length * (1 - confidence)}`;
    bud.classList.add("is-grown");
    countTo(number, confidence * 100, { duration: 1700 });
  });
  return wrap;
}

// ------------------------------------------------------------ results --
function rankedGuesses(guesses, title) {
  const rows = guesses.map((g, i) => {
    const bar = h("span");
    nextFrame(() => nextFrame(() => (bar.style.transform = `scaleX(${Math.max(0.01, g.confidence).toFixed(3)})`)));
    return tint(h("div", { class: "guess" },
      h("span", { class: "guess__rank" }, `#${i + 1}`),
      h("span", { class: "guess__name" }, g.display_name),
      h("span", { class: "guess__pct" }, pct(g.confidence)),
      h("span", { class: "guess__bar", style: { gridColumn: "2 / 4" } }, bar)), g.display_name);
  });
  return h("div", { class: "guesses" }, h("div", { class: "mono guesses__title" }, title), rows);
}

function careTile(iconId, title, text) {
  return h("div", { class: "care__tile" },
    h("h3", {}, icon(iconId), title),
    text ? h("p", {}, text) : h("p", { class: "care__empty" }, "Not added yet"));
}

function copySummary(r) {
  const lines = r.status === "ok"
    ? [`LeafLens: ${r.species.display_name} (${pct(r.species.confidence)} confidence)`]
    : ["LeafLens: not sure"];
  lines.push(`Top 3: ${r.guesses.map((g) => `${g.display_name} ${pct(g.confidence)}`).join(", ")}`);
  if (r.demo) lines.push("(Demo result: sample only)");
  navigator.clipboard?.writeText(lines.join("\n")).then(
    () => toast("Result copied to clipboard"),
    () => toast("Couldn't copy. Your browser blocked the clipboard."),
  );
}

function actions(r) {
  return h("div", { class: "passport__actions" },
    h("button", { class: "btn btn--primary btn--lg", type: "button", onclick: resetScan, "data-magnetic": true }, icon("i-scan"), "Scan another"),
    r ? h("button", { class: "btn btn--glass btn--lg", type: "button", onclick: () => copySummary(r) }, icon("i-copy"), "Copy") : null,
    h("a", { class: "btn btn--glass btn--lg", href: "#/library" }, icon("i-book"), "Library"));
}

function renderPassport(r) {
  const info = r.info || {};
  const c = r.species.confidence;
  const band = c >= 0.75 ? ["High confidence", ""] : c >= 0.5 ? ["Good match", ""] : ["Possible match", " confidence-band--mid"];
  const card = h("article", { class: "passport glass", "data-tilt": true },
    h("div", { class: "passport__head" },
      h("span", { class: "seal" }, "Plant Passport"),
      r.demo ? h("span", { class: "demo-tag", title: "No trained model yet. This is a sample result." }, "Demo result") : h("span", { class: "mono" }, "Verified by model")),
    h("h2", { class: "passport__name" }, r.species.display_name),
    info.scientific_name ? h("p", { class: "passport__sci" }, info.scientific_name) : null,
    h("span", { class: `confidence-band${band[1]}` }, icon("i-shield"), band[0]),
    vineMeter(c, r.threshold),
    rankedGuesses(r.guesses, "Ranked candidates"),
    h("div", { class: "care" },
      careTile("i-drop", "Watering", info.watering),
      careTile("i-sun", "Sunlight", info.sunlight),
      careTile("i-note", "Notes", info.notes)),
    careExtras(info),
    info.verified
      ? h("p", { class: "source-note" }, icon("i-check"), h("span", {}, "Care tips checked against: ", sourceLinks(info.sources)))
      : h("p", { class: "draft-note" }, icon("i-info"), "Care tips not checked yet. Edit data/plant_info.json to update them."),
    actions(r));
  tint($("#result"), r.species.display_name);
  $("#passport-slot").replaceChildren(card);
}

function renderUnsure(r) {
  const card = h("article", { class: "unsure glass" },
    icon("leaf-shape", "unsure__art"),
    r.demo ? h("span", { class: "demo-tag" }, "Demo result") : null,
    h("h2", {}, "Hmm, I'm not sure."),
    h("p", {}, "Try a clearer photo with the whole plant in view, in good light."),
    rankedGuesses(r.guesses, "Closest candidates (below threshold)"),
    actions(r));
  $("#passport-slot").replaceChildren(card);
}

function renderError(message) {
  const card = h("article", { class: "unsure glass is-error", role: "alert" },
    icon("leaf-shape", "unsure__art"),
    h("h2", {}, "That didn't work."),
    h("p", {}, message),
    h("div", { class: "passport__actions" },
      h("button", { class: "btn btn--primary btn--lg", type: "button", onclick: () => { resetScan(); pickFile(); } }, icon("i-upload"), "Choose another photo"),
      h("button", { class: "btn btn--glass btn--lg", type: "button", onclick: resetScan }, "Back")));
  $("#result").classList.remove("is-scanning");
  $("#passport-slot").replaceChildren(card);
}

// -------------------------------------------------------------- setup --
export function initScan() {
  const dropzone = $("#dropzone");
  const input = $("#file-input");

  $("#btn-upload").addEventListener("click", (e) => { e.stopPropagation(); pickFile(); });
  $("#btn-webcam").addEventListener("click", (e) => { e.stopPropagation(); startWebcam(); });
  $("#btn-capture").addEventListener("click", capture);
  $("#btn-webcam-cancel").addEventListener("click", resetScan);
  $("#btn-back").addEventListener("click", resetScan);
  dropzone.addEventListener("click", pickFile);
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pickFile(); }
  });
  input.addEventListener("change", () => {
    handleFile(input.files[0]);
    input.value = ""; // allow choosing the same file again
  });

  ["dragenter", "dragover"].forEach((type) =>
    dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.add("is-dragover"); }));
  ["dragleave", "drop"].forEach((type) =>
    dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.remove("is-dragover"); }));
  dropzone.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  document.addEventListener("paste", (e) => {
    if (location.hash && !location.hash.startsWith("#/scan")) return;
    const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
    if (item) handleFile(item.getAsFile());
  });
}

export function leaveScan() {
  stopWebcam();
  if (!$("#webcam").hidden) showConsole("dropzone");
}

export const isScanIdle = () => $("#view-scan").dataset.state === "idle" && !busy;
