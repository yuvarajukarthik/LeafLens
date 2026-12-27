// Online version only: replaces api.js, so the page works without a server.
// Same functions, but the models run in this browser (see engine.js).

import { rememberColors } from "./colors.js";
import { toast } from "./ui.js";

const MAX_SIDE = 4096; // phones cannot hold bigger photos in a canvas
const BAD_PHOTO = "This file is not a readable image. Please upload a JPG, PNG, WEBP or HEIC photo.";
const NOT_SURE = "Hmm, I'm not sure. Try a clearer photo with the whole plant in view.";
const BLANK = "This photo looks blank or very dark. Try again in good light with the plant in view.";

const engine = new Worker(new URL("./engine.js", import.meta.url), { type: "module" });
const waiting = new Map();
let nextId = 1;
let ready = false;
let last = { blob: null, result: null }; // the heatmaps of the newest photo

engine.onmessage = ({ data }) => {
  if ("ready" in data) {
    ready = data.ready;
    return;
  }
  const { resolve, reject } = waiting.get(data.id);
  waiting.delete(data.id);
  if (data.error) {
    console.error(data.error);
    reject(new Error("The models could not be loaded. Check your internet connection and refresh the page."));
  } else resolve(data.result);
};

async function readJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error("This page could not load. Check your internet connection and refresh.");
  return response.json();
}

let classesPromise = null;
/** Species list (cached for the session; pass true to reload). */
export function getClasses(reload = false) {
  if (!classesPromise || reload) {
    classesPromise = readJson("data/classes.json").then(
      (data) => {
        rememberColors(data.species);
        return data;
      },
      (error) => {
        classesPromise = null;
        throw error;
      },
    );
  }
  return classesPromise;
}

export const getMetrics = () => readJson("data/metrics.json");

export async function getHealth() {
  const { count, settings } = await getClasses();
  return {
    status: "ok", model_loaded: true, backend: "both", demo_mode: false, num_classes: count,
    reason: "Both models run in your browser. Your photos stay on this device.",
    confidence_threshold: settings.confidence_threshold,
  };
}

/** Photo file -> canvas. */
async function draw(blob, maxSide) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none" });
  } catch {
    throw new Error(BAD_PHOTO);
  }
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.imageSmoothingQuality = "high";
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close?.();
  return canvas;
}

async function analyse(blob) {
  if (last.blob === blob) return last.result;
  const canvas = await draw(blob, MAX_SIDE);
  const { data, width, height } = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
  if (!ready) toast("Getting the models ready. This is only slow the first time…", 6000);
  const result = await new Promise((resolve, reject) => {
    const id = nextId++;
    waiting.set(id, { resolve, reject });
    engine.postMessage({ id, photo: { data, width, height } }, [data.buffer]);
  });
  last = { blob, result };
  return result;
}

export async function predict(blob) {
  const [{ species, settings }, { scores, detail, ms }] = await Promise.all([getClasses(), analyse(blob)]);
  const guesses = species
    .map((s, i) => ({ label: s.label, display_name: s.display_name, confidence: scores[i], info: s.info }))
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, settings.top_k);
  const [top] = guesses;
  const blank = detail < settings.min_image_detail;
  const sure = top.confidence >= settings.confidence_threshold && !blank;
  return {
    status: sure ? "ok" : "not_sure",
    message: sure ? `This looks like ${top.display_name}.` : blank ? BLANK : NOT_SURE,
    species: sure ? top : null,
    guesses,
    info: sure ? top.info : null,
    threshold: settings.confidence_threshold,
    demo: false,
    backend: "both",
    latency_ms: ms,
  };
}

/** Heatmap of the parts of the photo that led to this species. */
export async function explain(blob, _filename, label) {
  const [{ species }, { heat }] = await Promise.all([getClasses(), analyse(blob)]);
  const index = species.findIndex((s) => s.label === label);
  return { available: true, label, display_name: species[index].display_name, heatmap: heat[index] };
}

/** iPhone HEIC photo -> JPG. Safari can read HEIC itself; other browsers need a small library. */
export async function toJpg(file) {
  let canvas;
  try {
    canvas = await draw(file, 1600);
  } catch {
    try {
      toast("Converting your iPhone photo. This can take about 10 seconds…", 10000);
      const { heicTo } = await import("../vendor/heic-to.min.js");
      canvas = await draw(await heicTo({ blob: file, type: "image/jpeg", quality: 0.95 }), 1600);
    } catch {
      throw new Error("This iPhone (HEIC) photo could not be read. Please save it as JPG and try again.");
    }
  }
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
}
