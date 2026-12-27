// Talks to the FastAPI server. Every call returns data or throws an Error
// whose message is safe to show to the user.

import { rememberColors } from "./colors.js";

const TIMEOUT_MS = 20000;

async function request(path, options = {}, read = (response) => response.json()) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  let response;
  try {
    response = await fetch(path, { ...options, signal: controller.signal });
  } catch (error) {
    window.dispatchEvent(new CustomEvent("leaflens:offline", { detail: true }));
    throw new Error(
      error.name === "AbortError"
        ? "The server took too long to answer. Please try again."
        : "Can't reach the LeafLens server. Check that it is running.",
    );
  } finally {
    clearTimeout(timer);
  }
  window.dispatchEvent(new CustomEvent("leaflens:offline", { detail: false }));
  let body = null;
  try {
    body = await (response.ok ? read(response) : response.json());
  } catch {
    /* not JSON */
  }
  if (!response.ok) {
    const detail = body && typeof body.detail === "string" ? body.detail : `Server error (${response.status}).`;
    throw new Error(detail);
  }
  return body;
}

export const getHealth = () => request("/health");
export const getMetrics = () => request("/metrics");

let classesPromise = null;
/** Species list (cached for the session; pass true to reload). */
export function getClasses(reload = false) {
  if (!classesPromise || reload) {
    classesPromise = request("/classes").then(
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

export function predict(blob, filename = "photo.jpg") {
  const form = new FormData();
  form.append("file", blob, filename);
  return request("/predict", { method: "POST", body: form });
}

/** Heatmap of the parts of the photo that led to this species. */
export function explain(blob, filename, label) {
  const form = new FormData();
  form.append("file", blob, filename);
  form.append("label", label);
  return request("/explain", { method: "POST", body: form });
}

/** iPhone HEIC photo -> JPG, because most browsers cannot show HEIC. */
export function toJpg(file) {
  const form = new FormData();
  form.append("file", file, file.name || "photo.heic");
  return request("/to-jpg", { method: "POST", body: form }, (response) => response.blob());
}
