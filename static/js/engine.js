// Online version only: runs both models in a background worker of the browser.
// Photos are prepared exactly like src/data/preprocess.py does it.

import * as ort from "../vendor/ort.wasm.min.mjs";

const KERAS_SIZE = 224;
const YOLO_SIZE = 320;
const HEAT_SIZE = 10;

ort.env.wasm.wasmPaths = new URL("../vendor/", import.meta.url).href;
ort.env.wasm.numThreads = 1;

const load = (name) => ort.InferenceSession.create(new URL(`../models/${name}.onnx`, import.meta.url).href);
const models = Promise.all([load("keras"), load("yolo")]);
models.then(() => postMessage({ ready: true }), () => postMessage({ ready: false }));

// ------------------------------------------------------------ resizing --
/** Shrinking: every new pixel is the average of the old pixels it covers (OpenCV INTER_AREA). */
function areaTable(from, to) {
  const scale = from / to;
  return Array.from({ length: to }, (_, i) => {
    const start = i * scale, end = start + scale;
    const cell = Math.min(scale, from - start);
    const last = Math.min(Math.floor(end), from - 1);
    const first = Math.min(Math.ceil(start), last);
    const parts = [];
    if (first - start > 1e-3) parts.push([first - 1, (first - start) / cell]);
    for (let k = first; k < last; k++) parts.push([k, 1 / cell]);
    if (end - last > 1e-3) parts.push([last, Math.min(end - last, 1, cell) / cell]);
    return parts;
  });
}

/** Enlarging: mix the two nearest pixels (OpenCV INTER_LINEAR). */
function linearTable(from, to, areaStyle) {
  const scale = from / to;
  return Array.from({ length: to }, (_, i) => {
    let at, mix;
    if (areaStyle) {
      at = Math.floor(i * scale);
      mix = i + 1 - (at + 1) / scale;
      mix = mix <= 0 ? 0 : mix - Math.floor(mix);
    } else {
      const centre = (i + 0.5) * scale - 0.5;
      at = Math.floor(centre);
      mix = centre - at;
    }
    if (at < 0) return [[0, 1]];
    if (at >= from - 1) return [[from - 1, 1]];
    return [[at, 1 - mix], [at + 1, mix]];
  });
}

/** Resize with one table per direction. `step` = values per pixel in, `channels` = values out. */
function resample(pixels, width, step, channels, columns, rows) {
  const out = new Float32Array(rows.length * columns.length * channels);
  rows.forEach((rowParts, y) => {
    columns.forEach((columnParts, x) => {
      for (let c = 0; c < channels; c++) {
        let sum = 0;
        for (const [sy, wy] of rowParts) {
          for (const [sx, wx] of columnParts) sum += pixels[(sy * width + sx) * step + c] * wx * wy;
        }
        out[(y * columns.length + x) * channels + c] = sum;
      }
    });
  });
  return out;
}

function resizePhoto({ data, width, height }, size) {
  const shrink = Math.max(width, height) > size;
  const area = shrink && width >= size && height >= size;
  const table = (from) => (area ? areaTable(from, size) : linearTable(from, size, shrink));
  return resample(data, width, 4, 3, table(width), table(height)).map(Math.round);
}

/** How much visible detail a photo has (0 = completely blank). */
function photoDetail(photo) {
  const rgb = resizePhoto(photo, 128);
  const gray = Array.from({ length: 128 * 128 }, (_, i) => Math.round(0.299 * rgb[i * 3] + 0.587 * rgb[i * 3 + 1] + 0.114 * rgb[i * 3 + 2]));
  const mean = gray.reduce((a, b) => a + b, 0) / gray.length;
  return Math.sqrt(gray.reduce((a, b) => a + (b - mean) ** 2, 0) / gray.length);
}

// ---------------------------------------------------------- prediction --
const strongest = (map) => map.reduce((a, b) => Math.max(a, b), 0);
const toShare = (map) => {
  const top = strongest(map);
  return top > 0 ? map.map((v) => v / top) : map;
};

/** One heatmap per species: the average of what both models looked at. */
function mixHeat(kerasHeat, yoloHeat, count) {
  const [, rows, cols] = kerasHeat.dims;
  const cells = HEAT_SIZE * HEAT_SIZE;
  return Array.from({ length: count }, (_, s) => {
    const small = Float32Array.from({ length: rows * cols }, (_, i) => Math.max(0, kerasHeat.data[i * count + s]));
    const a = resample(toShare(small), cols, 1, 1, linearTable(cols, HEAT_SIZE), linearTable(rows, HEAT_SIZE));
    const b = toShare(yoloHeat.data.slice(s * cells, (s + 1) * cells).map((v) => Math.max(0, v)));
    const mixed = toShare(a.map((v, i) => (v + b[i]) / 2));
    return Array.from({ length: HEAT_SIZE }, (_, y) => Array.from(mixed.slice(y * HEAT_SIZE, (y + 1) * HEAT_SIZE)));
  });
}

async function analyse(photo) {
  const [keras, yolo] = await models;
  const started = performance.now();
  const forKeras = resizePhoto(photo, KERAS_SIZE).map((v) => v / 255);
  const rgb = resizePhoto(photo, YOLO_SIZE);
  const pixels = YOLO_SIZE * YOLO_SIZE;
  const forYolo = new Float32Array(rgb.length); // YOLO wants all red values first, then green, then blue
  for (let i = 0; i < pixels; i++) for (let c = 0; c < 3; c++) forYolo[c * pixels + i] = rgb[i * 3 + c] / 255;

  const a = await keras.run({ "image:0": new ort.Tensor("float32", forKeras, [1, KERAS_SIZE, KERAS_SIZE, 3]) });
  const b = await yolo.run({ image: new ort.Tensor("float32", forYolo, [1, 3, YOLO_SIZE, YOLO_SIZE]) });
  const scores = Array.from(a["scores:0"].data, (v, i) => (v + b.scores.data[i]) / 2);
  return {
    scores,
    heat: mixHeat(a["heat:0"], b.heat, scores.length),
    detail: photoDetail(photo),
    ms: performance.now() - started,
  };
}

onmessage = async ({ data: { id, photo } }) => {
  try {
    postMessage({ id, result: await analyse(photo) });
  } catch (error) {
    postMessage({ id, error: String(error) });
  }
};
