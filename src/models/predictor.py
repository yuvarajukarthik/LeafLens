"""Turn an image into species probabilities, for the API and for evaluation.

Four predictors share one interface:
  * KerasPredictor - Model A (models/keras_best.keras)
  * YoloPredictor  - Model B (models/yolo_best.pt)
  * BothPredictor  - the average of A and B, which makes fewer mistakes than either
  * DemoPredictor  - used until a model is trained. Results are SAMPLE results,
                     clearly flagged with demo=True, so the UI can be tested.

Labels always come from class_names.json, never from an assumed order.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.data.preprocess import preprocess_for_keras, preprocess_for_yolo, resize_image

log = logging.getLogger("predictor")

# Sample names shown in demo mode when no dataset folders exist yet.
DEMO_SPECIES = [
    "rose", "hibiscus", "marigold", "jasmine",
    "bougainvillea", "money_plant", "snake_plant", "croton",
]


@dataclass
class Guess:
    """One ranked species guess."""

    label: str
    confidence: float


def rank_top_k(probs: np.ndarray, class_names: list[str], k: int = 3) -> list[Guess]:
    """Top-k species, highest confidence first."""
    if len(probs) != len(class_names):
        raise ValueError(f"Model returned {len(probs)} scores but there are {len(class_names)} labels.")
    order = np.argsort(-probs, kind="stable")[: max(1, min(k, len(class_names)))]
    return [Guess(class_names[i], float(probs[i])) for i in order]


def is_confident(top: Guess, threshold: float) -> bool:
    """A score exactly AT the threshold is kept (>=)."""
    return round(top.confidence, 6) >= round(threshold, 6)


def to_heatmap(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Class activation map: where in the photo the model found evidence (0..1).

    features: (rows, cols, channels) from the last convolution layer.
    weights:  how much each channel counts towards the chosen species.
    """
    heat = np.maximum(features @ weights, 0.0)
    return (heat / heat.max() if heat.max() > 0 else heat).astype(np.float32)


def read_class_names(path: Path) -> list[str]:
    """Load the fixed label order."""
    names = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(names, list) or not names:
        raise ValueError(f"{path} must contain a non-empty JSON list of species names.")
    return [str(n) for n in names]


# ------------------------------------------------------------ predictors --
class BasePredictor:
    """Common interface. Subclasses implement `predict_probs`."""

    backend = "base"
    demo = False

    def __init__(self, class_names: list[str]) -> None:
        self.class_names = class_names

    def predict_probs(self, image_rgb: np.ndarray) -> np.ndarray:
        """Probabilities in class_names order (sums to 1)."""
        raise NotImplementedError

    def predict_batch(self, images_rgb: list[np.ndarray]) -> np.ndarray:
        """Probabilities for many images (subclasses may speed this up)."""
        return np.stack([self.predict_probs(image) for image in images_rgb])

    def explain(self, image_rgb: np.ndarray, class_index: int) -> np.ndarray | None:
        """Heatmap (rows x cols, 0..1) for one species, or None if not supported."""
        return None

    def warmup(self) -> None:
        """Run once on a blank image so the first real request is fast."""
        blank = np.zeros((64, 64, 3), dtype=np.uint8)
        self.predict_probs(blank)
        self.explain(blank, 0)  # the first heatmap is then fast too


class KerasPredictor(BasePredictor):
    backend = "keras"

    def __init__(self, weights: Path, class_names: list[str], size: int) -> None:
        super().__init__(class_names)
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import keras

        from src.data.augment import RandomGaussianBlur

        self.size = size
        self.model = keras.saving.load_model(
            weights, compile=False, custom_objects={"RandomGaussianBlur": RandomGaussianBlur}
        )
        outputs = int(self.model.output_shape[-1])
        if outputs != len(class_names):
            raise ValueError(
                f"Model has {outputs} outputs but class_names.json has {len(class_names)} species. "
                "Retrain after changing the dataset."
            )
        import tensorflow as tf

        # A compiled graph is several times faster than calling the model eagerly.
        spec = tf.TensorSpec([None, size, size, 3], tf.float32)
        self._infer = tf.function(lambda x: self.model(x, training=False), input_signature=[spec])

    def predict_batch(self, images_rgb: list[np.ndarray]) -> np.ndarray:
        batch = np.stack([preprocess_for_keras(image, self.size) for image in images_rgb])
        return self._infer(batch).numpy()

    def predict_probs(self, image_rgb: np.ndarray) -> np.ndarray:
        return self.predict_batch([image_rgb])[0]

    @cached_property
    def _feature_model(self):
        """The base network up to its last convolution layer, compiled for speed."""
        import keras
        import tensorflow as tf

        base = next(layer for layer in self.model.layers if isinstance(layer, keras.Model))
        last_map = next(layer for layer in reversed(base.layers) if len(layer.output.shape) == 4)
        features = keras.Model(base.input, last_map.output)
        spec = tf.TensorSpec([None, self.size, self.size, 3], tf.float32)
        return tf.function(lambda x: features(x * 255.0, training=False), input_signature=[spec])

    def explain(self, image_rgb: np.ndarray, class_index: int) -> np.ndarray | None:
        batch = preprocess_for_keras(image_rgb, self.size)[None]
        kernel = self.model.get_layer("species").get_weights()[0]
        return to_heatmap(self._feature_model(batch).numpy()[0], kernel[:, class_index])


class YoloPredictor(BasePredictor):
    backend = "yolo"

    def __init__(self, weights: Path, class_names: list[str], size: int) -> None:
        super().__init__(class_names)
        from ultralytics import YOLO

        from src.models.yolo_model import yolo_index_to_class

        self.size = size
        self.runs_dir = Path(weights).parent / "yolo_runs"  # keeps Ultralytics' folders out of the project root
        self.model = YOLO(str(weights))
        self.mapping = yolo_index_to_class(self.model.names, class_names)
        self._explain_lock = threading.Lock()  # one heatmap at a time

    def predict_batch(self, images_rgb: list[np.ndarray]) -> np.ndarray:
        batch = [preprocess_for_yolo(image, self.size) for image in images_rgb]
        results = self.model.predict(batch, imgsz=self.size, verbose=False, save=False,
                                     project=str(self.runs_dir), exist_ok=True)
        probs = np.zeros((len(batch), len(self.class_names)), dtype=np.float32)
        for row, result in enumerate(results):
            probs[row, self.mapping] = result.probs.data.cpu().numpy()
        return probs

    def predict_probs(self, image_rgb: np.ndarray) -> np.ndarray:
        return self.predict_batch([image_rgb])[0]

    def explain(self, image_rgb: np.ndarray, class_index: int) -> np.ndarray | None:
        import torch

        network = self.model.model.eval()
        head = network.model[-1]  # convolution -> average -> linear scores
        rgb = cv2.cvtColor(preprocess_for_yolo(image_rgb, self.size), cv2.COLOR_BGR2RGB)
        batch = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0
        captured = []
        with self._explain_lock, torch.no_grad():
            hook = head.conv.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
            try:
                network(batch.to(next(network.parameters()).device))
            finally:
                hook.remove()
            weights = head.linear.weight[int(np.flatnonzero(self.mapping == class_index)[0])]
        return to_heatmap(captured[0][0].permute(1, 2, 0).cpu().numpy(), weights.cpu().numpy())


class BothPredictor(BasePredictor):
    """Averages the scores of both models.

    They tend to make different mistakes, so when one is wrong the other pulls
    the score down and the app says "not sure" instead of naming a wrong plant.
    """

    backend = "both"

    def __init__(self, models: list[BasePredictor]) -> None:
        super().__init__(models[0].class_names)
        self.models = models

    def predict_batch(self, images_rgb: list[np.ndarray]) -> np.ndarray:
        return np.mean([model.predict_batch(images_rgb) for model in self.models], axis=0)

    def predict_probs(self, image_rgb: np.ndarray) -> np.ndarray:
        return self.predict_batch([image_rgb])[0]

    def explain(self, image_rgb: np.ndarray, class_index: int) -> np.ndarray | None:
        maps = [cv2.resize(model.explain(image_rgb, class_index), (10, 10)) for model in self.models]
        average = np.mean(maps, axis=0)
        return average / average.max() if average.max() > 0 else average


class DemoPredictor(BasePredictor):
    """Fake but repeatable results so the app can be tried before training.

    How sure it is depends on how much plant-like colour (green leaves or
    bright flowers) the photo has, so you can test both the normal and the
    "not sure" screens. The species shown is picked from the image fingerprint.
    """

    backend = "demo"
    demo = True

    @staticmethod
    def plant_colour_score(image_rgb: np.ndarray) -> float:
        """0..1: share of pixels that look like leaves or flowers."""
        hsv = cv2.cvtColor(resize_image(image_rgb, 64), cv2.COLOR_RGB2HSV)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        colourful = (sat > 60) & (val > 40)
        green = colourful & (hue >= 25) & (hue <= 95)
        flower = colourful & ~green
        return float(min(1.0, green.mean() + 0.5 * flower.mean()))

    def predict_probs(self, image_rgb: np.ndarray) -> np.ndarray:
        n = len(self.class_names)
        thumb = resize_image(image_rgb, 32)
        seed = int(hashlib.md5(thumb.tobytes()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        top = 0.08 + 0.85 * min(1.0, self.plant_colour_score(image_rgb) * 1.5)
        top = max(top, 1.0 / n)  # with n species the best score is never below 1/n
        if n == 1:
            return np.ones(1, dtype=np.float32)
        # Spread the rest unevenly (but never far above the average share).
        weights = rng.uniform(0.3, 1.7, size=n - 1)
        rest = weights / weights.sum() * (1.0 - top)
        winner = int(rng.integers(n))
        return np.insert(rest, winner, top).astype(np.float32)


# ---------------------------------------------------------------- loading --
def demo_class_names(config: dict[str, Any]) -> list[str]:
    """Species names for demo mode: the dataset's if any, else samples."""
    paths = config["_paths"]
    for path in (paths.model_class_names, paths.class_names):
        if path.exists():
            try:
                return read_class_names(path)
            except ValueError:
                pass
    if paths.raw_dir.exists():
        folders = sorted(d.name for d in paths.raw_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
        if folders:
            return folders
    return list(DEMO_SPECIES)


def find_trained_model(config: dict[str, Any]) -> tuple[str, Path] | None:
    """Pick which trained model to serve, or None if there is none."""
    paths, wanted = config["_paths"], config["api"].get("backend", "auto")
    candidates = {"keras": paths.models_dir / "keras_best.keras", "yolo": paths.models_dir / "yolo_best.pt"}
    if wanted in candidates:
        return (wanted, candidates[wanted]) if candidates[wanted].exists() else None
    active_file = paths.models_dir / "active_model.json"
    if active_file.exists():
        backend = json.loads(active_file.read_text(encoding="utf-8")).get("backend")
        if backend in candidates and candidates[backend].exists():
            return backend, candidates[backend]
    existing = [(b, p) for b, p in candidates.items() if p.exists()]
    return max(existing, key=lambda item: item[1].stat().st_mtime) if existing else None


def build_predictor(name: str, weights: Path, labels: list[str], sizes: dict[str, Any]) -> BasePredictor:
    """Load one trained model."""
    if name == "keras":
        return KerasPredictor(weights, labels, int(sizes["keras_size"]))
    return YoloPredictor(weights, labels, int(sizes["yolo_size"]))


def load_predictor(config: dict[str, Any], backend: str | None = None) -> tuple[BasePredictor, str]:
    """Load the best available predictor. Returns (predictor, reason text)."""
    paths, sizes = config["_paths"], config["preprocess"]
    if os.environ.get("LEAFLENS_DEMO") == "1":
        return DemoPredictor(demo_class_names(config)), "Demo mode was switched on (LEAFLENS_DEMO=1)."
    if backend:
        config = {**config, "api": {**config["api"], "backend": backend}}
    if config["api"].get("backend") == "both":
        single = [find_trained_model({**config, "api": {"backend": name}}) for name in ("keras", "yolo")]
        if all(single) and paths.model_class_names.exists():
            try:
                labels = read_class_names(paths.model_class_names)
                models = [build_predictor(name, weights, labels, sizes) for name, weights in single]
                return BothPredictor(models), "Loaded both models. The app uses their average."
            except Exception:  # e.g. only one of the two libraries is installed
                log.exception("Could not load both models, trying one")
        config = {**config, "api": {**config["api"], "backend": "auto"}}
    found = find_trained_model(config)
    if found is None or not paths.model_class_names.exists():
        return DemoPredictor(demo_class_names(config)), "No trained model found in models/ yet."
    name, weights = found
    try:
        labels = read_class_names(paths.model_class_names)
        return build_predictor(name, weights, labels, sizes), f"Loaded {name} model from {weights.name}."
    except Exception as error:  # broken weights or missing library -> keep the app usable
        log.exception("Could not load the %s model", name)
        return DemoPredictor(demo_class_names(config)), f"Could not load the {name} model ({error})."
