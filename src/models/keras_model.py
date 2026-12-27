"""Model A: Keras transfer learning (EfficientNetB0 / MobileNetV3).

Stage 1 trains only a new classification head on a frozen ImageNet base.
Stage 2 unfreezes the top layers of the base and fine-tunes with a small
learning rate. The best epoch (by validation macro-F1) is kept.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.data.preprocess import NORMALISE_SCALE, load_image, resize_image

log = logging.getLogger("keras_model")

BACKBONES = {
    "efficientnetb0": "EfficientNetB0",
    "mobilenetv3small": "MobileNetV3Small",
    "mobilenetv3large": "MobileNetV3Large",
}


# ---------------------------------------------------------------- caching --
def list_split(split_dir: Path, class_names: list[str]) -> tuple[list[Path], np.ndarray]:
    """All image paths of one split and their integer labels (class_names order)."""
    paths, labels = [], []
    for index, label in enumerate(class_names):
        for path in sorted((split_dir / label).glob("*")):
            if path.is_file() and not path.name.startswith("."):
                paths.append(path)
                labels.append(index)
    return paths, np.array(labels, dtype=np.int32)


def _fingerprint(paths: list[Path], size: int) -> str:
    digest = hashlib.md5(str(size).encode())
    for path in paths:
        stat = path.stat()
        digest.update(f"{path}|{stat.st_size}|{stat.st_mtime_ns}".encode())
    return digest.hexdigest()[:12]


def load_cached_split(
    split_dir: Path, class_names: list[str], size: int, cache_dir: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Resized uint8 images + labels, read from a .npz cache when possible.

    The first epoch-run decodes and resizes every image once; later runs load
    the cache in a second (it is rebuilt automatically if the files change).
    """
    paths, labels = list_split(split_dir, class_names)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"keras_{split_dir.name}_{size}_{_fingerprint(paths, size)}.npz"
    if cache_file.exists():
        with np.load(cache_file) as data:
            return data["images"], data["labels"]
    for old in cache_dir.glob(f"keras_{split_dir.name}_{size}_*.npz"):
        old.unlink()
    images = np.zeros((len(paths), size, size, 3), dtype=np.uint8)
    for i, path in enumerate(paths):
        images[i] = resize_image(load_image(path), size)
    np.savez(cache_file, images=images, labels=labels)
    log.info("Cached %d %s images -> %s", len(paths), split_dir.name, cache_file.name)
    return images, labels


def make_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    augmenter: Any | None = None,
    shuffle: bool = False,
    seed: int = 42,
):
    """tf.data pipeline: uint8 -> float 0..1 (same scale as preprocess.normalise)."""
    import tensorflow as tf

    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if shuffle:
        dataset = dataset.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.batch(batch_size)
    dataset = dataset.map(
        lambda x, y: (tf.cast(x, tf.float32) * NORMALISE_SCALE, y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    if augmenter is not None:
        dataset = dataset.map(
            lambda x, y: (tf.clip_by_value(augmenter(x, training=True), 0.0, 1.0), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return dataset.prefetch(tf.data.AUTOTUNE)


# ------------------------------------------------------------------ model --
def build_model(num_classes: int, cfg: dict[str, Any], size: int):
    """Frozen pretrained base + small classification head.

    Input: float images in 0..1. They are scaled back to 0..255 because the
    Keras EfficientNet / MobileNetV3 models do their own normalisation inside.
    """
    import keras

    name = cfg["backbone"].lower()
    if name not in BACKBONES:
        raise ValueError(f"Unknown backbone '{name}'. Choose from: {', '.join(BACKBONES)}")
    base_cls = getattr(keras.applications, BACKBONES[name])
    base = base_cls(
        include_top=False,
        weights="imagenet" if cfg.get("pretrained", True) else None,
        input_shape=(size, size, 3),
        pooling="avg",
    )
    base.trainable = False
    inputs = keras.Input((size, size, 3), name="image")
    x = keras.layers.Rescaling(255.0, name="to_0_255")(inputs)
    x = base(x, training=False)
    x = keras.layers.Dropout(cfg.get("dropout", 0.25))(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="species")(x)
    return keras.Model(inputs, outputs, name=f"leaflens_{name}"), base


def unfreeze_top(base: Any, n_layers: int) -> None:
    """Make the top n layers trainable; BatchNorm layers stay frozen (more stable)."""
    import keras

    base.trainable = True
    for layer in base.layers[:-n_layers] if n_layers > 0 else base.layers:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False


def class_weights(labels: np.ndarray, num_classes: int) -> dict[int, float]:
    """'Balanced' weights: rare species count more during training."""
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    weights = len(labels) / (num_classes * np.maximum(counts, 1))
    return {i: float(w) for i, w in enumerate(weights)}


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Average F1 over all classes (each species counts equally)."""
    from sklearn.metrics import f1_score

    return float(
        f1_score(y_true, y_pred, labels=list(range(num_classes)), average="macro", zero_division=0)
    )


def make_f1_checkpoint(val_ds: Any, val_labels: np.ndarray, num_classes: int, path: Path):
    """Keras callback: compute val macro-F1 each epoch and save the best model."""
    import keras

    class MacroF1Checkpoint(keras.callbacks.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.best = -1.0
            self.best_score = -np.inf
            self.best_accuracy = 0.0

        def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
            probs = self.model.predict(val_ds, verbose=0)
            preds = probs.argmax(axis=1)
            f1 = macro_f1(val_labels, preds, num_classes)
            # Log-loss rewards being confidently right. Once F1 reaches 1.0 it
            # still tells a hesitant model apart from a sure one.
            true_prob = np.clip(probs[np.arange(len(val_labels)), val_labels], 1e-7, 1.0)
            log_loss = float(-np.log(true_prob).mean())
            score = f1 - 0.05 * log_loss
            if logs is not None:
                logs["val_macro_f1"] = f1
                logs["val_score"] = score
            if score > self.best_score:
                self.best_score = score
                self.best = f1
                self.best_accuracy = float((preds == val_labels).mean())
                self.model.save(path)
                print(f"  ✓ new best: val macro-F1 {f1:.4f}, val log-loss {log_loss:.4f} -> saved {path.name}")

    return MacroF1Checkpoint()


# --------------------------------------------------------------- training --
def train_keras(config: dict[str, Any]) -> dict[str, Any]:
    """Train Model A end to end. Returns a summary for the experiment log."""
    import keras

    from src.data.augment import build_augmenter

    paths, cfg = config["_paths"], config["keras"]
    size = int(config["preprocess"]["keras_size"])
    class_names = json.loads(paths.class_names.read_text(encoding="utf-8"))
    n = len(class_names)
    keras.utils.set_random_seed(int(config["data"]["seed"]))

    cache = paths.cache_dir
    x_train, y_train = load_cached_split(paths.processed_dir / "train", class_names, size, cache)
    x_val, y_val = load_cached_split(paths.processed_dir / "val", class_names, size, cache)
    if len(x_train) == 0 or len(x_val) == 0:
        raise SystemExit("Train or val split is empty. Run: python -m src.data.prepare_data")

    batch = int(cfg["batch_size"])
    train_ds = make_dataset(x_train, y_train, batch, build_augmenter(config["augment"]), True)
    val_ds = make_dataset(x_val, y_val, batch)

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    weights_path = paths.models_dir / "keras_best.keras"
    model, base = build_model(n, cfg, size)
    checkpoint = make_f1_checkpoint(val_ds, y_val, n, weights_path)
    stopper = keras.callbacks.EarlyStopping(
        monitor="val_score", mode="max", patience=int(cfg["patience"])
    )
    weights = class_weights(y_train, n)

    def fit(epochs: int, initial_epoch: int = 0) -> int:
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=initial_epoch + epochs,
            initial_epoch=initial_epoch,
            class_weight=weights,
            callbacks=[checkpoint, stopper],
            verbose=2,
        )
        return initial_epoch + len(history.epoch)

    print(f"\nStage 1: training the new head ({cfg['epochs_frozen']} epochs, base frozen)")
    model.compile(
        optimizer=keras.optimizers.Adam(float(cfg["learning_rate"])),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    done = fit(int(cfg["epochs_frozen"]))

    if int(cfg["epochs_finetune"]) > 0:
        print(f"\nStage 2: fine-tuning top {cfg['finetune_layers']} layers")
        unfreeze_top(base, int(cfg["finetune_layers"]))
        model.compile(
            optimizer=keras.optimizers.Adam(float(cfg["finetune_learning_rate"])),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        fit(int(cfg["epochs_finetune"]), initial_epoch=done)

    return {
        "weights_path": str(weights_path),
        "val_macro_f1": checkpoint.best,
        "val_accuracy": checkpoint.best_accuracy,
        "num_classes": n,
        "settings": {**cfg, "image_size": size, "augment": config["augment"]},
    }
