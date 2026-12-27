"""Model B: Ultralytics YOLOv8 in classification mode, trained on the same splits.

Images are first resized with the SAME function the app uses
(src.data.preprocess.resize_image) and cached on disk, so every epoch is fast
and training matches prediction exactly.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.data.preprocess import load_image, resize_image

log = logging.getLogger("yolo_model")
SPLITS = ("train", "val", "test")


def build_resized_cache(processed_dir: Path, cache_root: Path, size: int) -> Path:
    """Write resized copies of train/val/test to cache_root/yolo_<size>/.

    Skips the work if the processed folder has not changed since last time.
    """
    target = cache_root / f"yolo_{size}"
    files = sorted(p for s in SPLITS for p in (processed_dir / s).rglob("*") if p.is_file())
    digest = hashlib.md5(str(size).encode())
    for path in files:
        stat = path.stat()
        digest.update(f"{path}|{stat.st_size}|{stat.st_mtime_ns}".encode())
    stamp_file = target / ".fingerprint"
    if stamp_file.exists() and stamp_file.read_text() == digest.hexdigest():
        return target
    shutil.rmtree(target, ignore_errors=True)
    for path in files:
        if path.name.startswith("."):
            continue
        relative = path.relative_to(processed_dir)
        out = (target / relative).with_suffix(".jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        image_bgr = cv2.cvtColor(resize_image(load_image(path), size), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    stamp_file.write_text(digest.hexdigest())
    log.info("Cached %d resized images in %s", len(files), target)
    return target


def yolo_index_to_class(names: dict[int, str], class_names: list[str]) -> np.ndarray:
    """Map YOLO's output positions to positions in class_names.json.

    YOLO keeps its own label order (model.names); we never assume it matches.
    """
    missing = set(class_names) - set(names.values())
    if missing:
        raise ValueError(f"YOLO model does not know these classes: {sorted(missing)}")
    position = {label: i for i, label in enumerate(class_names)}
    return np.array([position[names[i]] for i in range(len(names))])


def predict_probs(model: Any, images_bgr: list[np.ndarray], size: int) -> np.ndarray:
    """Class probabilities (in YOLO order) for a list of BGR images."""
    results = model.predict(images_bgr, imgsz=size, verbose=False, save=False)
    return np.stack([r.probs.data.cpu().numpy() for r in results])


def evaluate_split(model: Any, split_dir: Path, class_names: list[str], size: int):
    """Return (y_true, probs in class_names order) for one split of the cache."""
    mapping = yolo_index_to_class(model.names, class_names)
    y_true, probs = [], []
    for index, label in enumerate(class_names):
        paths = sorted((split_dir / label).glob("*.jpg"))
        for start in range(0, len(paths), 32):
            batch = [cv2.imread(str(p)) for p in paths[start : start + 32]]
            raw = predict_probs(model, batch, size)
            reordered = np.zeros((len(batch), len(class_names)), dtype=np.float32)
            reordered[:, mapping] = raw
            probs.append(reordered)
            y_true += [index] * len(batch)
    return np.array(y_true), np.concatenate(probs) if probs else np.zeros((0, len(class_names)))


def train_yolo(config: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Train Model B. Returns a summary for the experiment log."""
    from ultralytics import YOLO

    from src.models.keras_model import macro_f1

    paths, cfg, aug = config["_paths"], config["yolo"], config["augment"]
    size = int(config["preprocess"]["yolo_size"])
    class_names = json.loads(paths.class_names.read_text(encoding="utf-8"))
    data_dir = build_resized_cache(paths.processed_dir, paths.cache_dir, size)

    model = YOLO(cfg["weights"])
    cache = cfg.get("cache", False)
    model.train(
        data=str(data_dir),
        epochs=int(cfg["epochs"]),
        imgsz=size,
        batch=int(cfg["batch_size"]),
        patience=int(cfg["patience"]),
        cache=cache if cache in ("ram", "disk") else False,
        device=cfg.get("device", "cpu"),
        project=str(paths.models_dir / "yolo_runs"),
        name=run_id,
        seed=int(config["data"]["seed"]),
        fliplr=0.5 if aug.get("flip", True) else 0.0,
        hsv_v=float(aug.get("brightness", 0.2)),
        scale=float(aug.get("zoom", 0.15)),
        plots=False,
        verbose=False,
    )
    save_dir = Path(model.trainer.save_dir)
    args_file = save_dir / "args.yaml"  # Ultralytics writes absolute paths here; keep the project portable
    if args_file.exists():
        root = str(paths.models_dir.parent.resolve()) + "/"
        args_file.write_text(args_file.read_text(encoding="utf-8").replace(root, ""), encoding="utf-8")
    best = save_dir / "weights" / "best.pt"
    weights_path = paths.models_dir / "yolo_best.pt"
    shutil.copy2(best, weights_path)

    best_model = YOLO(str(weights_path))
    y_true, probs = evaluate_split(best_model, data_dir / "val", class_names, size)
    y_pred = probs.argmax(axis=1)
    return {
        "weights_path": str(weights_path),
        "val_macro_f1": macro_f1(y_true, y_pred, len(class_names)),
        "val_accuracy": float((y_pred == y_true).mean()) if len(y_true) else 0.0,
        "num_classes": len(class_names),
        "settings": {**cfg, "image_size": size, "augment": aug},
    }
