"""Optional: export a trained model for phones / other runtimes.

    python -m src.export --model keras --format tflite
    python -m src.export --model keras --format onnx     (needs: pip install tf2onnx onnx)
    python -m src.export --model yolo  --format onnx     (or tflite)

Files are written next to the weights in models/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import get_paths, load_config


def export_keras(weights: Path, fmt: str) -> Path:
    """Convert models/keras_best.keras to TFLite or ONNX."""
    import keras
    import tensorflow as tf

    from src.data.augment import RandomGaussianBlur

    model = keras.saving.load_model(weights, compile=False, custom_objects={"RandomGaussianBlur": RandomGaussianBlur})
    if fmt == "tflite":
        # Keras 3 models convert reliably via an exported SavedModel.
        saved_dir = weights.with_name(weights.stem + "_savedmodel")
        model.export(str(saved_dir), verbose=False)
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        target = weights.with_suffix(".tflite")
        target.write_bytes(converter.convert())
        return target
    try:
        import tf2onnx
    except ImportError as error:
        raise SystemExit("ONNX export needs extra packages: pip install tf2onnx onnx") from error
    target = weights.with_suffix(".onnx")
    signature = [tf.TensorSpec(model.inputs[0].shape, tf.float32, name="image")]
    tf2onnx.convert.from_keras(model, input_signature=signature, output_path=str(target))
    return target


def export_yolo(weights: Path, fmt: str, size: int) -> Path:
    """Use Ultralytics' built-in exporter."""
    from ultralytics import YOLO

    return Path(YOLO(str(weights)).export(format=fmt, imgsz=size))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained model.")
    parser.add_argument("--model", choices=["keras", "yolo"], required=True)
    parser.add_argument("--format", choices=["onnx", "tflite"], required=True)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    models_dir = get_paths(config).models_dir
    if args.model == "keras":
        weights = models_dir / "keras_best.keras"
        export = lambda: export_keras(weights, args.format)  # noqa: E731
    else:
        weights = models_dir / "yolo_best.pt"
        export = lambda: export_yolo(weights, args.format, int(config["preprocess"]["yolo_size"]))  # noqa: E731
    if not weights.exists():
        raise SystemExit(f"{weights} not found. Train first: python -m src.train --model {args.model}")
    print(f"Exported: {export()}")


if __name__ == "__main__":
    main()
