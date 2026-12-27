"""Train a model with one command.

    python -m src.train --model keras
    python -m src.train --model yolo

The best weights go to models/, the label order is copied to
models/class_names.json, and the run is logged in experiments.db.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time

from src.config import get_paths, load_config, relative_to_project
from src.models.registry import log_run, new_run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a LeafLens model.")
    parser.add_argument("--model", choices=["keras", "yolo"], required=True)
    parser.add_argument("--config", default=None, help="Path to a config YAML file")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch counts (quick tests)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    config = load_config(args.config)
    paths = get_paths(config)
    if not paths.class_names.exists():
        raise SystemExit("No prepared dataset found. Run first: python -m src.data.prepare_data")
    if args.epochs is not None:
        config["keras"]["epochs_frozen"] = args.epochs
        config["keras"]["epochs_finetune"] = args.epochs
        config["yolo"]["epochs"] = args.epochs

    run_id = new_run_id(args.model)
    started = time.time()
    if args.model == "keras":
        from src.models.keras_model import train_keras

        summary = train_keras(config)
    else:
        from src.models.yolo_model import train_yolo

        summary = train_yolo(config, run_id)

    summary["weights_path"] = relative_to_project(summary["weights_path"])
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(paths.class_names, paths.model_class_names)
    (paths.models_dir / "active_model.json").write_text(
        json.dumps({"backend": args.model, "run_id": run_id, "weights": summary["weights_path"]}, indent=2),
        encoding="utf-8",
    )
    log_run(
        paths.experiments_db,
        {"run_id": run_id, "model": args.model, "duration_s": round(time.time() - started, 1), **summary},
    )
    print(
        f"\nDone. Run {run_id}\n  val macro-F1: {summary['val_macro_f1']:.4f}\n"
        f"  weights: {summary['weights_path']}\n"
        f"Next: python -m src.evaluate --model {args.model}"
    )


if __name__ == "__main__":
    main()
