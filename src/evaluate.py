"""Evaluate a trained model on the held-out TEST split.

    python -m src.evaluate --model keras     (or yolo, both; default = the one the app uses)

Saves reports/metrics.json (read by the app), a confusion-matrix image and a
per-class recall chart. Test images go through exactly the same
preprocessing as in the app.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from src.config import get_paths, load_config
from src.data.plant_info import pretty_name
from src.data.preprocess import load_image

log = logging.getLogger("evaluate")


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    """Accuracy, macro-F1, per-class precision/recall/F1 and the confusion matrix."""
    labels = list(range(len(class_names)))
    y_pred = probs.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    top3 = np.argsort(-probs, axis=1)[:, :3]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(np.mean(f1)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "top3_accuracy": float(np.mean([t in row for t, row in zip(y_true, top3)])),
        "num_test_images": int(len(y_true)),
        "class_names": class_names,
        "per_class": [
            {
                "label": name,
                "display_name": pretty_name(name),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(class_names)
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def confidence_report(
    y_true: np.ndarray, probs: np.ndarray, class_names: list[str], files: list[Path], threshold: float
) -> dict[str, Any]:
    """How sure the model is, which photos it got wrong, and how the threshold affects them."""
    top = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    right = pred == y_true
    mistakes = [
        {
            "file": files[i].name,
            "true": class_names[y_true[i]],
            "predicted": class_names[pred[i]],
            "confidence": round(float(top[i]), 4),
            "shown_to_user_as": "not sure" if top[i] < threshold else "wrong answer",
        }
        for i in np.flatnonzero(~right)
    ]
    return {
        "threshold": threshold,
        "confidence": {
            "lowest_when_correct": round(float(top[right].min()), 4) if right.any() else None,
            "p5_when_correct": round(float(np.percentile(top[right], 5)), 4) if right.any() else None,
            "highest_when_wrong": round(float(top[~right].max()), 4) if (~right).any() else None,
            "correct_but_below_threshold": int((right & (top < threshold)).sum()),
            "wrong_but_above_threshold": int((~right & (top >= threshold)).sum()),
        },
        "misclassified": mistakes,
    }


def save_plots(metrics: dict[str, Any], reports_dir: Path) -> list[str]:
    """Confusion matrix and per-class recall as PNG images."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [c["display_name"] for c in metrics["per_class"]]
    matrix = np.array(metrics["confusion_matrix"])
    side = max(5, 0.45 * len(names) + 3)

    fig, ax = plt.subplots(figsize=(side, side))
    ax.imshow(matrix, cmap="Greens")
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("Predicted species")
    ax.set_ylabel("True species")
    ax.set_title("Confusion matrix (test set)")
    if len(names) <= 25:
        for (row, col), value in np.ndenumerate(matrix):
            if value:
                colour = "white" if value > matrix.max() / 2 else "black"
                ax.text(col, row, str(value), ha="center", va="center", fontsize=7, color=colour)
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    recalls = [c["recall"] for c in metrics["per_class"]]
    fig, ax = plt.subplots(figsize=(max(6, 0.4 * len(names) + 2), 4))
    ax.bar(names, recalls, color="#5b8c5a")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall")
    ax.set_title("How often each species is correctly spotted")
    ax.tick_params(axis="x", rotation=60, labelsize=8)
    fig.tight_layout()
    fig.savefig(reports_dir / "per_class_recall.png", dpi=130)
    plt.close(fig)
    return ["confusion_matrix.png", "per_class_recall.png"]


def save_report(metrics: dict[str, Any], reports_dir: Path) -> Path:
    """Write metrics.json (+ a copy per model) and the PNG charts."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics["images"] = save_plots(metrics, reports_dir)
    text = json.dumps(metrics, indent=2) + "\n"
    (reports_dir / f"metrics_{metrics.get('model', 'model')}.json").write_text(text, encoding="utf-8")
    path = reports_dir / "metrics.json"
    path.write_text(text, encoding="utf-8")
    return path


def evaluate(config: dict[str, Any], backend: str | None) -> dict[str, Any]:
    """Run the chosen model over the test split and return the metrics."""
    from src.models.predictor import load_predictor, read_class_names

    paths = get_paths(config)
    predictor, reason = load_predictor(config, backend)
    if predictor.demo:
        raise SystemExit(f"No trained model to evaluate: {reason} Train first: python -m src.train --model keras")
    class_names = read_class_names(paths.model_class_names)
    test_dir = paths.processed_dir / "test"
    y_true, probs, all_files = [], [], []
    for index, label in enumerate(class_names):
        files = sorted(p for p in (test_dir / label).glob("*") if p.is_file() and not p.name.startswith("."))
        for start in range(0, len(files), 32):
            images = [load_image(p) for p in files[start : start + 32]]
            probs.append(predictor.predict_batch(images))
            y_true += [index] * len(images)
        all_files += files
    if not y_true:
        raise SystemExit("The test split is empty. Run: python -m src.data.prepare_data")
    y, prob_matrix = np.array(y_true), np.concatenate(probs)
    metrics = compute_metrics(y, prob_matrix, class_names)
    threshold = float(config["api"]["confidence_threshold"])
    metrics.update(confidence_report(y, prob_matrix, class_names, all_files, threshold))
    active = paths.models_dir / "active_model.json"
    run_id = json.loads(active.read_text()).get("run_id") if active.exists() else None
    metrics.update(
        model=predictor.backend,
        run_id=run_id,
        demo=False,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained LeafLens model.")
    parser.add_argument("--model", choices=["keras", "yolo", "both"], default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config = load_config(args.config)
    metrics = evaluate(config, args.model)
    path = save_report(metrics, get_paths(config).reports_dir)
    print(f"\nTest accuracy: {metrics['accuracy']:.3f}   macro-F1: {metrics['macro_f1']:.3f}")
    print(f"{'species':28} {'prec':>6} {'recall':>7} {'f1':>6} {'n':>4}")
    for c in metrics["per_class"]:
        print(f"{c['label'][:28]:28} {c['precision']:6.2f} {c['recall']:7.2f} {c['f1']:6.2f} {c['support']:4}")
    conf = metrics["confidence"]
    print(f"\nConfidence (threshold {metrics['threshold']}):")
    print(f"  lowest score on a CORRECT answer: {conf['lowest_when_correct']}   (5th percentile {conf['p5_when_correct']})")
    print(f"  highest score on a WRONG answer:  {conf['highest_when_wrong']}")
    print(f"  correct answers the app would call 'not sure': {conf['correct_but_below_threshold']}")
    print(f"  wrong answers the app would still show:        {conf['wrong_but_above_threshold']}")
    if metrics["misclassified"]:
        print(f"\nMistakes ({len(metrics['misclassified'])}):")
        for m in metrics["misclassified"]:
            print(f"  {m['true']:24} -> {m['predicted']:24} {m['confidence']:.2f}  ({m['shown_to_user_as']})  {m['file']}")
    print(f"\nSaved {path} and charts in {path.parent}")


if __name__ == "__main__":
    main()
