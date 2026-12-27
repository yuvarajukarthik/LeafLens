"""Clean the raw dataset and split it into train / val / test.

Steps:
  1. Scan data/raw/<species>/ for images; skip and log corrupt or non-image files.
  2. Remove exact duplicates (MD5) and near-duplicates (dHash) BEFORE splitting,
     so the same photo can never end up in both train and test.
  3. Group photos of the same scene (bursts, video frames), then make a
     stratified 70/15/15 split into data/processed/{train,val,test}/<species>/
     that keeps every scene on one side.
  4. Save class_names.json (fixed label order), split.csv and dataset_report.json.

Run:  python -m src.data.prepare_data
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import get_paths, load_config, relative_to_project
from src.data.plant_info import sync_plant_info
from src.data.scenes import group_scenes

log = logging.getLogger("prepare_data")
SPLITS = ("train", "val", "test")

# Number of 1-bits in every byte value, used to count differing hash bits.
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass
class ImageRecord:
    """One valid image found in data/raw."""

    path: Path
    label: str
    md5: str
    dhash: int
    split: str = ""
    scene: str = ""  # photos with the same scene always share a split


# ---------------------------------------------------------------- hashing --
def md5_of_file(path: Path) -> str:
    """MD5 of the raw bytes: identical files give identical hashes."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def dhash(image_gray: np.ndarray, hash_size: int = 8) -> int:
    """Difference hash: similar-looking images give hashes that differ in few bits."""
    small = cv2.resize(image_gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if bit else "0" for bit in bits), 2)


def hamming_to_many(value: int, others: np.ndarray) -> np.ndarray:
    """Count differing bits between one 64-bit hash and an array of hashes."""
    xor = np.bitwise_xor(others, np.uint64(value))
    return _POPCOUNT[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)


# --------------------------------------------------------------- scanning --
def scan_raw(raw_dir: Path, extensions: set[str]) -> tuple[list[ImageRecord], list[dict]]:
    """Find readable images in raw_dir/<label>/. Returns (records, skipped files)."""
    records: list[ImageRecord] = []
    skipped: list[dict] = []
    class_dirs = sorted(d for d in raw_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
    for class_dir in class_dirs:
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            if path.suffix.lower() not in extensions:
                skipped.append({"file": relative_to_project(path), "reason": "not an image file"})
                continue
            gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if gray is None or gray.size == 0:
                skipped.append({"file": relative_to_project(path), "reason": "corrupt or unreadable"})
                continue
            if min(gray.shape[:2]) < 16:
                skipped.append({"file": relative_to_project(path), "reason": "image too small"})
                continue
            records.append(ImageRecord(path, class_dir.name, md5_of_file(path), dhash(gray)))
    for item in skipped:
        log.warning("Skipped %s (%s)", item["file"], item["reason"])
    return records, skipped


# ------------------------------------------------------------ duplicates --
def remove_duplicates(
    records: list[ImageRecord], max_distance: int
) -> tuple[list[ImageRecord], list[dict]]:
    """Keep the first copy of each image; drop exact and near duplicates."""
    kept: list[ImageRecord] = []
    kept_hashes = np.zeros(len(records), dtype=np.uint64)
    seen_md5: dict[str, ImageRecord] = {}
    removed: list[dict] = []
    for record in records:
        original = seen_md5.get(record.md5)
        kind = "exact"
        if original is None and kept and max_distance >= 0:
            distances = hamming_to_many(record.dhash, kept_hashes[: len(kept)])
            closest = int(np.argmin(distances))
            if distances[closest] <= max_distance:
                original, kind = kept[closest], "near"
        if original is not None:
            removed.append(
                {
                    "removed": relative_to_project(record.path),
                    "duplicate_of": relative_to_project(original.path),
                    "type": kind,
                    "cross_class": original.label != record.label,
                }
            )
            continue
        seen_md5[record.md5] = record
        kept_hashes[len(kept)] = np.uint64(record.dhash)
        kept.append(record)
    return kept, removed


# ------------------------------------------------------------- splitting --
def by_label(records: list[ImageRecord]) -> dict[str, list[ImageRecord]]:
    """Records of each species, in alphabetical order."""
    grouped: dict[str, list[ImageRecord]] = {}
    for record in sorted(records, key=lambda r: (r.label, str(r.path))):
        grouped.setdefault(record.label, []).append(record)
    return grouped


def assign_scenes(records: list[ImageRecord], cache_dir: Path) -> dict[str, dict[str, int]]:
    """Fill in record.scene. Returns the number of scenes and match level per species."""
    summary = {}
    for label, items in by_label(records).items():
        groups, level = group_scenes([r.path for r in items], cache_dir)
        for record, group in zip(items, groups):
            record.scene = f"{label}/{group}"
        sizes = [groups.count(g) for g in set(groups)]
        summary[label] = {"scenes": len(sizes), "largest_scene": max(sizes), "match_level": level}
        log.info("%s: %d photos in %d scenes", label, len(items), len(sizes))
    return summary


def split_by_scene(records: list[ImageRecord], ratios: dict[str, float], seed: int) -> None:
    """Assign record.split per species, close to 70/15/15, never dividing a scene.

    The biggest scenes are placed first; each goes to the split that still
    needs the most photos.
    """
    rng = random.Random(seed)
    for items in by_label(records).values():
        scenes: dict[str, list[ImageRecord]] = {}
        for record in items:
            scenes.setdefault(record.scene or str(record.path), []).append(record)
        ordered = list(scenes.values())
        rng.shuffle(ordered)
        ordered.sort(key=len, reverse=True)
        needed = {split: len(items) * ratios[split] for split in SPLITS}
        for position, scene in enumerate(ordered):
            empty = [s for s in SPLITS if not any(r.split == s for r in items)]
            scenes_left = len(ordered) - position
            choices = empty if len(empty) >= scenes_left else SPLITS  # every split gets a scene
            split = max(choices, key=needed.__getitem__)
            needed[split] -= len(scene)
            for record in scene:
                record.split = split


def check_no_leakage(records: list[ImageRecord], max_distance: int) -> list[dict]:
    """Return any image pairs that appear in two different splits (should be none)."""
    leaks = []
    hashes = np.array([r.dhash for r in records], dtype=np.uint64)
    splits = np.array([r.split for r in records])
    md5s = np.array([r.md5 for r in records])
    for i, a in enumerate(records[:-1]):
        rest = slice(i + 1, None)
        close = hamming_to_many(a.dhash, hashes[rest]) <= max(0, max_distance)
        clash = (close | (md5s[rest] == a.md5)) & (splits[rest] != a.split)
        for j in np.flatnonzero(clash) + i + 1:
            b = records[j]
            leaks.append({"a": relative_to_project(a.path), "b": relative_to_project(b.path), "splits": [a.split, b.split]})
    split_of_scene: dict[str, ImageRecord] = {}
    for record in records:
        first = split_of_scene.setdefault(record.scene, record) if record.scene else record
        if first.split != record.split:
            leaks.append({"a": relative_to_project(first.path), "b": relative_to_project(record.path), "splits": [first.split, record.split]})
    return leaks


# ---------------------------------------------------------------- writing --
def write_split(records: list[ImageRecord], processed_dir: Path) -> None:
    """Copy images into processed/<split>/<label>/ (old split folders are replaced)."""
    for split in SPLITS:
        shutil.rmtree(processed_dir / split, ignore_errors=True)
    for record in records:
        target_dir = processed_dir / record.split / record.label
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / record.path.name
        if target.exists():  # same file name in nested sub-folders
            target = target_dir / f"{record.md5[:8]}_{record.path.name}"
        shutil.copy2(record.path, target)


def write_manifest(records: list[ImageRecord], path: Path) -> None:
    """split.csv: one row per image, useful for checking and for notebooks."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "label", "split", "scene", "md5", "dhash"])
        for r in records:
            writer.writerow([relative_to_project(r.path), r.label, r.split, r.scene, r.md5, f"{r.dhash:016x}"])


def build_report(
    records: list[ImageRecord],
    found_per_class: dict[str, int],
    skipped: list[dict],
    duplicates: list[dict],
    too_small_classes: dict[str, int],
    warn_ratio: float,
) -> dict[str, Any]:
    """Counts per class and split, duplicates removed and an imbalance warning."""
    per_class: dict[str, dict[str, int]] = {}
    for label, found in sorted(found_per_class.items()):
        per_class[label] = {"found": found, "kept": 0, **{s: 0 for s in SPLITS}}
    for r in records:
        per_class[r.label]["kept"] += 1
        per_class[r.label][r.split] += 1
    used = {k: v for k, v in per_class.items() if k not in too_small_classes}
    sizes = [v["kept"] for v in used.values()] or [0]
    ratio = max(sizes) / max(1, min(sizes))
    warning = None
    if ratio > warn_ratio:
        biggest = max(used, key=lambda k: used[k]["kept"])
        smallest = min(used, key=lambda k: used[k]["kept"])
        warning = (
            f"Classes are imbalanced: '{biggest}' has {ratio:.1f}x more images than "
            f"'{smallest}'. Class weights will be used, but adding photos helps most."
        )
    return {
        "num_classes": len(used),
        "total_images": len(records),
        "per_class": used,
        "skipped_files": skipped,
        "duplicates_removed": {
            "exact": sum(d["type"] == "exact" for d in duplicates),
            "near": sum(d["type"] == "near" for d in duplicates),
            "cross_class": sum(d["cross_class"] for d in duplicates),
            "details": duplicates,
        },
        "classes_skipped_too_few_images": too_small_classes,
        "imbalance_ratio": round(ratio, 2),
        "imbalance_warning": warning,
    }


# ------------------------------------------------------------------- main --
def prepare_dataset(config: dict[str, Any]) -> dict[str, Any]:
    """Run the full pipeline and return the dataset report."""
    paths, data_cfg = get_paths(config), config["data"]
    if not paths.raw_dir.exists() or not any(p.is_dir() for p in paths.raw_dir.iterdir()):
        raise SystemExit(
            f"No species folders found in {paths.raw_dir}. "
            "Add images as data/raw/<species_name>/*.jpg and run again."
        )
    extensions = {ext.lower() for ext in data_cfg["image_extensions"]}
    records, skipped = scan_raw(paths.raw_dir, extensions)
    found = {}
    for r in records:
        found[r.label] = found.get(r.label, 0) + 1

    max_distance = int(data_cfg["near_duplicate_max_distance"])
    records, duplicates = remove_duplicates(records, max_distance)

    min_images = int(data_cfg["min_images_per_class"])
    counts: dict[str, int] = {}
    for r in records:
        counts[r.label] = counts.get(r.label, 0) + 1
    too_small = {label: n for label, n in counts.items() if n < min_images}
    for label, n in too_small.items():
        log.warning("Skipping class '%s': only %d images (need %d).", label, n, min_images)
    records = [r for r in records if r.label not in too_small]
    if not records:
        raise SystemExit("No usable images left after cleaning. Add more photos.")

    scenes = assign_scenes(records, paths.cache_dir)
    split_by_scene(records, data_cfg["split"], int(data_cfg["seed"]))
    leaks = check_no_leakage(records, max_distance)
    if leaks:  # cannot happen after the steps above, but we double-check
        raise RuntimeError(f"Duplicate or same-scene images found across splits: {leaks[:3]}")

    paths.processed_dir.mkdir(parents=True, exist_ok=True)
    write_split(records, paths.processed_dir)
    write_manifest(records, paths.processed_dir / "split.csv")

    class_names = sorted({r.label for r in records})
    paths.class_names.write_text(json.dumps(class_names, indent=2) + "\n", encoding="utf-8")
    report = build_report(
        records, found, skipped, duplicates, too_small, float(data_cfg["imbalance_warning_ratio"])
    )
    report["class_names"] = class_names
    report["scenes"] = scenes
    (paths.processed_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    added = sync_plant_info(paths.plant_info, class_names)
    if added:
        log.info("Added %d placeholder entries to %s", len(added), paths.plant_info)
    return report


def print_summary(report: dict[str, Any]) -> None:
    """Friendly console summary of the report."""
    print(f"\n{report['num_classes']} species, {report['total_images']} images kept\n")
    print(f"{'species':30} {'train':>6} {'val':>5} {'test':>5} {'scenes':>7}")
    for label, c in report["per_class"].items():
        print(f"{label[:30]:30} {c['train']:6} {c['val']:5} {c['test']:5} {report['scenes'][label]['scenes']:7}")
    dup = report["duplicates_removed"]
    print(f"\nDuplicates removed: {dup['exact']} exact, {dup['near']} near")
    if dup["cross_class"]:
        print(f"  ⚠ {dup['cross_class']} duplicates were in DIFFERENT species folders - check labels!")
    print(f"Files skipped: {len(report['skipped_files'])}")
    if report["imbalance_warning"]:
        print(f"⚠ {report['imbalance_warning']}")
    print("\nSaved: data/processed/{train,val,test}, class_names.json, dataset_report.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and split the raw dataset.")
    parser.add_argument("--config", default=None, help="Path to a config YAML file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    print_summary(prepare_dataset(load_config(args.config)))


if __name__ == "__main__":
    main()
