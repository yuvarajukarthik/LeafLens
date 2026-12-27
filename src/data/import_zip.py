"""Copy images from a dataset .zip into data/raw/<species>/.

    python -m src.data.import_zip ~/Desktop/archive.zip

The species name is the folder that directly contains each image, so both
"Plants/rose/1.jpg" and "Plants/train/rose/1.jpg" work. Folder names are turned
into labels like "damask_rose". Existing files are never overwritten, photos
that are already in data/raw are skipped, and so are non-image files. iPhone
HEIC photos are converted to JPG. Run prepare_data afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from pathlib import Path, PurePosixPath

from src.config import get_paths, load_config
from src.data.preprocess import InvalidImageError, decode_heic, encode_jpg

HEIC_EXTENSIONS = {".heic", ".heif"}
SPLIT_WORDS = {"train", "training", "test", "testing", "val", "valid", "validation"}


def to_label(folder: str) -> str:
    """'Damask Rose' -> 'damask_rose'."""
    return re.sub(r"[^a-z0-9]+", "_", folder.lower()).strip("_")


def import_zip(zip_path: Path, raw_dir: Path, extensions: set[str]) -> dict[str, int]:
    """Extract images into raw_dir/<label>/. Returns new images per label."""
    added: dict[str, int] = {}
    seen = {hashlib.md5(p.read_bytes()).hexdigest() for p in raw_dir.rglob("*") if p.is_file()}
    with zipfile.ZipFile(zip_path) as archive:
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts
            if entry.is_dir() or len(parts) < 2 or any(p.startswith(("__MACOSX", ".")) for p in parts):
                continue
            name = parts[-1]
            suffix = Path(name).suffix.lower()
            if suffix not in extensions | HEIC_EXTENSIONS:
                continue
            label = to_label(parts[-2])
            if not label:
                continue
            # Keep "train"/"test" as a filename prefix so names from both halves can't clash.
            prefix = next((p.lower() for p in parts[:-2] if p.lower() in SPLIT_WORDS), "")
            safe_name = re.sub(r"[^\w.\- ()]+", "_", name)  # never trust paths inside a zip
            if suffix in HEIC_EXTENSIONS:
                safe_name = str(Path(safe_name).with_suffix(".jpg"))
            target = raw_dir / label / (f"{prefix}_{safe_name}" if prefix else safe_name)
            if target.exists():
                continue
            data = archive.read(entry)
            fingerprint = hashlib.md5(data).hexdigest()
            if fingerprint in seen:  # the same photo is already there under another name
                continue
            seen.add(fingerprint)
            if suffix in HEIC_EXTENSIONS:
                try:
                    data = encode_jpg(decode_heic(data))
                except InvalidImageError:
                    print(f"Skipped unreadable photo: {entry.filename}")
                    continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            added[label] = added.get(label, 0) + 1
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description="Import a dataset zip into data/raw.")
    parser.add_argument("zip", type=Path, help="Path to the .zip file")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    extensions = {e.lower() for e in config["data"]["image_extensions"]}
    added = import_zip(args.zip.expanduser(), get_paths(config).raw_dir, extensions)
    for label, count in sorted(added.items()):
        print(f"{label:24} +{count}")
    print(f"\nAdded {sum(added.values())} new images. Next: python -m src.data.prepare_data")


if __name__ == "__main__":
    main()
