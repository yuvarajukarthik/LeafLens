"""Find photos of the same scene, so they never end up in both train and test.

Many datasets are made from bursts or video frames: the photos are not copies,
but they show the very same flower a moment apart. If one goes to train and
its neighbour to test, the test score looks better than it really is.

How it works, one species at a time:
  1. Find small distinctive details (SIFT keypoints) in every photo.
  2. Two photos match when many of the same details line up in both.
  3. Photos linked by matches form one scene group. A group is never split.
"""

from __future__ import annotations

import hashlib
import json
import os
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

MAX_SIDE = 480       # photos are shrunk to this size before matching
MAX_DETAILS = 400    # keypoints kept per photo
MIN_MATCHES = 8      # fewer matching details than this are ignored
LEVELS = (15, 20, 30, 40, 60, 80, 100)  # matching details needed to link two photos
MAX_GROUP_SHARE = 0.65  # a bigger group than this would leave too little to test on

Pair = tuple[int, int, int]  # (photo a, photo b, matching details)
Features = tuple[np.ndarray, np.ndarray] | None
_features: list[Features] = []  # filled once in every worker process


def find_details(path: str) -> Features:
    """Keypoint positions and descriptors of one photo (None if it has too few)."""
    cv2.setNumThreads(1)
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    scale = MAX_SIDE / max(gray.shape)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    points, descriptors = cv2.SIFT_create(MAX_DETAILS).detectAndCompute(gray, None)
    if descriptors is None or len(points) < MIN_MATCHES:
        return None
    unit = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-6))
    return np.float32([p.pt for p in points]), unit.astype(np.float32)


def count_matches(a: Features, b: Features) -> int:
    """How many details line up between two photos."""
    if a is None or b is None:
        return 0
    similarity = a[1] @ b[1].T
    best_two = np.argpartition(-similarity, 1, axis=1)[:, :2]
    scores = np.take_along_axis(similarity, best_two, axis=1)
    order = np.argsort(-scores, axis=1)
    best = np.take_along_axis(best_two, order, axis=1)[:, 0]
    distances = np.sqrt(np.maximum(2 - 2 * np.take_along_axis(scores, order, axis=1), 0))
    good = distances[:, 0] < 0.75 * distances[:, 1]  # clearly better than the runner-up
    if good.sum() < MIN_MATCHES:
        return 0
    _, inliers = cv2.findHomography(a[0][good], b[0][best[good]], cv2.RANSAC, 6)
    return int(inliers.sum()) if inliers is not None else 0


def _set_features(features: list[Features]) -> None:
    global _features
    _features = features
    cv2.setNumThreads(1)


def _match_row(i: int) -> list[Pair]:
    """Compare photo i with every later photo."""
    counts = ((j, count_matches(_features[i], _features[j])) for j in range(i + 1, len(_features)))
    return [(i, j, n) for j, n in counts if n >= MIN_MATCHES]


def match_photos(paths: list[Path], cache_dir: Path | None = None) -> list[Pair]:
    """All matching pairs of one species (saved in cache_dir, so a re-run is instant)."""
    cache_file = None
    if cache_dir is not None:
        key = "|".join(f"{p.name}:{p.stat().st_size}" for p in paths)
        cache_file = cache_dir / "scenes" / f"{hashlib.md5(key.encode()).hexdigest()[:16]}.json"
        if cache_file.exists():
            return [tuple(pair) for pair in json.loads(cache_file.read_text())]
    names = [str(p) for p in paths]
    workers = max(1, (os.cpu_count() or 2) * 3 // 4)
    if len(paths) < 40 or workers == 1:  # small job: starting workers would take longer
        _set_features([find_details(name) for name in names])
        rows = [_match_row(i) for i in range(len(paths))]
    else:
        context = get_context("spawn")
        with context.Pool(workers) as pool:
            features = pool.map(find_details, names)
        with context.Pool(workers, _set_features, (features,)) as pool:
            rows = pool.map(_match_row, range(len(paths)), chunksize=4)
    pairs = [pair for row in rows for pair in row]
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(pairs))
    return pairs


def link(n: int, pairs: list[Pair], min_matches: int) -> list[int]:
    """Group number of every photo: linked photos share the same number."""
    parent = list(range(n))

    def root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, matches in pairs:
        if matches >= min_matches:
            parent[root(a)] = root(b)
    return [root(i) for i in range(n)]


def group_scenes(paths: list[Path], cache_dir: Path | None = None) -> tuple[list[int], int]:
    """Scene group of every photo of one species, plus the match level that was used.

    We start with the strictest separation (even weak matches are linked). Only
    if nearly all photos then fall into one group is the level raised, because
    train, val and test each need at least one group.
    """
    pairs = match_photos(paths, cache_dir)
    groups, level = list(range(len(paths))), LEVELS[-1]
    for level in LEVELS:
        groups = link(len(paths), pairs, level)
        sizes = np.unique(groups, return_counts=True)[1]
        if len(sizes) >= 3 and sizes.max() <= MAX_GROUP_SHARE * len(paths):
            break
    return groups, level
