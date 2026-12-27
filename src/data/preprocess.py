"""Image loading and preprocessing shared by training AND prediction.

Keeping one set of functions guarantees the model sees images prepared in
exactly the same way when it learns and when it is used in the app.
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np

# Pixel values 0..255 are scaled to 0..1. Training uses this same constant.
NORMALISE_SCALE = 1.0 / 255.0


class InvalidImageError(ValueError):
    """Raised when a file is empty, corrupt, or not an image."""


def is_heic(data: bytes) -> bool:
    """iPhone photos (HEIC/HEIF) carry one of these markers near the start of the file."""
    return data[4:8] == b"ftyp" and data[8:12] in {b"heic", b"heix", b"hevc", b"heim", b"heis", b"mif1", b"msf1"}


def decode_heic(data: bytes) -> np.ndarray:
    """Decode an iPhone photo, which OpenCV cannot read, to RGB uint8."""
    try:
        import pillow_heif
        from PIL import Image

        pillow_heif.register_heif_opener()
        with Image.open(io.BytesIO(data)) as image:
            return np.asarray(image.convert("RGB"))
    except Exception as error:  # damaged file, or pillow-heif is not installed
        raise InvalidImageError("This iPhone (HEIC) photo could not be read. Please save it as JPG and try again.") from error


def decode_image(data: bytes) -> np.ndarray:
    """Decode raw file bytes into an RGB uint8 array (H, W, 3)."""
    if not data:
        raise InvalidImageError("The file is empty.")
    if is_heic(data):
        return decode_heic(data)
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0:
        raise InvalidImageError(
            "This file is not a readable image. Please upload a JPG, PNG, WEBP or HEIC photo."
        )
    return to_rgb(image)


def encode_jpg(image_rgb: np.ndarray, max_side: int = 1600) -> bytes:
    """Encode an RGB image as JPG, shrinking it to at most max_side pixels."""
    scale = max_side / max(image_rgb.shape[:2])
    if scale < 1:
        image_rgb = cv2.resize(image_rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, jpg = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return jpg.tobytes()


def load_image(path: str | Path) -> np.ndarray:
    """Read an image file from disk as RGB uint8."""
    return decode_image(Path(path).read_bytes())


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert grayscale / BGRA / BGR (OpenCV's default) to RGB."""
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_image(image_rgb: np.ndarray, size: int) -> np.ndarray:
    """Resize to a square `size` x `size` image (uint8, RGB)."""
    interpolation = cv2.INTER_AREA if max(image_rgb.shape[:2]) > size else cv2.INTER_LINEAR
    return cv2.resize(image_rgb, (size, size), interpolation=interpolation)


def normalise(image: np.ndarray) -> np.ndarray:
    """Scale pixel values from 0..255 to 0..1 as float32."""
    return image.astype(np.float32) * NORMALISE_SCALE


def preprocess_for_keras(image_rgb: np.ndarray, size: int = 224) -> np.ndarray:
    """RGB -> resized -> normalised float32 array, ready for the Keras model."""
    return normalise(resize_image(image_rgb, size))


def preprocess_for_yolo(image_rgb: np.ndarray, size: int = 320) -> np.ndarray:
    """RGB -> resized uint8 BGR array (Ultralytics normalises internally)."""
    return cv2.cvtColor(resize_image(image_rgb, size), cv2.COLOR_RGB2BGR)


def image_detail(image_rgb: np.ndarray) -> float:
    """How much visible detail a photo has (grey-level spread, 0 = completely blank)."""
    gray = cv2.cvtColor(resize_image(image_rgb, 128), cv2.COLOR_RGB2GRAY)
    return float(gray.std())
