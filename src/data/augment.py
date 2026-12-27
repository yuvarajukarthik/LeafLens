"""Training-only augmentation: flip, rotation, brightness/contrast, zoom, mild blur.

These Keras layers run inside the tf.data pipeline for the TRAIN split only.
Validation, test and the app always see un-augmented images.
YOLO uses Ultralytics' built-in equivalents (see src/models/yolo_model.py).
"""

from __future__ import annotations

from typing import Any

import keras
import tensorflow as tf


class RandomGaussianBlur(keras.layers.Layer):
    """Blur a fraction of images slightly (3x3 Gaussian), to mimic soft focus."""

    def __init__(self, probability: float = 0.2, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.probability = probability
        kernel_1d = tf.constant([1.0, 2.0, 1.0]) / 4.0
        kernel = tf.tensordot(kernel_1d, kernel_1d, axes=0)[:, :, None, None]
        self.kernel = tf.tile(kernel, [1, 1, 3, 1])  # one kernel per RGB channel

    def call(self, images: tf.Tensor, training: bool = True) -> tf.Tensor:
        if not training or self.probability <= 0:
            return images
        blurred = tf.nn.depthwise_conv2d(images, self.kernel, [1, 1, 1, 1], "SAME")
        batch = tf.shape(images)[0]
        apply = tf.random.uniform([batch, 1, 1, 1]) < self.probability
        return tf.where(apply, blurred, images)


def build_augmenter(cfg: dict[str, Any]) -> keras.Sequential:
    """Create the augmentation pipeline from the `augment` section of the config.

    Expects float images in the 0..1 range.
    """
    layers: list[keras.layers.Layer] = []
    if cfg.get("flip", True):
        layers.append(keras.layers.RandomFlip("horizontal"))
    if cfg.get("rotation", 0) > 0:
        layers.append(keras.layers.RandomRotation(cfg["rotation"], fill_mode="reflect"))
    if cfg.get("zoom", 0) > 0:
        layers.append(keras.layers.RandomZoom((-cfg["zoom"], cfg["zoom"]), fill_mode="reflect"))
    if cfg.get("brightness", 0) > 0:
        layers.append(keras.layers.RandomBrightness(cfg["brightness"], value_range=(0.0, 1.0)))
    if cfg.get("contrast", 0) > 0:
        layers.append(keras.layers.RandomContrast(cfg["contrast"]))
    if cfg.get("blur_probability", 0) > 0:
        layers.append(RandomGaussianBlur(cfg["blur_probability"]))
    return keras.Sequential(layers, name="augment")
