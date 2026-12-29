"""Face detection and preprocessing.

Baseline detector: OpenCV's bundled frontal-face Haar cascade, matching the
model author's approach. The detector is replaceable: anything with a
``detect(image_bgr) -> list[BBox]`` method can be injected (tests do this).

Preprocessing contract for the verified deepfakeguard_v2 export:
largest face -> expand box by 18% on each side (clipped to the image) ->
resize 224x224 INTER_AREA -> BGR to RGB -> float32 pixels in the original
0-255 range -> batch dimension, NHWC layout. No division by 255 and no
ImageNet normalisation: the exported graph rescales internally and the
model card specifies raw 0-255 input.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from ml.config import MLConfig

# (x, y, width, height) in original-image pixels.
BBox = tuple[int, int, int, int]


class FaceDetector(Protocol):
    def detect(self, image_bgr: np.ndarray) -> list[BBox]:
        ...


class HaarFaceDetector:
    """OpenCV frontal-face Haar cascade (bundled XML, no download)."""

    def __init__(self, cascade_path: str | Path | None = None) -> None:
        if cascade_path is None:
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.cascade_path = Path(cascade_path)
        if not self.cascade_path.is_file():
            raise RuntimeError(f"Haar cascade XML not found: {self.cascade_path.name}")
        self._cascade = cv2.CascadeClassifier(str(self.cascade_path))
        if self._cascade.empty():
            raise RuntimeError("Haar cascade failed to load")

    def detect(self, image_bgr: np.ndarray) -> list[BBox]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = self._cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]


def select_largest(faces: list[BBox]) -> BBox | None:
    if not faces:
        return None
    return max(faces, key=lambda box: box[2] * box[3])


def expand_box(box: BBox, margin: float, image_width: int, image_height: int) -> BBox:
    """Expand each side by ``margin`` of the box size, clipped to the image."""
    x, y, w, h = box
    pad_x = int(round(w * margin))
    pad_y = int(round(h * margin))
    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(image_width, x + w + pad_x)
    y1 = min(image_height, y + h + pad_y)
    return (x0, y0, max(0, x1 - x0), max(0, y1 - y0))


def crop_box_for(box: BBox, image_shape: tuple[int, ...], config: MLConfig) -> BBox:
    height, width = int(image_shape[0]), int(image_shape[1])
    return expand_box(box, config.face_margin, width, height)


def preprocess_crop(crop_bgr: np.ndarray, config: MLConfig) -> np.ndarray:
    """Resize/convert an already-cropped BGR face to a model tensor."""
    if crop_bgr.size == 0:
        raise ValueError("empty face crop")
    resized = cv2.resize(
        crop_bgr, (config.input_size, config.input_size), interpolation=cv2.INTER_AREA
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32)  # keep original 0-255 range
    return np.expand_dims(tensor, axis=0)  # NHWC: [1, 224, 224, 3]


def preprocess_face(
    image_bgr: np.ndarray, box: BBox, config: MLConfig
) -> tuple[np.ndarray, BBox]:
    """Return (NHWC float32 tensor in 0-255, expanded crop box)."""
    crop_box = crop_box_for(box, image_bgr.shape, config)
    x, y, w, h = crop_box
    if w <= 0 or h <= 0 or not math.isfinite(w * h):
        raise ValueError("face box is outside the image")
    crop = image_bgr[y : y + h, x : x + w]
    return preprocess_crop(crop, config), crop_box