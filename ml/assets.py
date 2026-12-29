"""Model asset and label validation.

The labels JSON was supplied by the user and is consistent with the model
card (single sigmoid output = probability of REAL, class 1; FAKE is class
0). It was not independently downloaded. Note the naming distinction:
"positive_class_name": "real" in the labels file describes the sigmoid
output class, while evaluation (ml/evaluate.py) treats *fake* as the
positive class. Those are different conventions for different purposes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


class AssetError(RuntimeError):
    """Raised when model assets are missing or inconsistent."""


@dataclass(frozen=True)
class Labels:
    class_names: tuple[str, str]
    label_to_index: dict[str, int]
    index_to_label: dict[int, str]
    positive_class_name: str
    negative_class_name: str


def validate_labels(data: dict[str, object]) -> Labels:
    try:
        class_names = list(data["class_names"])  # type: ignore[arg-type]
        label_to_index = {str(k): int(v) for k, v in dict(data["label_to_index"]).items()}  # type: ignore[arg-type]
        index_to_label = {int(k): str(v) for k, v in dict(data["index_to_label"]).items()}  # type: ignore[arg-type]
        positive = str(data["positive_class_name"])
        negative = str(data["negative_class_name"])
    except (KeyError, TypeError, ValueError) as exc:
        raise AssetError(f"labels file is malformed: {exc}") from exc

    if class_names != ["fake", "real"]:
        raise AssetError(f"class_names must be ['fake', 'real'], got {class_names}")
    if label_to_index != {"fake": 0, "real": 1}:
        raise AssetError(f"label_to_index disagrees with class_names: {label_to_index}")
    if index_to_label != {0: "fake", 1: "real"}:
        raise AssetError(f"index_to_label disagrees with label_to_index: {index_to_label}")
    if positive != "real" or negative != "fake":
        raise AssetError(
            "positive_class_name must be 'real' (the sigmoid output class) "
            "and negative_class_name must be 'fake'"
        )
    return Labels(
        class_names=("fake", "real"),
        label_to_index=label_to_index,
        index_to_label=index_to_label,
        positive_class_name=positive,
        negative_class_name=negative,
    )


def load_labels(path: Path) -> Labels:
    if not path.is_file():
        raise AssetError(f"labels file not found: {path.name} (expected at ml/weights/labels_v2.json)")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AssetError(f"could not read labels file: {exc}") from exc
    if not isinstance(data, dict):
        raise AssetError("labels file must contain a JSON object")
    return validate_labels(data)


@dataclass(frozen=True)
class ModelAssetInfo:
    size_bytes: int
    sha256: str


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_model_file(path: Path) -> ModelAssetInfo:
    """Check existence and that the file is a real binary, not a placeholder.

    This records the local hash only. No trusted published hash was found on
    the model card, so no integrity match against the publisher is claimed.
    """
    if not path.is_file():
        raise AssetError(
            "model weights not found. Copy deepfakeguard_v2.onnx to "
            "ml/weights/deepfakeguard_v2.onnx (relative to the project root)."
        )
    size = path.stat().st_size
    if size == 0:
        raise AssetError("model file is empty")
    with path.open("rb") as handle:
        head = handle.read(512)
    stripped = head.lstrip()
    if stripped.startswith(b"<") or b"<html" in head.lower():
        raise AssetError("model file looks like an HTML page, not ONNX weights")
    if head.startswith(b"version https://git-lfs.github.com"):
        raise AssetError("model file is a Git LFS pointer, not the actual weights")
    return ModelAssetInfo(size_bytes=size, sha256=sha256_of(path))