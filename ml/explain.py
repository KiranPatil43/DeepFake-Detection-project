"""Occlusion-sensitivity explanations (not Grad-CAM).

The expanded face crop is divided into a configurable grid (default 7x7).
Each cell is masked in turn with the crop's mean colour and the model is
re-run. delta = original_fake_score - masked_fake_score, so a positive
delta means masking that region reduced the fake score: the region
influenced the prediction towards "fake". This shows influence, not which
pixels were definitely manipulated.

Grad-CAM is deferred: it needs gradients from a verified gradient-enabled
version of this exact model, which is not available; the ONNX export is
inference-only. Occlusion maps are never labelled Grad-CAM.

Artifacts are saved only when an output directory is explicitly given, the
source media is never overwritten, and results reference file names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ml.config import MLConfig
from ml.face import BBox, preprocess_crop
from ml.model import ModelSession


def occlusion_deltas(
    crop_bgr: np.ndarray, session: ModelSession, config: MLConfig
) -> tuple[np.ndarray, float]:
    """Return (grid x grid delta array, original fake score)."""
    grid = config.occlusion_grid
    original_tensor = preprocess_crop(crop_bgr, config)
    original_fake = session.predict_scores(original_tensor)[0][1]

    height, width = crop_bgr.shape[:2]
    mean_colour = crop_bgr.reshape(-1, crop_bgr.shape[2]).mean(axis=0)
    masked_tensors = []
    for row in range(grid):
        for col in range(grid):
            masked = crop_bgr.copy()
            y0, y1 = row * height // grid, (row + 1) * height // grid
            x0, x1 = col * width // grid, (col + 1) * width // grid
            masked[y0:y1, x0:x1] = mean_colour
            masked_tensors.append(preprocess_crop(masked, config))
    batch = np.concatenate(masked_tensors, axis=0)
    masked_fake = [fake for _real, fake in session.predict_scores(batch)]
    deltas = original_fake - np.asarray(masked_fake, dtype=np.float64).reshape(grid, grid)
    return deltas, original_fake


def _heatmap_image(deltas: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Colourised heatmap for display only; raw deltas are reported in JSON."""
    peak = float(np.max(np.abs(deltas))) or 1.0
    scaled = np.clip((deltas / peak) * 0.5 + 0.5, 0.0, 1.0)
    gray = (scaled * 255).astype(np.uint8)
    colour = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    return cv2.resize(colour, size, interpolation=cv2.INTER_NEAREST)


def explain_image_face(
    image_bgr: np.ndarray,
    crop_box: BBox,
    session: ModelSession,
    config: MLConfig,
    output_dir: Path | None = None,
    source_path: Path | None = None,
) -> dict[str, Any]:
    x, y, w, h = crop_box
    crop = image_bgr[y : y + h, x : x + w]
    deltas, original_fake = occlusion_deltas(crop, session, config)

    artifacts: list[str] = []
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        heatmap = _heatmap_image(deltas, (w, h))
        overlay = image_bgr.copy()
        overlay[y : y + h, x : x + w] = cv2.addWeighted(
            overlay[y : y + h, x : x + w], 0.55, heatmap, 0.45, 0
        )
        for name, picture in (
            ("face_crop.png", crop),
            ("occlusion_heatmap.png", heatmap),
            ("occlusion_overlay.png", overlay),
        ):
            destination = output_dir / name
            if source_path is not None and destination.resolve() == source_path.resolve():
                raise ValueError("explanation output must not overwrite source media")
            if not cv2.imwrite(str(destination), picture):
                raise OSError(f"could not write explanation artifact {name}")
            artifacts.append(name)

    return {
        "method": "occlusion_sensitivity",
        "grid": config.occlusion_grid,
        "masking": "each grid cell replaced with the face crop mean colour",
        "delta_definition": "original_fake_score - masked_fake_score; "
        "positive means the region influenced the prediction towards fake",
        "original_fake_score": original_fake,
        "delta_min": float(deltas.min()),
        "delta_max": float(deltas.max()),
        "deltas": [[float(v) for v in row] for row in deltas],
        "crop_box": list(crop_box),
        "artifacts": artifacts,
        "note": "Influence map only; not Grad-CAM and not proof of manipulation.",
    }