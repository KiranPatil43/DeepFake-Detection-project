"""Configuration for the Part 02 ML engine.

Paths are resolved relative to the repository root (the parent of this
package), never relative to the caller's current working directory, so the
Part 03 backend can import this package from anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = REPO_ROOT / "ml" / "weights" / "deepfakeguard_v2.onnx"
DEFAULT_LABELS_PATH = REPO_ROOT / "ml" / "weights" / "labels_v2.json"

MODEL_NAME = "deepfakeguard_v2"
MODEL_VERSION = "v2"


@dataclass(frozen=True)
class MLConfig:
    """Tunable limits and policy. Defaults are CPU-laptop friendly."""

    model_path: Path = DEFAULT_MODEL_PATH
    labels_path: Path = DEFAULT_LABELS_PATH

    # Preprocessing contract for the verified deepfakeguard_v2 export.
    input_size: int = 224
    face_margin: float = 0.18  # expand each side of the face box by 18%

    # Image limits.
    max_image_bytes: int = 20 * 1024 * 1024  # 20 MiB
    max_image_dimension: int = 8000
    max_image_pixels: int = 40_000_000

    # Video limits and sampling: ~1 sample/second, capped, spread over the
    # whole clip when metadata is reliable.
    max_video_bytes: int = 200 * 1024 * 1024  # 200 MiB
    max_video_duration_seconds: float = 600.0
    target_samples_per_second: float = 1.0
    max_video_samples: int = 24
    fallback_frame_stride: int = 30  # used only when metadata is unreliable

    # Coverage policy for video summaries (documented in ml/video.py).
    min_usable_samples: int = 3
    min_usable_ratio: float = 0.4

    # Occlusion explanation.
    occlusion_grid: int = 7
    max_occlusion_cells: int = 100

    # Decision policy. No validated operating threshold exists yet, so both
    # default to None: scores are returned with an inconclusive verdict and
    # reason "threshold_not_validated". Setting a threshold is an explicit,
    # unvalidated experiment and is reported as such in every result.
    fake_score_threshold: float | None = None
    real_score_threshold: float | None = None

    limitations: tuple[str, ...] = field(
        default=(
            "Scores are raw model outputs, not measured accuracy, calibrated "
            "confidence, or proof of authenticity.",
            "Only the largest detected face is analysed per image/frame; "
            "other people in the media are not checked.",
            "The model was trained on face-swap manipulations (Celeb-DF v2); "
            "it is not validated for fully AI-generated media.",
            "Research and non-commercial use only, per the model author.",
        )
    )

    def __post_init__(self) -> None:
        if not 0.0 <= self.face_margin <= 1.0:
            raise ValueError("face_margin must be between 0 and 1")
        if self.max_video_samples < 1:
            raise ValueError("max_video_samples must be at least 1")
        if self.occlusion_grid < 1 or self.occlusion_grid**2 > self.max_occlusion_cells:
            raise ValueError("occlusion grid exceeds max_occlusion_cells")
        for name, value in (
            ("fake_score_threshold", self.fake_score_threshold),
            ("real_score_threshold", self.real_score_threshold),
        ):
            if value is not None and not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if (
            self.fake_score_threshold is not None
            and self.real_score_threshold is not None
            and self.fake_score_threshold + self.real_score_threshold <= 1.0
        ):
            raise ValueError(
                "fake_score_threshold + real_score_threshold must exceed 1 "
                "so both cannot trigger on the same scores"
            )

    @property
    def decision_policy(self) -> dict[str, object]:
        return {
            "fake_score_threshold": self.fake_score_threshold,
            "real_score_threshold": self.real_score_threshold,
            "validated": False,
        }