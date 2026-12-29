"""Typed, JSON-serializable result structures for Part 02.

Vocabulary matches docs/api.md: verdict is one of likely_real, likely_fake,
inconclusive. A processing failure (processing_status="failed") is distinct
from a completed but inconclusive analysis. Results never contain absolute
local paths or raw media.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

VERDICTS = ("likely_real", "likely_fake", "inconclusive")


@dataclass
class ModelInfo:
    name: str = "deepfakeguard_v2"
    version: str = "v2"
    sha256: str | None = None
    execution_provider: str | None = None


@dataclass
class FrameSample:
    frame_index: int
    timestamp_seconds: float | None = None
    timestamp_estimated: bool = False
    face_count: int = 0
    track_id: int | None = None
    bbox: list[int] | None = None
    crop_box: list[int] | None = None
    real_score: float | None = None
    fake_score: float | None = None
    skip_reason: str | None = None


@dataclass
class TrackSummary:
    track_id: int
    usable_samples: int
    median_real_score: float | None = None
    median_fake_score: float | None = None
    is_primary: bool = False


@dataclass
class AnalysisResult:
    media_type: str  # "image" or "video"
    processing_status: str = "completed"  # "completed" or "failed"
    verdict: str = "inconclusive"
    reason: str | None = None
    model: ModelInfo = field(default_factory=ModelInfo)
    real_score: float | None = None
    fake_score: float | None = None
    face_count: int | None = None
    selected_bbox: list[int] | None = None
    crop_box: list[int] | None = None
    warnings: list[str] = field(default_factory=list)
    frame_samples: list[FrameSample] = field(default_factory=list)
    track_summaries: list[TrackSummary] = field(default_factory=list)
    coverage: dict[str, Any] | None = None
    quality: dict[str, Any] | None = None
    ranked_timestamps: list[dict[str, Any]] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    explanation: dict[str, Any] | None = None
    limitations: list[str] = field(default_factory=list)
    decision_policy: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}")
        if self.processing_status not in ("completed", "failed"):
            raise ValueError("processing_status must be completed or failed")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)