"""Score-blind crop-quality warnings for video results.

Rules reuse the audit_03 flag definitions that work on a single uploaded
video (no reference clip, labels or model scores):
- size outlier: primary box width < 0.60x or > 1.67x clip median width
- position jump: centre shift > 0.15 frame dimension or IoU < 0.30 vs
  previous primary sample
- competing detection: another detection area >= 0.50x selected area
- low primary coverage: primary scored / sampled < 0.80
- clipped crop margin: intended 18% expansion extends beyond the frame

These checks describe detection geometry only. A competing detection does
not prove multiple people are present. A clipped margin does not prove a
partial face. No warnings does not mean crops are verified good: a
consistently off-centre track with stable size/position is missed by
design. Quality warnings are separate from the authenticity verdict and
never change which frames or faces are scored.
"""

from __future__ import annotations

import statistics
from typing import Any

from ml.results import FrameSample

MESSAGES = {
    "competing_detections_present": (
        "Some sampled frames had another detection at least half the size "
        "of the selected face box. This does not prove multiple people "
        "are present."
    ),
    "primary_position_jumps": (
        "The selected face box moved abruptly between some sampled "
        "frames, so crops may not show a consistent region."
    ),
    "primary_size_outliers": (
        "Some selected face boxes were much smaller or larger than the "
        "typical box in this video, so those crops may show a partial "
        "or inconsistent facial region."
    ),
    "clipped_crop_margins": (
        "The intended crop margin reached the frame edge in some sampled "
        "frames. This does not by itself prove a partial face."
    ),
    "low_primary_coverage": (
        "The primary face track covers less than 80% of sampled frames."
    ),
    "face_not_detected_in_some_samples": (
        "No usable face was detected in some sampled frames."
    ),
}

NOTE = (
    "Crop-quality checks describe detection geometry only and are "
    "separate from the authenticity verdict. No warnings does not mean "
    "crops are verified good."
)


def _not_assessed(reason: str) -> dict[str, Any]:
    return {
        "status": "not_assessed",
        "reason": reason,
        "sampled_frames": None,
        "primary_scored_frames": None,
        "primary_coverage": None,
        "counts": None,
        "warnings": [],
        "note": NOTE,
    }


def assess_crop_quality(
    samples: list[FrameSample],
    primary_track_id: int | None,
    frame_width: int | None,
    frame_height: int | None,
    face_margin: float,
    competing_counts: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Assess primary-track crop geometry; never alters scoring."""
    if not samples:
        return _not_assessed("no_sampled_frames")
    if not frame_width or not frame_height:
        return _not_assessed("frame_dimensions_unavailable")
    primary = [
        s for s in samples
        if primary_track_id is not None
        and s.track_id == primary_track_id
        and s.bbox is not None
        and s.fake_score is not None
    ]
    sampled = len(samples)
    coverage = len(primary) / sampled if sampled else 0.0
    counts = {
        "competing_detections": 0,
        "position_jumps": 0,
        "size_outliers": 0,
        "clipped_crop_margins": 0,
        "missing_detections": sum(
            1 for s in samples if s.skip_reason == "no_usable_face"
        ),
    }
    if primary:
        median_width = statistics.median([s.bbox[2] for s in primary if s.bbox])
        prev: list[int] | None = None
        for sample in primary:
            assert sample.bbox is not None
            x, y, w, h = sample.bbox
            if competing_counts and competing_counts.get(sample.frame_index, 0) > 0:
                counts["competing_detections"] += 1
            if w < 0.60 * median_width or w > 1.67 * median_width:
                counts["size_outliers"] += 1
            pad_x = int(round(w * face_margin))
            pad_y = int(round(h * face_margin))
            if (
                x - pad_x < 0
                or y - pad_y < 0
                or x + w + pad_x > frame_width
                or y + h + pad_y > frame_height
            ):
                counts["clipped_crop_margins"] += 1
            if prev is not None:
                px, py, pw, ph = prev
                dx = abs((x + w / 2) - (px + pw / 2))
                dy = abs((y + h / 2) - (py + ph / 2))
                x0, y0 = max(x, px), max(y, py)
                x1, y1 = min(x + w, px + pw), min(y + h, py + ph)
                inter = max(0, x1 - x0) * max(0, y1 - y0)
                union = w * h + pw * ph - inter
                iou = inter / union if union else 0.0
                if dx > 0.15 * frame_width or dy > 0.15 * frame_height or iou < 0.30:
                    counts["position_jumps"] += 1
            prev = sample.bbox
    warnings: list[dict[str, Any]] = []

    def add(code: str, count: int) -> None:
        if count > 0:
            warnings.append(
                {"code": code, "message": MESSAGES[code], "count": count}
            )

    add("competing_detections_present", counts["competing_detections"])
    add("primary_position_jumps", counts["position_jumps"])
    add("primary_size_outliers", counts["size_outliers"])
    add("clipped_crop_margins", counts["clipped_crop_margins"])
    add("face_not_detected_in_some_samples", counts["missing_detections"])
    if coverage < 0.80:
        warnings.append(
            {
                "code": "low_primary_coverage",
                "message": MESSAGES["low_primary_coverage"],
                "count": sampled - len(primary),
            }
        )
    return {
        "status": "assessed",
        "reason": None,
        "sampled_frames": sampled,
        "primary_scored_frames": len(primary),
        "primary_coverage": coverage,
        "counts": counts,
        "warnings": warnings,
        "note": NOTE,
    }
