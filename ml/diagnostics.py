"""Diagnostic helpers for Part 02 model-reliability investigation.

Additive only: nothing here changes production inference, preprocessing,
face selection, labels, or decision policy. These pure helpers exist so
paired occlusion heatmaps, crop/compression robustness checks, and paired
ranking statistics are computed consistently and are unit-testable.

Occlusion convention (same as ml/explain.py):
    delta = original_fake_score - masked_fake_score
Positive delta (red): masking the region reduced the fake score, i.e. the
region pushed the model toward "fake". Negative delta (blue): masking
increased the fake score, i.e. the region pushed toward "real". Near zero
(neutral): minimal influence. Occlusion sensitivity describes model
behaviour; it is not confirmed manipulated pixels, not Grad-CAM, and not
forensic evidence.

Heatmaps must use ONE shared symmetric scale (shared_vmax) across every
map being compared. Per-map normalisation is deliberately not offered:
it exaggerates weak differences and makes maps incomparable.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Iterable, Sequence

import numpy as np

BBox = tuple[int, int, int, int]

# Diverging blue -> white -> red endpoints (RGB).
_BLUE = np.array([33, 102, 172], dtype=np.float64)
_WHITE = np.array([247, 247, 247], dtype=np.float64)
_RED = np.array([178, 24, 43], dtype=np.float64)


def signed_deltas(original_fake_score: float, masked_fake_scores: Any) -> np.ndarray:
    """delta = original_fake - masked_fake, elementwise."""
    return float(original_fake_score) - np.asarray(masked_fake_scores, dtype=np.float64)


def shared_vmax(delta_maps: Iterable[Any]) -> float:
    """One symmetric colour limit for a set of delta maps (global max |delta|)."""
    peak = 0.0
    for deltas in delta_maps:
        array = np.asarray(deltas, dtype=np.float64)
        if array.size:
            peak = max(peak, float(np.max(np.abs(array))))
    return peak if peak > 0 else 1.0


def diverging_colour(delta: float, vmax: float) -> tuple[int, int, int]:
    """Map one signed delta to RGB on a shared blue-white-red scale.

    delta = +vmax -> red, delta = 0 -> neutral white, delta = -vmax -> blue.
    Values beyond +/-vmax are clipped to the endpoints (callers that clip
    must disclose it in the legend).
    """
    if vmax <= 0:
        raise ValueError("vmax must be positive")
    t = max(-1.0, min(1.0, float(delta) / float(vmax)))
    if t >= 0:
        colour = _WHITE + (_RED - _WHITE) * t
    else:
        colour = _WHITE + (_BLUE - _WHITE) * (-t)
    return tuple(int(round(v)) for v in colour)  # type: ignore[return-value]


def colour_map_array(deltas: Any, vmax: float) -> np.ndarray:
    """Colourise a 2-D delta grid to an HxWx3 uint8 RGB array, shared scale."""
    array = np.asarray(deltas, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("deltas must be a 2-D grid")
    if vmax <= 0:
        raise ValueError("vmax must be positive")
    t = np.clip(array / float(vmax), -1.0, 1.0)[..., None]
    positive = _WHITE + (_RED - _WHITE) * np.maximum(t, 0.0)
    negative = _WHITE + (_BLUE - _WHITE) * np.maximum(-t, 0.0)
    rgb = np.where(t >= 0, positive, negative)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def legend_ticks(vmax: float) -> list[float]:
    """Numerical legend ticks for a shared symmetric scale."""
    if vmax <= 0:
        raise ValueError("vmax must be positive")
    return [-float(vmax), -float(vmax) / 2, 0.0, float(vmax) / 2, float(vmax)]


def match_paired_samples(
    original: Sequence[dict[str, Any]],
    manipulated: Sequence[dict[str, Any]],
    *,
    frame_tolerance: int = 0,
    timestamp_tolerance: float = 0.05,
) -> list[dict[str, Any]]:
    """Match samples from two clips by frame index (preferred) or timestamp.

    Each sample dict should carry frame_index and/or timestamp_seconds.
    A pair matches when frame indices differ by at most frame_tolerance,
    or (when frame indices are absent) timestamps differ by at most
    timestamp_tolerance seconds. Unmatched samples are returned with the
    missing side set to None so callers can count and disclose them;
    nothing is silently dropped or force-matched.
    """
    remaining = list(manipulated)
    pairs: list[dict[str, Any]] = []
    for sample in original:
        best: dict[str, Any] | None = None
        best_distance: float | None = None
        for candidate in remaining:
            distance = _sample_distance(
                sample, candidate, frame_tolerance, timestamp_tolerance
            )
            if distance is not None and (best_distance is None or distance < best_distance):
                best, best_distance = candidate, distance
        if best is not None:
            remaining.remove(best)
        pairs.append({"original": sample, "manipulated": best})
    for leftover in remaining:
        pairs.append({"original": None, "manipulated": leftover})
    return pairs


def _sample_distance(
    a: dict[str, Any],
    b: dict[str, Any],
    frame_tolerance: int,
    timestamp_tolerance: float,
) -> float | None:
    frame_a, frame_b = a.get("frame_index"), b.get("frame_index")
    if frame_a is not None and frame_b is not None:
        difference = abs(int(frame_a) - int(frame_b))
        return float(difference) if difference <= frame_tolerance else None
    time_a, time_b = a.get("timestamp_seconds"), b.get("timestamp_seconds")
    if time_a is not None and time_b is not None:
        difference = abs(float(time_a) - float(time_b))
        return difference if difference <= timestamp_tolerance else None
    return None


def crop_variant_box(
    face_box: BBox,
    image_width: int,
    image_height: int,
    *,
    margin: float = 0.18,
    dx: int = 0,
    dy: int = 0,
) -> BBox:
    """Face box expanded by margin per side, shifted by (dx, dy) px, clipped.

    Mirrors ml.face.expand_box maths (pad = round(size * margin) per side)
    so margin=0.18, dx=dy=0 reproduces the production crop box exactly.
    Offsets shift the expanded crop; clipping keeps it inside the frame.
    """
    x, y, w, h = (int(v) for v in face_box)
    pad_x = int(round(w * margin))
    pad_y = int(round(h * margin))
    x0 = max(0, x - pad_x + int(dx))
    y0 = max(0, y - pad_y + int(dy))
    x1 = min(image_width, x + w + pad_x + int(dx))
    y1 = min(image_height, y + h + pad_y + int(dy))
    return (x0, y0, max(0, x1 - x0), max(0, y1 - y0))


def _summary(values: Sequence[float]) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"n": 0, "median": None, "mean": None, "std": None, "iqr": None,
                "min": None, "max": None}
    ordered = sorted(clean)
    if len(ordered) >= 4:
        q1 = statistics.quantiles(ordered, n=4, method="inclusive")[0]
        q3 = statistics.quantiles(ordered, n=4, method="inclusive")[2]
        iqr: float | None = q3 - q1
    else:
        iqr = None
    return {
        "n": len(clean),
        "median": statistics.median(clean),
        "mean": statistics.fmean(clean),
        "std": statistics.pstdev(clean) if len(clean) > 1 else 0.0,
        "iqr": iqr,
        "min": ordered[0],
        "max": ordered[-1],
    }


def ranking_summary(
    original_scores: Sequence[float | None],
    manipulated_scores: Sequence[float | None],
) -> dict[str, Any]:
    """Paired ranking statistics for matched fake_scores (one pair of clips).

    Ranking is "correct" for a frame/pair when manipulated > original.
    This describes the supplied matched samples only; with one pair it is
    not a generalisation estimate.
    """
    pairs = [
        (float(o), float(m))
        for o, m in zip(original_scores, manipulated_scores)
        if o is not None and m is not None
    ]
    original = _summary([o for o, _ in pairs])
    manipulated = _summary([m for _, m in pairs])
    differences = [m - o for o, m in pairs]
    wins = sum(1 for d in differences if d > 0)
    ties = sum(1 for d in differences if d == 0)
    losses = sum(1 for d in differences if d < 0)
    median_difference = (
        (manipulated["median"] - original["median"])  # type: ignore[operator]
        if original["median"] is not None and manipulated["median"] is not None
        else None
    )
    return {
        "matched_frames": len(pairs),
        "original": original,
        "manipulated": manipulated,
        "median_difference_manipulated_minus_original": median_difference,
        "mean_difference": statistics.fmean(differences) if differences else None,
        "per_frame_manipulated_higher": wins,
        "per_frame_ties": ties,
        "per_frame_manipulated_lower": losses,
        "per_frame_win_rate": (wins + 0.5 * ties) / len(pairs) if pairs else None,
        "ranking_correct_by_median": (
            None if median_difference is None else median_difference > 0
        ),
    }


def paired_ranking_accuracy(pairs: Iterable[tuple[float | None, float | None]]) -> dict[str, Any]:
    """Fraction of complete (original, manipulated) pairs ranked correctly.

    Correct = manipulated fake_score > original fake_score. Ties count
    0.5 and are also reported separately. Incomplete pairs (either score
    missing) are counted and excluded from the denominator.
    """
    wins = ties = losses = incomplete = 0
    for original, manipulated in pairs:
        if original is None or manipulated is None:
            incomplete += 1
        elif manipulated > original:
            wins += 1
        elif manipulated == original:
            ties += 1
        else:
            losses += 1
    complete = wins + ties + losses
    return {
        "complete_pairs": complete,
        "incomplete_pairs": incomplete,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "paired_ranking_accuracy": (wins + 0.5 * ties) / complete if complete else None,
        "note": "ties count 0.5; incomplete pairs excluded from denominator",
    }


def delta_mass_by_region(
    deltas: Any, face_rect_normalised: tuple[float, float, float, float]
) -> dict[str, Any]:
    """Split occlusion delta mass inside the face box vs the margin ring.

    face_rect_normalised is (x0, y0, x1, y1) as fractions of the crop.
    A grid cell counts as inside when its centre lies inside the rect.
    Positive mass = sum of positive deltas (regions pushing toward fake);
    negative mass = sum of |negative deltas| (pushing toward real).
    The crop is mostly face by construction, so the ring is hair,
    background and context; interpret shares cautiously.
    """
    array = np.asarray(deltas, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("deltas must be a 2-D grid")
    rows, cols = array.shape
    x0, y0, x1, y1 = face_rect_normalised
    inside = np.zeros_like(array, dtype=bool)
    for row in range(rows):
        for col in range(cols):
            centre_x = (col + 0.5) / cols
            centre_y = (row + 0.5) / rows
            inside[row, col] = x0 <= centre_x <= x1 and y0 <= centre_y <= y1

    def mass(mask: np.ndarray) -> dict[str, float | int]:
        values = array[mask]
        return {
            "cells": int(mask.sum()),
            "positive_mass": float(values[values > 0].sum()) if values.size else 0.0,
            "negative_mass": float(-values[values < 0].sum()) if values.size else 0.0,
            "mean_delta": float(values.mean()) if values.size else 0.0,
        }

    inside_mass = mass(inside)
    ring_mass = mass(~inside)
    total_positive = inside_mass["positive_mass"] + ring_mass["positive_mass"]  # type: ignore[operator]
    total_negative = inside_mass["negative_mass"] + ring_mass["negative_mass"]  # type: ignore[operator]
    return {
        "inside_face_box": inside_mass,
        "margin_ring": ring_mass,
        "inside_share_of_positive_mass": (
            inside_mass["positive_mass"] / total_positive if total_positive else None  # type: ignore[operator]
        ),
        "inside_share_of_negative_mass": (
            inside_mass["negative_mass"] / total_negative if total_negative else None  # type: ignore[operator]
        ),
    }