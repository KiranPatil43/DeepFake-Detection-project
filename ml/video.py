"""Video analysis: sampled frames, approximate face tracks, aggregation.

Frame-based analysis only: no audio, no motion learning, sparse samples are
not continuous evidence. Faces are associated across sampled frames by a
simple documented rule (IoU >= 0.30, or centre distance <= half the larger
box dimension) against each track's last box. This is approximate tracking,
not identity recognition; a new track starts when association is unreliable,
and different people are never silently merged into one score.

Sampling: with reliable metadata (finite fps > 0 and frame_count > 0),
samples are spread across the full clip at evenly spaced sample centres,
targeting 1 sample/second capped at 24. Short clips still get samples.
With unreliable metadata, a bounded fallback takes every Nth decoded frame
(default 30th) up to the cap, discloses which portion was sampled, and marks
timestamps estimated (frame_index / 30 assumed fps is NOT invented: the
timestamp is null and timestamp_estimated is true).

Coverage policy: no usable samples -> inconclusive/no_usable_face_samples;
usable < 3 while sampled >= 3, or usable/sampled < 0.4 ->
inconclusive/insufficient_coverage (scores still reported); a tie for most
usable samples between tracks -> inconclusive/ambiguous_tracking with a
warning. The primary track is the one with most usable samples, tie-break
earliest track id, and summaries are labelled primary-track-only.
"""

from __future__ import annotations

import math
import statistics
import time
from pathlib import Path
from typing import Any, Callable

import cv2

from ml.assets import AssetError, validate_model_file
from ml.config import MLConfig
from ml.face import BBox, FaceDetector, HaarFaceDetector, preprocess_face, select_largest
from ml.model import ModelError, ModelSession, decide, load_session
from ml.quality import assess_crop_quality
from ml.results import AnalysisResult, FrameSample, ModelInfo, TrackSummary

VIDEO_EXTENSIONS = {".mp4"}
# VideoCapture also opens individual photos. Check the first container box
# before decoding, allowing older clips and leading padding before ftyp.
_MP4_FIRST_BOXES = {b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide", b"uuid"}
VIDEO_LIMITATIONS = (
    "Frame-based analysis of sparse samples only: no audio analysis, no "
    "motion learning, and samples are not continuous evidence.",
    "Highest fake-score timestamps mean highest in this clip, not "
    "confirmed manipulation.",
)


def sampling_plan(
    fps: float, frame_count: int, config: MLConfig
) -> dict[str, Any]:
    """Pure sampling plan. Reliable metadata spreads samples over the clip."""
    reliable = (
        math.isfinite(fps) and fps > 0 and frame_count > 0
    )
    if not reliable:
        return {
            "mode": "fallback_stride",
            "reliable_metadata": False,
            "duration_seconds": None,
            "target_frame_indices": [],
            "timestamps_seconds": [],
            "frame_stride": config.fallback_frame_stride,
            "max_samples": config.max_video_samples,
        }
    duration = frame_count / fps
    count = min(
        config.max_video_samples,
        max(1, math.ceil(duration * config.target_samples_per_second)),
    )
    timestamps = [(i + 0.5) * duration / count for i in range(count)]
    indices: list[int] = []
    for stamp in timestamps:
        index = min(frame_count - 1, max(0, round(stamp * fps)))
        if index not in indices:
            indices.append(index)
    return {
        "mode": "spread",
        "reliable_metadata": True,
        "duration_seconds": duration,
        "target_frame_indices": indices,
        "timestamps_seconds": [index / fps for index in indices],
        "frame_stride": None,
        "max_samples": config.max_video_samples,
    }


def box_iou(a: BBox, b: BBox) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def _centre_distance(a: BBox, b: BBox) -> float:
    return math.hypot(
        (a[0] + a[2] / 2) - (b[0] + b[2] / 2),
        (a[1] + a[3] / 2) - (b[1] + b[3] / 2),
    )


def associate_track(box: BBox, tracks: list[dict[str, Any]]) -> int:
    """Return track id for box, creating a new track when unreliable."""
    best_id: int | None = None
    best_iou = 0.0
    for track in tracks:
        iou = box_iou(box, track["last_box"])
        if iou > best_iou:
            best_iou, best_id = iou, track["track_id"]
    if best_id is not None and best_iou >= 0.30:
        return best_id
    for track in tracks:
        last = track["last_box"]
        limit = 0.5 * max(box[2], box[3], last[2], last[3])
        if _centre_distance(box, last) <= limit:
            return int(track["track_id"])
    new_id = len(tracks)
    tracks.append({"track_id": new_id, "last_box": box, "samples": []})
    return new_id


def _failed(config: MLConfig, reason: str, started: float, **kw: Any) -> AnalysisResult:
    result = AnalysisResult(
        media_type="video",
        processing_status="failed",
        quality={
            "status": "not_assessed",
            "reason": reason,
            "sampled_frames": None,
            "primary_scored_frames": None,
            "primary_coverage": None,
            "counts": None,
            "warnings": [],
            "note": (
                "Crop-quality checks describe detection geometry only "
                "and are separate from the authenticity verdict. No "
                "warnings does not mean crops are verified good."
            ),
        },
        verdict="inconclusive",
        reason=reason,
        limitations=list(config.limitations) + list(VIDEO_LIMITATIONS),
        decision_policy=config.decision_policy,
        **kw,
    )
    result.timings_ms["total_ms"] = (time.perf_counter() - started) * 1000.0
    return result


def analyze_video(
    path: str | Path,
    config: MLConfig | None = None,
    detector: FaceDetector | None = None,
    model_session: ModelSession | None = None,
    capture_factory: Callable[[str], Any] | None = None,
) -> AnalysisResult:
    """Analyse one MP4 incrementally; never loads the full video in memory."""
    config = config or MLConfig()
    started = time.perf_counter()
    video_path = Path(path)

    if video_path.suffix.lower() not in VIDEO_EXTENSIONS:
        return _failed(config, "unsupported_video_format", started)
    if not video_path.is_file():
        return _failed(config, "file_not_found", started)
    if video_path.stat().st_size > config.max_video_bytes:
        return _failed(config, "video_too_large", started)
    try:
        with video_path.open("rb") as stream:
            if stream.read(8)[4:] not in _MP4_FIRST_BOXES:
                return _failed(config, "video_open_failed", started)
    except OSError:
        return _failed(config, "video_open_failed", started)

    model_info = ModelInfo()
    try:
        model_info.sha256 = validate_model_file(config.model_path).sha256
    except AssetError:
        return _failed(config, "model_unavailable", started, model=model_info)

    factory = capture_factory or (lambda p: cv2.VideoCapture(p))
    capture = factory(str(video_path))
    samples: list[FrameSample] = []
    tracks: list[dict[str, Any]] = []
    warnings: list[str] = []
    preprocessing_ms = 0.0
    inference_ms = 0.0
    sampled_portion: dict[str, Any] = {}
    frame_width: int | None = None
    frame_height: int | None = None
    competing_counts: dict[int, int] = {}
    try:
        if capture is None or not capture.isOpened():
            return _failed(config, "video_open_failed", started, model=model_info)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        plan = sampling_plan(fps, frame_count, config)
        if plan["duration_seconds"] is not None and (
            plan["duration_seconds"] > config.max_video_duration_seconds
        ):
            return _failed(config, "video_too_long", started, model=model_info)
        if not plan["reliable_metadata"]:
            warnings.append(
                "Video metadata (fps/frame count) was unreliable; bounded "
                f"fallback sampled every {config.fallback_frame_stride}th "
                "decoded frame up to the sample cap. Timestamps are "
                "estimated and reported as null."
            )

        try:
            detector = detector or HaarFaceDetector()
            session = model_session or load_session(config)
        except Exception:
            return _failed(config, "model_unavailable", started, model=model_info)
        model_info.execution_provider = (
            session.providers[0] if session.providers else None
        )

        targets = {
            index: stamp
            for index, stamp in zip(
                plan["target_frame_indices"], plan["timestamps_seconds"]
            )
        }
        frame_index = -1
        decoded_any = False
        reached_eof = False
        while True:
            if plan["mode"] == "spread" and len(samples) >= len(targets):
                break
            if plan["mode"] == "fallback_stride" and len(samples) >= config.max_video_samples:
                break
            ok, frame = capture.read()
            if not ok or frame is None:
                reached_eof = True
                break
            decoded_any = True
            if frame_width is None and frame is not None:
                frame_height, frame_width = int(frame.shape[0]), int(frame.shape[1])
            frame_index += 1
            if plan["mode"] == "spread":
                if frame_index not in targets:
                    continue
                timestamp: float | None = float(targets[frame_index])
                estimated = False
            else:
                if frame_index % config.fallback_frame_stride != 0:
                    continue
                timestamp = None
                estimated = True

            sample = FrameSample(
                frame_index=frame_index,
                timestamp_seconds=timestamp,
                timestamp_estimated=estimated,
            )
            pre_started = time.perf_counter()
            faces = detector.detect(frame)
            sample.face_count = len(faces)
            selected = select_largest(faces)
            if selected is None:
                sample.skip_reason = "no_usable_face"
                samples.append(sample)
                continue
            sample.bbox = list(selected)
            competing_counts[frame_index] = sum(
                1 for box in faces
                if box != selected
                and box[2] * box[3] >= 0.50 * selected[2] * selected[3]
            )
            try:
                tensor, crop_box = preprocess_face(frame, selected, config)
            except ValueError:
                sample.skip_reason = "face_crop_failed"
                samples.append(sample)
                continue
            sample.crop_box = list(crop_box)
            preprocessing_ms += (time.perf_counter() - pre_started) * 1000.0
            inf_started = time.perf_counter()
            try:
                real, fake = session.predict_scores(tensor)[0]
            except ModelError:
                sample.skip_reason = "model_inference_failed"
                samples.append(sample)
                continue
            inference_ms += (time.perf_counter() - inf_started) * 1000.0
            sample.real_score, sample.fake_score = real, fake
            track_id = associate_track(selected, tracks)
            sample.track_id = track_id
            for track in tracks:
                if track["track_id"] == track_id:
                    track["last_box"] = selected
                    track["samples"].append(sample)
            samples.append(sample)

        if not decoded_any:
            return _failed(config, "video_decode_failed", started, model=model_info)
        if plan["mode"] == "spread" and len(samples) < len(targets):
            for index in sorted(targets)[len(samples):]:
                samples.append(
                    FrameSample(
                        frame_index=index,
                        timestamp_seconds=float(targets[index]),
                        skip_reason="decode_failed",
                    )
                )
            warnings.append("Some target frames could not be decoded.")
        sampled_portion = {
            "mode": plan["mode"],
            "reliable_metadata": plan["reliable_metadata"],
            "duration_seconds": plan["duration_seconds"],
            "first_sampled_frame": samples[0].frame_index if samples else None,
            "last_sampled_frame": samples[-1].frame_index if samples else None,
            "reached_end_of_stream": reached_eof,
            "partial_coverage_possible": bool(
                plan["mode"] == "fallback_stride" and not reached_eof
            ),
        }
    finally:
        if capture is not None:
            capture.release()

    usable = [s for s in samples if s.fake_score is not None]
    skipped = [s for s in samples if s.fake_score is None]
    summaries: list[TrackSummary] = []
    for track in tracks:
        track_samples = track["samples"]
        summaries.append(
            TrackSummary(
                track_id=int(track["track_id"]),
                usable_samples=len(track_samples),
                median_real_score=statistics.median(
                    [s.real_score for s in track_samples]
                ),
                median_fake_score=statistics.median(
                    [s.fake_score for s in track_samples]
                ),
            )
        )
    primary: TrackSummary | None = None
    ambiguous = False
    if summaries:
        ranked = sorted(summaries, key=lambda t: (-t.usable_samples, t.track_id))
        primary = ranked[0]
        primary.is_primary = True
        ambiguous = (
            len(ranked) > 1 and ranked[1].usable_samples == primary.usable_samples
        )

    coverage = {
        "sampled": len(samples),
        "usable": len(usable),
        "skipped": len(skipped),
        "usable_ratio": (len(usable) / len(samples)) if samples else 0.0,
        "sampled_portion": sampled_portion,
        "summary_scope": "primary_track_only" if primary else "none",
    }
    ranked_timestamps = [
        {
            "timestamp_seconds": s.timestamp_seconds,
            "timestamp_estimated": s.timestamp_estimated,
            "frame_index": s.frame_index,
            "track_id": s.track_id,
            "fake_score": s.fake_score,
            "real_score": s.real_score,
            "note": "highest fake score in this clip; not confirmed manipulation",
        }
        for s in sorted(usable, key=lambda s: -(s.fake_score or 0.0))[:5]
    ]

    if primary is None or not usable:
        verdict, reason = "inconclusive", "no_usable_face_samples"
        real_score = fake_score = None
    else:
        real_score = primary.median_real_score
        fake_score = primary.median_fake_score
        assert real_score is not None and fake_score is not None
        if ambiguous:
            verdict, reason = "inconclusive", "ambiguous_tracking"
            warnings.append(
                "Two or more face tracks have equally many usable samples; "
                "the summary applies to the earliest track only and no "
                "directional verdict is given."
            )
        elif (len(usable) < config.min_usable_samples and len(samples) >= 3) or (
            samples and len(usable) / len(samples) < config.min_usable_ratio
        ):
            verdict, reason = "inconclusive", "insufficient_coverage"
        else:
            verdict, reason, policy_warnings = decide(real_score, fake_score, config)
            warnings.extend(policy_warnings)
    if len(tracks) > 1:
        warnings.append(
            f"{len(tracks)} approximate face tracks were found; the headline "
            "scores summarise the primary track only."
        )

    return AnalysisResult(
        media_type="video",
        verdict=verdict,
        reason=reason,
        model=model_info,
        real_score=real_score,
        fake_score=fake_score,
        face_count=max((s.face_count for s in samples), default=0),
        warnings=warnings,
        frame_samples=samples,
        track_summaries=summaries,
        coverage=coverage,
        quality=assess_crop_quality(
            samples,
            primary.track_id if primary else None,
            frame_width,
            frame_height,
            config.face_margin,
            competing_counts,
        ),
        ranked_timestamps=ranked_timestamps,
        timings_ms={
            "preprocessing_ms": preprocessing_ms,
            "inference_ms": inference_ms,
            "total_ms": (time.perf_counter() - started) * 1000.0,
        },
        limitations=list(config.limitations) + list(VIDEO_LIMITATIONS),
        decision_policy=config.decision_policy,
    )
