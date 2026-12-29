"""Image analysis: largest face -> model scores. No whole-image fallback."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ml.assets import AssetError, validate_model_file
from ml.config import MLConfig
from ml.face import FaceDetector, HaarFaceDetector, preprocess_face, select_largest
from ml.model import ModelError, ModelSession, decide, load_session
from ml.results import AnalysisResult, ModelInfo

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _failed(config: MLConfig, reason: str, started: float, **kw: Any) -> AnalysisResult:
    result = AnalysisResult(
        media_type="image",
        processing_status="failed",
        verdict="inconclusive",
        reason=reason,
        limitations=list(config.limitations),
        decision_policy=config.decision_policy,
        **kw,
    )
    result.timings_ms["total_ms"] = (time.perf_counter() - started) * 1000.0
    return result


def analyze_image(
    path: str | Path,
    config: MLConfig | None = None,
    detector: FaceDetector | None = None,
    model_session: ModelSession | None = None,
    explain: bool = False,
    output_dir: str | Path | None = None,
) -> AnalysisResult:
    """Analyse one JPEG/PNG. Returns a result; failures are reported in it.

    A completed analysis with no usable face is inconclusive with null
    scores. The whole image is never classified as a fallback.
    """
    config = config or MLConfig()
    started = time.perf_counter()
    image_path = Path(path)

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        return _failed(config, "unsupported_image_format", started)
    if not image_path.is_file():
        return _failed(config, "file_not_found", started)
    if image_path.stat().st_size > config.max_image_bytes:
        return _failed(config, "image_too_large", started)

    preprocess_started = time.perf_counter()
    # Python handles Unicode paths on Windows. OpenCV detects formats from
    # bytes, so keep its decoder restricted to the supported image types.
    try:
        encoded = image_path.read_bytes()
        if not encoded.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
            return _failed(config, "image_decode_failed", started)
        image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return _failed(config, "image_decode_failed", started)
    if image is None:
        return _failed(config, "image_decode_failed", started)
    height, width = int(image.shape[0]), int(image.shape[1])
    if (
        width > config.max_image_dimension
        or height > config.max_image_dimension
        or width * height > config.max_image_pixels
    ):
        return _failed(config, "image_dimensions_too_large", started)

    try:
        detector = detector or HaarFaceDetector()
        faces = detector.detect(image)
    except Exception:
        return _failed(config, "face_detector_unavailable", started)

    model_info = ModelInfo()
    try:
        asset = validate_model_file(config.model_path)
        model_info.sha256 = asset.sha256
    except AssetError:
        return _failed(
            config, "model_unavailable", started, face_count=len(faces), model=model_info
        )

    if not faces:
        result = AnalysisResult(
            media_type="image",
            verdict="inconclusive",
            reason="no_usable_face",
            model=model_info,
            face_count=0,
            warnings=["No usable frontal face was detected; no score was produced."],
            limitations=list(config.limitations),
            decision_policy=config.decision_policy,
        )
        result.timings_ms = {
            "preprocessing_ms": (time.perf_counter() - preprocess_started) * 1000.0,
            "inference_ms": 0.0,
            "total_ms": (time.perf_counter() - started) * 1000.0,
        }
        return result

    selected = select_largest(faces)
    assert selected is not None
    warnings: list[str] = []
    if len(faces) > 1:
        warnings.append(
            f"{len(faces)} faces detected; only the largest was analysed. "
            "Other people in the image were not checked."
        )
    try:
        tensor, crop_box = preprocess_face(image, selected, config)
    except ValueError:
        return _failed(
            config, "face_crop_failed", started, face_count=len(faces), model=model_info
        )
    preprocessing_ms = (time.perf_counter() - preprocess_started) * 1000.0

    inference_started = time.perf_counter()
    try:
        session = model_session or load_session(config)
        model_info.execution_provider = (
            session.providers[0] if session.providers else None
        )
        real_score, fake_score = session.predict_scores(tensor)[0]
    except (AssetError, ModelError):
        return _failed(
            config,
            "model_inference_failed",
            started,
            face_count=len(faces),
            selected_bbox=list(selected),
            model=model_info,
        )
    inference_ms = (time.perf_counter() - inference_started) * 1000.0

    verdict, reason, policy_warnings = decide(real_score, fake_score, config)
    warnings.extend(policy_warnings)

    explanation = None
    if explain:
        from ml.explain import explain_image_face

        explanation = explain_image_face(
            image,
            crop_box,
            session,
            config,
            output_dir=Path(output_dir) if output_dir else None,
            source_path=image_path,
        )

    result = AnalysisResult(
        media_type="image",
        verdict=verdict,
        reason=reason,
        model=model_info,
        real_score=real_score,
        fake_score=fake_score,
        face_count=len(faces),
        selected_bbox=list(selected),
        crop_box=list(crop_box),
        warnings=warnings,
        timings_ms={
            "preprocessing_ms": preprocessing_ms,
            "inference_ms": inference_ms,
            "total_ms": (time.perf_counter() - started) * 1000.0,
        },
        explanation=explanation,
        limitations=list(config.limitations),
        decision_policy=config.decision_policy,
    )
    return result
