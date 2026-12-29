"""Opt-in single-video inference. Phase 12 weights and cutoff remain experimental.

The API has one outstanding job. Each call owns its detector and crop collector.
No evaluation folders, reference clips, temporary patches or training labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, cast

import cv2
import numpy as np

from ml import phase09 as p
from ml.config import MLConfig, REPO_ROOT
from ml.explain import explain_image_face
from ml.face import BBox
from ml.model import ModelSession
from ml.results import AnalysisResult

CUTOFF = 0.05
# Phase 11 detector mapping is kept independent of the frozen experiment scripts.
WEIGHT = REPO_ROOT / "ml/weights/sifta/face_detection_yunet_2023mar.onnx"
PIN = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def retry(reason: str | None, margin: float | None, failed: bool = False) -> bool:
    return not failed and margin is None and reason in {
        "no_usable_face_samples", "insufficient_coverage"
    }


def passes(primary: int | None, coverage: float | None) -> bool:
    return primary is not None and primary >= 3 and coverage is not None and .4 <= coverage <= 1.


def mapped(row: np.ndarray, width: int, height: int, dw: int, dh: int) -> BBox | None:
    if len(row) != 15 or not np.isfinite(row).all() or not .60 <= float(row[-1]) <= 1.:
        return None
    x, y, w, h = map(float, row[:4])
    if w <= 0 or h <= 0:
        return None
    left = max(0, math.floor(x * width / dw))
    top = max(0, math.floor(y * height / dh))
    right = min(width, math.ceil((x + w) * width / dw))
    bottom = min(height, math.ceil((y + h) * height / dh))
    if min(right - left, bottom - top) < 30:
        return None
    return left, top, right - left, bottom - top


class YuNet:
    def __init__(self) -> None:
        if not WEIGHT.is_file() or p.base.sha256_of(WEIGHT) != PIN:
            raise p.Stop("yunet_integrity_failure")
        self.net = cv2.FaceDetectorYN.create(str(WEIGHT), "", (320, 320), .60, .30, 50,
                                            cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)

    def detect(self, image_bgr: np.ndarray) -> list[BBox]:
        h, w = image_bgr.shape[:2]
        scale = min(1., 640 / max(w, h))
        dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
        frame = image_bgr if scale == 1 else cv2.resize(image_bgr, (dw, dh), interpolation=cv2.INTER_AREA)
        self.net.setInputSize((dw, dh))
        _, rows = self.net.detect(frame)
        faces = [] if rows is None else [b for r in rows if (b := mapped(r, w, h, dw, dh)) is not None]
        return faces



@dataclass
class EnsembleResult(AnalysisResult):
    ensemble: dict[str, Any] = field(default_factory=dict)


def label(margin: float) -> str:
    if not math.isfinite(margin):
        raise p.Stop("invalid_margin")
    return "FAKE" if margin >= CUTOFF else "REAL"


def _scan(path: Path, session: ModelSession, cfg: MLConfig, use_yunet: bool) -> tuple:
    # SharedDetector captures the exact RGB crops used by GenConViT. Only the
    # per-instance face detector changes on retry. Tracking stays in analyze_video.
    detector = p.SharedDetector()
    if use_yunet:
        detector.haar = YuNet()
    collector = p.base.Collector(session)
    result = p.base.analyze_video(path, config=cfg, detector=detector,
                                  model_session=cast(ModelSession, collector))
    if result.processing_status != "completed":
        raise p.Stop(result.reason or "video_failed")
    return result, detector, collector.inputs


def _features(cfg: MLConfig, pairs: list[tuple[np.ndarray, float]]) -> tuple:
    """Phase 09 projection, verifying each feature against the scored crop."""
    net = cv2.dnn.readNetFromONNX(str(cfg.model_path))
    layer, = [name for name in net.getLayerNames() if "/global_average_pooling2d_1/Mean_Squeeze" in name]
    features = []
    for tensor, score in pairs:
        net.setInput(tensor)
        vector, raw = net.forward([layer, "output_0"])
        if (vector.shape != (1,1280) or not np.isfinite(vector).all()
                or not abs(1.-float(raw.item())-score) <= 1e-4):
            raise p.Stop("deepfakeguard_feature_mismatch")
        features.append(vector[0].copy())
    matrix = np.asarray(features, dtype=float)
    return matrix.mean(0), matrix.std(0)


def _explain(path: Path, result: AnalysisResult, session: ModelSession, cfg: MLConfig) -> dict:
    primary, = [t.track_id for t in result.track_summaries if t.is_primary]
    candidates = [s for s in result.frame_samples if s.track_id==primary
                  and s.fake_score is not None and s.crop_box]
    chosen = max(candidates, key=lambda s:float(s.fake_score))
    cap = cv2.VideoCapture(str(path))
    try:
        for _ in range(chosen.frame_index):
            if not cap.grab():
                raise ValueError("sample_unavailable")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("sample_unavailable")
    finally:
        cap.release()
    box = cast(BBox, tuple(chosen.crop_box))
    explanation = explain_image_face(frame, box, session, cfg)
    if not math.isclose(explanation["original_fake_score"], chosen.fake_score, abs_tol=1e-5):
        raise ValueError("sample_score_mismatch")
    explanation.update(frame_index=chosen.frame_index, timestamp_seconds=chosen.timestamp_seconds,
                       timestamp_estimated=chosen.timestamp_estimated, track_id=primary,
                       target="deepfakeguard_frame_fake_score",
                       selection="highest_primary_fake_score",
                       note="One frame's DeepfakeGuard response to masking. This does not localise a forgery or explain the ensemble.")
    return explanation

def analyze_ensemble(path: Path, session: ModelSession, cfg: MLConfig, explain: bool = False,
                     *, sifta_features: Callable[[Path], dict] | None = None) -> EnsembleResult:
    """Return component diagnostics with a separate uncalibrated experimental label."""
    start = perf_counter()
    result = EnsembleResult("video")
    details: dict[str, Any] = dict(version="phase12", validated=False,
        route=None, retry_reason=None, haar_primary_coverage=None,
        experimental_label=None, margin=None, cutoff=CUTOFF, sifta_clips=None,
        components={"deepfakeguard":None, "genconvit_ed":None, "sifta":None})
    try:
        p.base.check_video(path, cfg)
        if (cfg.fake_score_threshold is not None or cfg.real_score_threshold is not None
                or cfg.face_margin != .18 or cfg.input_size != 224):
            raise p.Stop("ensemble_configuration_mismatch")
        if p.base.sha256_of(cfg.model_path) != p.base.DG_HASH or session.providers!=["CPUExecutionProvider"]:
            raise p.Stop("deepfakeguard_contract_mismatch")
        candidate = p.candidate(p.CANDIDATE)
        details["route"] = "haar"
        scan, detector, tensors = _scan(path,session,cfg,False)
        details["haar_primary_coverage"] = (scan.quality or {}).get("primary_coverage")
        if retry(scan.reason, None):
            details.update(route="yunet", retry_reason=scan.reason)
            del detector, tensors
            scan, detector, tensors = _scan(path,session,cfg,True)
            scan.warnings.append("YuNet retried the video after low Haar face coverage.")
        result = EnsembleResult(**vars(scan))
        details["components"]["deepfakeguard"] = scan.fake_score
        pairs = p.base.primary(scan,tensors)
        if details["route"]=="yunet" and not passes(len(pairs),(scan.quality or {}).get("primary_coverage")):
            raise p.Stop("insufficient_primary_support",False)
        if not p.base.WORKER.is_file():
            raise p.Stop("sifta_environment_missing")
        crops = detector.selected(scan)
        if len(crops)!=len(pairs):
            raise p.Stop("genconvit_alignment_failed")
        dg = (scan.fake_score, *_features(cfg,pairs))
        details["primary_frames"] = len(pairs)
        t = perf_counter()
        gc,_ = p.gc_scores(crops)
        result.timings_ms["genconvit_ms"] = (perf_counter()-t)*1000
        details["components"]["genconvit_ed"] = gc
        del crops, pairs, tensors, detector
        t = perf_counter()
        reply = (sifta_features or p.base.sifta_features)(path)
        result.timings_ms["sifta_ms"] = (perf_counter()-t)*1000
        details["sifta_clips"] = reply.get("count")
        if reply.get("multiple"):
            result.warnings.append("SIFTA selected the largest face among multiple detections.")
        fused = p.fuse(candidate,dg,reply,gc)
        details["components"]["sifta"] = fused["sifta_score"]
        margin = float(fused["margin"])
        details.update(experimental_label=label(margin), margin=margin)
        result.reason = "threshold_not_validated"
        if explain:
            t = perf_counter()
            try:
                result.explanation = _explain(path, result, session, cfg)
            except (ValueError, RuntimeError, cv2.error, OSError):
                result.warnings.append("Frame explanation unavailable. The ensemble prediction is unchanged.")
            result.timings_ms["explanation_ms"] = (perf_counter()-t)*1000
    except p.Stop as exc:
        if exc.failed:
            return EnsembleResult("video",processing_status="failed",reason=exc.reason)
        result.reason = exc.reason
    result.ensemble = details
    result.verdict = "inconclusive"
    result.timings_ms["total_ms"] = (perf_counter()-start)*1000
    result.limitations.extend([
        "Top-level scores and the frame timeline describe DeepfakeGuard alone.",
        "The ensemble margin is uncalibrated. GenConViT output order is provisional.",
        "SIFTA may use a different face. No audio is analysed.",
    ])
    return result