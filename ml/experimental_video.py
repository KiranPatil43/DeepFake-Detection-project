"""Research-only single-MP4 fusion. Never imported by the app.

GenConViT output 0 is provisionally fake-side. Scores aren't probabilities
of forgery. The optional cutoff is for development, never a validated verdict.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, cast

import numpy as np

from ml.config import MLConfig
from ml.model import ModelSession, load_session
from ml.results import AnalysisResult
from ml.single_video_eval import combine
from ml.video import analyze_video

DG_HASH = "87facafa6ff2752f9e4d463ee22a43c369efa7e247eb627886f2b42c50ee9212"
GC_HASH = "59605cda6b03322d1c2d892b4ba058d0a004b6c79b886fdbc2f420c897f7b9ae"


class CollectedInputs:
    """Only the current clip's successful 224px face inputs, in scoring order."""

    def __init__(self, delegate: ModelSession) -> None:
        self.delegate = delegate
        self.providers = delegate.providers
        self.inputs: list[np.ndarray] = []

    def predict_scores(self, tensor: np.ndarray) -> list[tuple[float, float]]:
        scores = self.delegate.predict_scores(tensor)
        if len(scores) != 1 or tensor.shape != (1, 224, 224, 3):
            raise ValueError("Unexpected batch in single-video analysis")
        self.inputs.append(tensor.copy())
        return scores


def gc_input(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float32, copy=False) / 255.0
    mean = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)
    return np.ascontiguousarray(((rgb - mean) / std).transpose(0, 3, 1, 2))


def gc_score(session: Any, rgb: np.ndarray) -> float:
    logits = session.run(["output"], {"input": gc_input(rgb)})[0]
    if logits.shape != (1, 2) or not np.isfinite(logits).all():
        raise ValueError("Invalid GenConViT logits")
    x = float(logits[0, 0])
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def fuse(base: AnalysisResult, tensors: list[np.ndarray], gc: Any,
         cutoff: float | None = None) -> dict[str, Any]:
    if base.media_type != "video" or (cutoff is not None and not 0 < cutoff < 1):
        raise ValueError("Expected a video and an optional cutoff between zero and one")
    out: dict[str, Any] = dict(
        verdict="inconclusive", reason=base.reason, validated=False,
        gc_order_provisional=True, combined_score=None, above_experimental_cutoff=None,
        warnings=base.warnings, processing_status=base.processing_status,
    )
    if base.processing_status != "completed" or base.reason != "threshold_not_validated":
        return out
    primary = [track for track in base.track_summaries if track.is_primary]
    used = [s for s in base.frame_samples if s.fake_score is not None]
    if len(primary) != 1 or len(used) != len(tensors) or base.fake_score is None:
        raise ValueError("Cannot align primary samples with inputs")
    inputs = [tensor for sample, tensor in zip(used, tensors, strict=True)
              if sample.track_id == primary[0].track_id]
    if not inputs or len(inputs) != primary[0].usable_samples:
        raise ValueError("Unexpected primary sample count")
    gc_mean = statistics.fmean(gc_score(gc, rgb) for rgb in inputs)
    combined = combine(base.fake_score, gc_mean)[2]
    out.update(deepfakeguard=base.fake_score, genconvit=gc_mean, combined_score=combined,
               primary_frames=len(inputs), experimental_cutoff=cutoff,
               above_experimental_cutoff=None if cutoff is None else combined >= cutoff)
    return out


def run(video: Path, weights: Path, cutoff: float | None = None) -> dict[str, Any]:
    import onnxruntime as ort

    if video.suffix.lower() != ".mp4":
        raise ValueError("This experiment supports MP4 only")
    config = MLConfig()
    for path, expected in [(weights, GC_HASH), (config.model_path, DG_HASH)]:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("Unexpected model file")
    collector = CollectedInputs(load_session(config))
    # analyze_video uses only providers and predict_scores on its model_session.
    base = analyze_video(video, config=config, model_session=cast(ModelSession, collector))
    second = None
    if base.processing_status == "completed" and base.reason == "threshold_not_validated":
        second = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
    return fuse(base, collector.inputs, second, cutoff)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--genconvit", type=Path, required=True)
    parser.add_argument("--experimental-cutoff", type=float)
    args = parser.parse_args()
    try:
        output = run(args.video, args.genconvit, args.experimental_cutoff)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Experiment unavailable ({type(error).__name__}). Check MP4 and model files.\n")
    print(json.dumps(output, allow_nan=False))
    if output["processing_status"] != "completed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()