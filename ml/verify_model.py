"""Single CLI for Part 02: inspect / image / video / explain.

PowerShell, from the project root:
  .\\.venv\\Scripts\\python.exe -m ml.verify_model --inspect
  .\\.venv\\Scripts\\python.exe -m ml.verify_model --image "data\\samples\\test.jpg"
  .\\.venv\\Scripts\\python.exe -m ml.verify_model --video "data\\samples\\test.mp4"
  .\\.venv\\Scripts\\python.exe -m ml.verify_model --image "data\\samples\\test.jpg" --explain --output-dir "storage\\explanations"

Exit codes: 0 = completed (including inconclusive), 2 = processing failed
or model unavailable. --json prints machine-readable output only.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

from ml.assets import AssetError
from ml.config import MLConfig
from ml.model import ModelError, inspect_model
from ml.results import AnalysisResult


def _config_from_args(args: argparse.Namespace) -> MLConfig:
    config = MLConfig()
    overrides: dict[str, Any] = {}
    if args.model:
        overrides["model_path"] = Path(args.model)
    if args.labels:
        overrides["labels_path"] = Path(args.labels)
    if args.fake_threshold is not None:
        overrides["fake_score_threshold"] = args.fake_threshold
    if args.real_threshold is not None:
        overrides["real_score_threshold"] = args.real_threshold
    if args.grid is not None:
        overrides["occlusion_grid"] = args.grid
    return dataclasses.replace(config, **overrides) if overrides else config


def _print_result(result: AnalysisResult, as_json: bool) -> None:
    if as_json:
        print(result.to_json())
        return
    print(f"media_type: {result.media_type}")
    print(f"processing_status: {result.processing_status}")
    print(f"verdict: {result.verdict}")
    print(f"reason: {result.reason}")
    print(f"real_score: {result.real_score}")
    print(f"fake_score: {result.fake_score}")
    print(f"face_count: {result.face_count}")
    if result.coverage:
        print(f"coverage: {json.dumps(result.coverage)}")
    for warning in result.warnings:
        print(f"warning: {warning}")
    print(f"timings_ms: {json.dumps(result.timings_ms)}")
    if result.explanation:
        print(f"explanation: {json.dumps(result.explanation)}")
    print("Scores are raw model outputs, not proof of authenticity.")


def _explain_video(path: Path, result: AnalysisResult, config: MLConfig,
                   output_dir: Path | None) -> dict[str, Any] | None:
    """Occlusion explanation for the highest fake-score sampled frame."""
    usable = [s for s in result.frame_samples if s.fake_score is not None and s.crop_box]
    if not usable:
        return {"method": "occlusion_sensitivity", "status": "not_run",
                "reason": "no usable sampled frame"}
    sample = max(usable, key=lambda s: s.fake_score or 0.0)
    import cv2

    from ml.explain import explain_image_face
    from ml.model import load_session

    capture = cv2.VideoCapture(str(path))
    frame = None
    try:
        index = -1
        while index < sample.frame_index:
            ok, candidate = capture.read()
            if not ok:
                break
            index += 1
            frame = candidate
    finally:
        capture.release()
    if frame is None or index != sample.frame_index:
        return {"method": "occlusion_sensitivity", "status": "not_run",
                "reason": "could not re-decode selected frame"}
    explanation = explain_image_face(
        frame,
        tuple(sample.crop_box),  # type: ignore[arg-type]
        load_session(config),
        config,
        output_dir=output_dir,
        source_path=path,
    )
    explanation["frame_index"] = sample.frame_index
    explanation["timestamp_seconds"] = sample.timestamp_seconds
    return explanation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Part 02 ML engine CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--inspect", action="store_true")
    group.add_argument("--image")
    group.add_argument("--video")
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--output-dir")
    parser.add_argument("--model")
    parser.add_argument("--labels")
    parser.add_argument("--fake-threshold", type=float)
    parser.add_argument("--real-threshold", type=float)
    parser.add_argument("--grid", type=int)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    config = _config_from_args(args)
    output_dir = Path(args.output_dir) if args.output_dir else None

    try:
        if args.inspect:
            info = inspect_model(config)
            print(json.dumps(info, indent=2))
            return 0
        if args.image:
            from ml.image import analyze_image

            result = analyze_image(
                args.image, config=config, explain=args.explain,
                output_dir=output_dir,
            )
        else:
            from ml.video import analyze_video

            result = analyze_video(args.video, config=config)
            if args.explain and result.processing_status == "completed":
                result.explanation = _explain_video(
                    Path(args.video), result, config, output_dir
                )
    except (AssetError, ModelError, ValueError, OSError) as exc:
        payload = {"status": "failed", "error": str(exc)}
        print(json.dumps(payload, indent=2) if args.json else f"error: {exc}")
        return 2
    _print_result(result, args.json)
    return 0 if result.processing_status == "completed" else 2


if __name__ == "__main__":
    sys.exit(main())