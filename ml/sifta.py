"""Optional research-only SIFTA adapter for one local MP4.

Runs only when explicitly invoked. No imports from the live API or changes to
the DeepfakeGuard runtime. The detector's threshold is not validated here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "ml" / "weights" / "sifta"
REVISION = "ab290e8237f7011af4afa8603f37c6c0777b1d87"
SHA256 = {
    "model.safetensors": "18eb940f8588414d64cb162b96d0925dfdf4c10123ce6b82d79687d64eb7f412",
    "face_detection_yunet_2023mar.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
}
GIT_BLOBS = {
    "handler.py": "dd70eaf4af94bb8dc4d1e3f3316582c36e95d70f",
    "sifta_config.json": "6c00f79003c8b743ded187ac69a1b8942875be9e",
    "xclip_config.json": "c8a8f2209c2e0c73679e351a2dc5e0417f9d9559",
}


def verify_assets() -> None:
    for name, expected in SHA256.items():
        with (WEIGHTS / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Wrong weights for {name}")
    for name, expected in GIT_BLOBS.items():
        contents = (WEIGHTS / name).read_bytes()
        blob = b"blob %d\0" % len(contents) + contents
        if hashlib.sha1(blob, usedforsecurity=False).hexdigest() != expected:
            raise ValueError(f"Wrong snapshot for {name}")


def load_detector() -> Any:
    verify_assets()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import runpy
    import torch

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    module = runpy.run_path(str(WEIGHTS / "handler.py"))
    return module["EndpointHandler"](str(WEIGHTS))


def analyze_mp4(path: Path) -> dict[str, Any]:
    if path.suffix.lower() != ".mp4" or not path.is_file():
        raise ValueError("Select an existing MP4 video.")
    if not 0 < path.stat().st_size <= 200 * 1024 * 1024:
        raise ValueError("Select a nonempty MP4 up to 200 MiB.")
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or not math.isfinite(frames):
            raise ValueError("Cannot read video metadata.")
        if frames < 15 or frames / fps > 600:
            raise ValueError("Video must contain at least 15 frames and last up to 10 minutes.")
    finally:
        cap.release()

    start = time.perf_counter()
    detector = load_detector()
    loaded = time.perf_counter()
    output = detector({"inputs": path.read_bytes(), "parameters": {"details": True}})
    # Never return thumbnails, raw frame content, file names or local paths.
    result: dict[str, Any] = {
        "model": "SIFTA X-CLIP-B/16", "revision": REVISION, "device": detector.device,
        "media_type": "video", "verdict": "inconclusive", "threshold_validated": False,
        "load_seconds": round(loaded - start, 3),
        "analysis_seconds": round(time.perf_counter() - loaded, 3),
    }
    if output.get("error") == "no_face_detected":
        return {**result, "reason": "no_usable_face_samples", "fake_score": None}
    score = float(output["p_fake"])
    if not 0 <= score <= 1 or output["clips_scored"] < 1:
        raise ValueError("Invalid detector output.")
    return {**result, "reason": "threshold_not_validated", "fake_score": score,
            "author_threshold": output["threshold"], "clips_scored": output["clips_scored"],
            "faces": output["faces"], "scope": "largest face per clip"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(analyze_mp4(args.video), allow_nan=False, indent=2))
    except ValueError as exc:
        parser.exit(2, f"SIFTA: {exc}\n")
    except Exception as exc:
        parser.exit(2, f"SIFTA unavailable ({type(exc).__name__}). Check installation and MP4.\n")


if __name__ == "__main__":
    main()