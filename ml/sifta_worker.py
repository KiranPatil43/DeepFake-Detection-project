"""Private local subprocess for the pinned SIFTA environment. Input and output use pipes."""
from __future__ import annotations

import contextlib
import ctypes
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


def peak_mib() -> float | None:
    """Operating system high-water mark for the current process, in MiB."""
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32),
                        ("peak", ctypes.c_size_t), ("rest", ctypes.c_size_t * 7)]
        counters = Counters()
        counters.size = ctypes.sizeof(counters)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(counters), counters.size)
        return round(counters.peak / 1048576, 1) if ok else None
    import resource
    divisor = 1048576 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor, 1)


def extract(detector: Any, path: Path) -> dict:
    """Mirror Group A primary-face sampling. Return no media or individual embeddings."""
    import torch

    clips, total = detector._read_clips(str(path))
    if len(clips) != 4 or [s for s,_ in clips] != detector._starts(total):
        return {"reason": "insufficient_sifta_clips", "count": len(clips)}
    pooled: list[np.ndarray] = []
    scores: list[float] = []
    starts: list[int] = []
    multiple = 0

    def capture(module: Any, args: tuple) -> None:
        vector = args[0].detach()
        if tuple(vector.shape) != (1, 512) or not torch.isfinite(vector).all():
            raise ValueError("Invalid SIFTA feature vector")
        pooled.append(vector[0].cpu().numpy().copy())

    hook = detector.model.head.register_forward_pre_hook(capture)
    try:
        for start, frames in clips:
            if len(frames) != 8:
                return {"reason": "insufficient_sifta_clips", "count": len(scores)}
            boxes = detector._tracks(frames)
            if not boxes:
                continue
            multiple += int(len(boxes) > 1)
            crops = [detector._crop(frame, boxes[0]) for frame in frames]
            tensor = detector._tensor(crops).unsqueeze(0).to(detector.device)
            with torch.no_grad():
                prob = torch.softmax(detector.model(tensor).float()/detector.T, -1)[0, 1].item()
            if not 0 <= prob <= 1:
                raise ValueError("Invalid SIFTA score")
            starts.append(int(start))
            scores.append(prob)
    finally:
        hook.remove()
    if len(scores) != 4:
        return {"reason": "insufficient_sifta_faces", "count": len(scores)}
    if len(pooled) != 4:
        raise ValueError("Feature and score mismatch")
    values = np.stack(pooled).astype(np.float64)
    return dict(score=float(np.mean(scores)), starts=starts, count=4, multiple=multiple,
                mean=values.mean(0).tolist(), sd=values.std(0).tolist())


def run(path: Path) -> dict:
    from ml import sifta
    from ml.config import MLConfig
    import cv2

    cfg = MLConfig()
    if path.suffix.lower() != ".mp4" or not path.is_file() or not 0 < path.stat().st_size <= cfg.max_video_bytes:
        return {"error": "invalid_video"}
    cap = cv2.VideoCapture(str(path))
    try:
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if (not cap.isOpened() or not math.isfinite(n) or not math.isfinite(fps)
                or fps <= 0 or n < 15 or n/fps > cfg.max_video_duration_seconds):
            return {"error": "invalid_video_metadata"}
    finally:
        cap.release()
    start = time.perf_counter()
    try:
        detector = sifta.load_detector()
    except Exception:
        return {"error": "sifta_load_failed"}
    if detector.device != "cpu" or detector.model.training:
        return {"error": "sifta_device_error"}
    loaded = time.perf_counter()
    result = extract(detector, path)
    result.update(load_s=round(loaded-start,3), analysis_s=round(time.perf_counter()-loaded,3),
                  peak_mib=peak_mib())
    return result


def main() -> None:
    try:
        if sys.stdin.isatty() or sys.stdout.isatty():
            raise ValueError("Private worker requires pipes")
        with contextlib.redirect_stdout(sys.stderr):
            result = run(Path(json.loads(sys.stdin.buffer.read().decode("utf-8"))))
        print(json.dumps(result,allow_nan=False))
    except Exception:
        print(json.dumps({"error":"sifta_extraction_failed"}))


if __name__ == "__main__":
    main()