"""Private persistent SIFTA process used only by the local Advanced API."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import sys
from typing import Any

from ml import sifta
from ml.config import MLConfig
from ml.sifta_worker import extract
from ml.standalone import check_video


class Detector:
    def __init__(self) -> None:
        self.model: Any = None

    def analyze(self, path: Path) -> dict:
        check_video(path, MLConfig())
        try:
            if self.model is None:
                self.model = sifta.load_detector()
            else:
                sifta.verify_assets()
        except Exception:
            return {"error": "sifta_load_failed"}
        if self.model.device != "cpu" or self.model.model.training:
            return {"error": "sifta_device_error"}
        return extract(self.model, path)


def main() -> None:
    if sys.stdin.isatty() or sys.stdout.isatty():
        raise ValueError("Private worker requires pipes")
    detector = Detector()
    while True:
        line = sys.stdin.buffer.readline(65536)
        if not line or not line.endswith(b"\n"):
            return
        token, path = json.loads(line)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                reply = detector.analyze(Path(path))
            message = json.dumps([token, reply], allow_nan=False)
        except Exception:
            print(json.dumps([token, {"error": "sifta_extraction_failed"}]), flush=True)
            return
        print(message, flush=True)
        if "error" in reply:
            return
        del line, token, path, reply, message


if __name__ == "__main__":
    main()