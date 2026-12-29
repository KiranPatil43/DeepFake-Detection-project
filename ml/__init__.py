"""Part 02 ML engine: independent of FastAPI and React.

Part 03 backend usage (no web server needed):

    from ml import analyze_image, analyze_video, inspect_model
    result = analyze_image("data/samples/test.jpg")   # AnalysisResult
    payload = result.to_dict()                        # JSON-ready dict

Exports are lazy so importing ml does not load OpenCV/ONNX Runtime.
"""

from typing import Any

__all__ = [
    "AnalysisResult",
    "MLConfig",
    "analyze_image",
    "analyze_video",
    "inspect_model",
]


def __getattr__(name: str) -> Any:
    if name == "analyze_image":
        from ml.image import analyze_image

        return analyze_image
    if name == "analyze_video":
        from ml.video import analyze_video

        return analyze_video
    if name == "inspect_model":
        from ml.model import inspect_model

        return inspect_model
    if name == "MLConfig":
        from ml.config import MLConfig

        return MLConfig
    if name == "AnalysisResult":
        from ml.results import AnalysisResult

        return AnalysisResult
    raise AttributeError(name)