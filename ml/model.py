"""ONNX session management and score interpretation.

Verified model contract (deepfakeguard_v2): one input "input",
[batch, 224, 224, 3] float32 NHWC; one output "output_0", [batch, 1]
float32; the single sigmoid value is the probability of REAL (class 1).
FAKE is class 0, so fake_score = 1 - p. Sigmoid is never applied twice.

One reusable session per process (cached by model path), CPU only.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ml.assets import AssetError, load_labels, validate_model_file
from ml.config import MLConfig

_RANGE_TOLERANCE = 1e-6
_session_cache: dict[str, "ModelSession"] = {}


class ModelError(RuntimeError):
    """Raised for incompatible models or invalid model outputs."""


def interpret_real_probability(p: float) -> tuple[float, float]:
    """Return (real_score, fake_score) for a verified sigmoid output p."""
    if not math.isfinite(p) or p < -_RANGE_TOLERANCE or p > 1.0 + _RANGE_TOLERANCE:
        raise ModelError(f"model output is not a probability: {p!r}")
    real = min(1.0, max(0.0, float(p)))
    return real, 1.0 - real


def validate_output_array(output: Any, batch: int) -> list[float]:
    array = np.asarray(output, dtype=np.float64)
    if array.shape != (batch, 1):
        raise ModelError(
            f"unexpected model output shape {array.shape}; expected ({batch}, 1)"
        )
    values = [float(v) for v in array[:, 0]]
    for value in values:
        interpret_real_probability(value)  # raises on NaN/inf/out-of-range
    return values


def decide(
    real_score: float, fake_score: float, config: MLConfig
) -> tuple[str, str | None, list[str]]:
    """Decision policy, kept separate from inference.

    With no configured thresholds (the default, because none is validated)
    the verdict is inconclusive with reason threshold_not_validated and the
    raw scores are still returned.
    """
    warnings: list[str] = []
    if config.fake_score_threshold is None and config.real_score_threshold is None:
        return "inconclusive", "threshold_not_validated", warnings
    warnings.append(
        "Decision threshold was configured manually and is not validated; "
        "treat the verdict as exploratory."
    )
    if (
        config.fake_score_threshold is not None
        and fake_score >= config.fake_score_threshold
    ):
        return "likely_fake", "fake_score_above_configured_threshold", warnings
    if (
        config.real_score_threshold is not None
        and real_score >= config.real_score_threshold
    ):
        return "likely_real", "real_score_above_configured_threshold", warnings
    return "inconclusive", "below_configured_decision_threshold", warnings


class ModelSession:
    """Wraps an ONNX Runtime session (or a compatible fake in tests)."""

    def __init__(self, raw_session: Any, config: MLConfig) -> None:
        self._session = raw_session
        self.config = config
        inputs = raw_session.get_inputs()
        outputs = raw_session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ModelError(
                f"expected exactly one input and one output, got "
                f"{len(inputs)} inputs and {len(outputs)} outputs"
            )
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        self._verify_input(inputs[0])

    def _verify_input(self, model_input: Any) -> None:
        shape = list(model_input.shape)
        size = self.config.input_size
        # Verified layout is NHWC [batch, 224, 224, 3]. Anything else (for
        # example NCHW) is rejected clearly rather than silently transposed.
        if len(shape) != 4 or shape[1] != size or shape[2] != size or shape[3] != 3:
            raise ModelError(
                f"incompatible model input shape {shape}; expected "
                f"[batch, {size}, {size}, 3] float32 NHWC"
            )
        if "float" not in str(model_input.type):
            raise ModelError(f"incompatible model input type {model_input.type}")

    @property
    def providers(self) -> list[str]:
        return list(self._session.get_providers())

    def inspect(self) -> dict[str, Any]:
        def describe(entries: Any) -> list[dict[str, Any]]:
            return [
                {"name": e.name, "shape": list(e.shape), "type": str(e.type)}
                for e in entries
            ]

        return {
            "inputs": describe(self._session.get_inputs()),
            "outputs": describe(self._session.get_outputs()),
            "providers": self.providers,
        }

    def predict_real_probabilities(self, tensor: np.ndarray) -> list[float]:
        array = np.asarray(tensor, dtype=np.float32)
        if array.ndim != 4 or array.shape[1:] != (
            self.config.input_size,
            self.config.input_size,
            3,
        ):
            raise ModelError(
                f"input tensor must be [batch, {self.config.input_size}, "
                f"{self.config.input_size}, 3], got {array.shape}"
            )
        outputs = self._session.run([self.output_name], {self.input_name: array})
        if not outputs:
            raise ModelError("model returned no outputs")
        return validate_output_array(outputs[0], batch=int(array.shape[0]))

    def predict_scores(self, tensor: np.ndarray) -> list[tuple[float, float]]:
        return [
            interpret_real_probability(p)
            for p in self.predict_real_probabilities(tensor)
        ]


def load_session(config: MLConfig) -> ModelSession:
    """Load (once per process per model path) a CPU ONNX session."""
    key = str(config.model_path.resolve())
    cached = _session_cache.get(key)
    if cached is not None:
        return cached
    validate_model_file(config.model_path)
    load_labels(config.labels_path)
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ModelError(
            "onnxruntime is not installed; run: "
            ".\\.venv\\Scripts\\python.exe -m pip install -r ml/requirements.txt"
        ) from exc
    raw = ort.InferenceSession(
        str(config.model_path), providers=["CPUExecutionProvider"]
    )
    session = ModelSession(raw, config)
    if "CPUExecutionProvider" not in session.providers:
        raise ModelError(f"CPUExecutionProvider not active: {session.providers}")
    _session_cache[key] = session
    return session


def inspect_model(config: MLConfig | None = None) -> dict[str, Any]:
    """Inspect assets, labels, tensors, providers and the Haar cascade."""
    config = config or MLConfig()
    info: dict[str, Any] = {
        "model_name": "deepfakeguard_v2",
        "model_version": "v2",
        "model_file": Path(config.model_path).name,
        "labels_file": Path(config.labels_path).name,
    }
    asset = validate_model_file(config.model_path)
    info["size_bytes"] = asset.size_bytes
    info["sha256"] = asset.sha256
    labels = load_labels(config.labels_path)
    info["labels"] = {
        "class_names": list(labels.class_names),
        "label_to_index": labels.label_to_index,
        "sigmoid_output_class": labels.positive_class_name,
        "score_direction": "output p = real_score; fake_score = 1 - p",
    }
    session = load_session(config)
    info.update(session.inspect())
    from ml.face import HaarFaceDetector

    detector = HaarFaceDetector()
    info["face_detector"] = {
        "type": "opencv_haar_frontalface_default",
        "cascade_file": detector.cascade_path.name,
        "loaded": True,
    }
    info["decision_policy"] = config.decision_policy
    return info


__all__ = [
    "AssetError",
    "ModelError",
    "ModelSession",
    "decide",
    "inspect_model",
    "interpret_real_probability",
    "load_session",
    "validate_output_array",
]