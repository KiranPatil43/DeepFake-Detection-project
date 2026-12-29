"""Real-checkpoint tests: skipped (visibly) when weights are absent.

A synthetic tensor only proves runtime execution; it is NOT a verified
photo-to-score pipeline.
"""

import numpy as np
import pytest

from ml.config import DEFAULT_LABELS_PATH, DEFAULT_MODEL_PATH, MLConfig
from ml.face import HaarFaceDetector
from ml.model import inspect_model, load_session

pytestmark = pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.is_file(),
    reason="weights not present at ml/weights/deepfakeguard_v2.onnx",
)


def test_real_model_inspect_and_synthetic_tensor():
    config = MLConfig()
    assert DEFAULT_LABELS_PATH.is_file()
    info = inspect_model(config)
    assert info["inputs"][0]["shape"][1:] == [224, 224, 3]
    assert info["outputs"][0]["shape"][1] == 1
    assert "CPUExecutionProvider" in info["providers"]
    assert info["sha256"]

    session = load_session(config)
    for value in (0.0, 128.0, 255.0):
        tensor = np.full((1, 224, 224, 3), value, dtype=np.float32)
        real, fake = session.predict_scores(tensor)[0]
        assert 0.0 <= real <= 1.0
        assert fake == pytest.approx(1.0 - real)


def test_haar_cascade_loads():
    detector = HaarFaceDetector()
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    assert detector.detect(blank) == []