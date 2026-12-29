"""Shared fakes: mock session/detector/capture for isolated tests only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ml.config import MLConfig
from ml.model import ModelSession


class FakeIO:
    def __init__(self, name, shape, type_="tensor(float)"):
        self.name, self.shape, self.type = name, shape, type_


class FakeRawSession:
    """Returns a fixed probability, or one per batch row from a callable."""

    def __init__(self, probability=0.9, shape=(None, 224, 224, 3), output=None):
        self.probability = probability
        self._shape = list(shape)
        self._output = output
        self.calls = 0

    def get_inputs(self):
        return [FakeIO("input", self._shape)]

    def get_outputs(self):
        return [FakeIO("output_0", [None, 1])]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, output_names, feeds):
        self.calls += 1
        tensor = next(iter(feeds.values()))
        batch = int(tensor.shape[0])
        if self._output is not None:
            return [self._output]
        if callable(self.probability):
            values = [self.probability(tensor[i]) for i in range(batch)]
        else:
            values = [self.probability] * batch
        return [np.asarray(values, dtype=np.float32).reshape(batch, 1)]


class FakeDetector:
    def __init__(self, faces):
        self.faces = faces

    def detect(self, image_bgr):
        return list(self.faces)


@pytest.fixture
def config(tmp_path: Path) -> MLConfig:
    """Config pointing at a dummy weights file (hash only; session is faked)."""
    weights = tmp_path / "deepfakeguard_v2.onnx"
    weights.write_bytes(b"\x08\x01dummy-onnx-bytes-for-hash-only")
    labels = tmp_path / "labels_v2.json"
    labels.write_text(
        '{"class_names": ["fake", "real"], "label_to_index": {"fake": 0, "real": 1},'
        ' "index_to_label": {"0": "fake", "1": "real"},'
        ' "positive_class_name": "real", "negative_class_name": "fake"}',
        encoding="utf-8",
    )
    return MLConfig(model_path=weights, labels_path=labels)


@pytest.fixture
def fake_session(config: MLConfig) -> ModelSession:
    return ModelSession(FakeRawSession(0.9), config)