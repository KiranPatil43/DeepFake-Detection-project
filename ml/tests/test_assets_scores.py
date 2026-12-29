import json

import numpy as np
import pytest

from ml.assets import AssetError, load_labels, validate_labels, validate_model_file
from ml.config import MLConfig
from ml.model import (
    ModelError,
    ModelSession,
    decide,
    interpret_real_probability,
    validate_output_array,
)
from ml.tests.conftest import FakeRawSession

GOOD_LABELS = {
    "class_names": ["fake", "real"],
    "label_to_index": {"fake": 0, "real": 1},
    "index_to_label": {"0": "fake", "1": "real"},
    "positive_class_name": "real",
    "negative_class_name": "fake",
}


def test_labels_consistent():
    labels = validate_labels(GOOD_LABELS)
    assert labels.label_to_index == {"fake": 0, "real": 1}
    assert labels.positive_class_name == "real"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(class_names=["real", "fake"]),
        lambda d: d.update(label_to_index={"fake": 1, "real": 0}),
        lambda d: d.update(index_to_label={"0": "real", "1": "fake"}),
        lambda d: d.update(positive_class_name="fake"),
    ],
)
def test_inconsistent_labels_rejected(mutate):
    data = json.loads(json.dumps(GOOD_LABELS))
    mutate(data)
    with pytest.raises(AssetError):
        validate_labels(data)


def test_missing_labels_and_weights(tmp_path):
    with pytest.raises(AssetError):
        load_labels(tmp_path / "labels_v2.json")
    with pytest.raises(AssetError, match="ml/weights/deepfakeguard_v2.onnx"):
        validate_model_file(tmp_path / "deepfakeguard_v2.onnx")


def test_html_and_lfs_pointer_rejected(tmp_path):
    html = tmp_path / "m.onnx"
    html.write_bytes(b"<html>not a model</html>")
    with pytest.raises(AssetError, match="HTML"):
        validate_model_file(html)
    lfs = tmp_path / "l.onnx"
    lfs.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:abc")
    with pytest.raises(AssetError, match="LFS"):
        validate_model_file(lfs)


def test_score_direction_090():
    real, fake = interpret_real_probability(0.90)
    assert real == pytest.approx(0.90)
    assert fake == pytest.approx(0.10)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.5, 1.5])
def test_invalid_probabilities_rejected(bad):
    with pytest.raises(ModelError):
        interpret_real_probability(bad)


@pytest.mark.parametrize(
    "output",
    [np.zeros((1, 2)), np.zeros((2, 1)), np.array([[np.nan]]), np.array([[2.0]])],
)
def test_invalid_output_shapes_and_values_rejected(output):
    with pytest.raises(ModelError):
        validate_output_array(output, batch=1)


def test_incompatible_input_layout_rejected(config):
    with pytest.raises(ModelError, match="NHWC"):
        ModelSession(FakeRawSession(shape=(None, 3, 224, 224)), config)


def test_default_decision_is_inconclusive_threshold_not_validated(config):
    verdict, reason, _ = decide(0.9, 0.1, config)
    assert verdict == "inconclusive"
    assert reason == "threshold_not_validated"


def test_configured_threshold_warns_unvalidated(config):
    import dataclasses

    cfg = dataclasses.replace(config, fake_score_threshold=0.7)
    verdict, _, warnings = decide(0.1, 0.9, cfg)
    assert verdict == "likely_fake"
    assert any("not validated" in w for w in warnings)
    assert isinstance(MLConfig(), MLConfig)