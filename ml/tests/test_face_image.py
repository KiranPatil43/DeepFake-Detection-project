import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from ml.config import MLConfig
from ml.face import expand_box, preprocess_face, select_largest
from ml.image import analyze_image
from ml.model import ModelSession
from ml.tests.conftest import FakeDetector


def test_expand_box_18_percent_and_edge_clipping():
    # 100x100 box at (50,50): pad 18 each side.
    assert expand_box((50, 50, 100, 100), 0.18, 400, 400) == (32, 32, 136, 136)
    # At the corner, expansion clips to the image.
    assert expand_box((0, 0, 100, 100), 0.18, 400, 400) == (0, 0, 118, 118)
    assert expand_box((350, 350, 50, 50), 0.18, 400, 400) == (341, 341, 59, 59)


def test_select_largest_face():
    assert select_largest([(0, 0, 10, 10), (5, 5, 40, 30)]) == (5, 5, 40, 30)
    assert select_largest([]) is None


def test_preprocess_rgb_nhwc_float32_0_255(config):
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    image[:, :] = (10, 20, 200)  # BGR: blue=10, green=20, red=200
    tensor, crop_box = preprocess_face(image, (50, 50, 100, 100), config)
    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32
    # RGB order after conversion, values preserved in 0-255 (not /255).
    assert tensor[0, 0, 0].tolist() == [200.0, 20.0, 10.0]
    assert tensor.max() > 1.0
    assert crop_box == (32, 32, 136, 136)


def _write_image(tmp_path, name="face.png"):
    path = tmp_path / name
    image = np.full((200, 200, 3), 128, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    return path


def test_image_no_face_inconclusive_null_scores(tmp_path, config, fake_session):
    result = analyze_image(
        _write_image(tmp_path), config=config,
        detector=FakeDetector([]), model_session=fake_session,
    )
    assert result.processing_status == "completed"
    assert result.verdict == "inconclusive"
    assert result.reason == "no_usable_face"
    assert result.real_score is None and result.fake_score is None
    assert result.face_count == 0


def test_image_multiple_faces_largest_and_warning(tmp_path, config, fake_session):
    result = analyze_image(
        _write_image(tmp_path), config=config,
        detector=FakeDetector([(0, 0, 20, 20), (50, 50, 100, 100)]),
        model_session=fake_session,
    )
    assert result.face_count == 2
    assert result.selected_bbox == [50, 50, 100, 100]
    assert result.real_score == pytest.approx(0.9)
    assert result.fake_score == pytest.approx(0.1)
    assert result.verdict == "inconclusive"  # no validated threshold
    assert result.reason == "threshold_not_validated"
    assert any("only the largest" in w for w in result.warnings)


def test_image_invalid_and_missing_files(tmp_path, config, fake_session):
    corrupt = tmp_path / "bad.jpg"
    corrupt.write_bytes(b"not a jpeg")
    result = analyze_image(corrupt, config=config, detector=FakeDetector([]),
                           model_session=fake_session)
    assert result.processing_status == "failed"
    assert result.reason == "image_decode_failed"

    result = analyze_image(tmp_path / "missing.png", config=config)
    assert result.processing_status == "failed"
    assert result.reason == "file_not_found"

    result = analyze_image(tmp_path / "x.gif", config=config)
    assert result.reason == "unsupported_image_format"


def test_image_unicode_filename(
    tmp_path: Path, config: MLConfig, fake_session: ModelSession
) -> None:
    path = tmp_path / "\u0928\u092e\u0942\u0928\u093e.jpg"
    path.write_bytes(_write_image(tmp_path, "sample.jpg").read_bytes())
    result = analyze_image(
        path, config=config, detector=FakeDetector([(50, 50, 100, 100)]),
        model_session=fake_session,
    )
    assert result.processing_status == "completed"
    assert result.reason == "threshold_not_validated"
    assert result.selected_bbox == [50, 50, 100, 100]


def test_bmp_disguised_as_jpeg(tmp_path: Path, config: MLConfig) -> None:
    path = tmp_path / "sample.jpg"
    path.write_bytes(_write_image(tmp_path, "sample.bmp").read_bytes())
    result = analyze_image(path, config=config, detector=FakeDetector([]))
    assert result.processing_status == "failed"
    assert result.reason == "image_decode_failed"
    assert result.real_score is result.fake_score is None


def test_image_missing_weights(tmp_path, fake_session):
    from ml.config import MLConfig

    cfg = MLConfig(model_path=tmp_path / "nope.onnx",
                   labels_path=tmp_path / "labels.json")
    result = analyze_image(_write_image(tmp_path), config=cfg,
                           detector=FakeDetector([(50, 50, 100, 100)]),
                           model_session=fake_session)
    assert result.processing_status == "failed"
    assert result.reason == "model_unavailable"


def test_result_json_no_absolute_paths(tmp_path, config, fake_session):
    result = analyze_image(
        _write_image(tmp_path), config=config,
        detector=FakeDetector([(50, 50, 100, 100)]), model_session=fake_session,
    )
    payload = json.loads(result.to_json())
    assert payload["model"]["sha256"]
    assert str(tmp_path) not in result.to_json()


def test_haar_cascade_bundled_and_loads():
    from ml.face import HaarFaceDetector

    detector = HaarFaceDetector()
    assert detector.cascade_path.is_file()
    assert detector.detect(np.zeros((100, 100, 3), dtype=np.uint8)) == []
