import numpy as np
import pytest

from ml.quality import assess_crop_quality
from ml.results import FrameSample
from ml.tests.test_video import FakeCapture, _frames, _video_file
from ml.video import analyze_video


def _samples(boxes, track=0, skip=None):
    out = []
    for i, box in enumerate(boxes):
        out.append(FrameSample(
            frame_index=i * 30, face_count=1 if box else 0,
            track_id=track if box else None,
            bbox=list(box) if box else None,
            crop_box=list(box) if box else None,
            real_score=0.9 if box else None,
            fake_score=0.1 if box else None,
            skip_reason=None if box else (skip or "no_usable_face"),
        ))
    return out


def _codes(q):
    return {w["code"] for w in q["warnings"]}


def test_stable_full_face_boxes_no_warnings():
    q = assess_crop_quality(_samples([(50, 50, 100, 100)] * 10), 0, 200, 200, 0.18)
    assert q["status"] == "assessed"
    assert q["primary_coverage"] == 1.0
    assert q["warnings"] == []
    assert "does not mean" in q["note"]  # no warnings != verified good


def test_sudden_shrinkage_size_outlier():
    boxes = [(50, 50, 100, 100)] * 9 + [(80, 90, 40, 40)]
    q = assess_crop_quality(_samples(boxes), 0, 200, 200, 0.18)
    assert q["counts"]["size_outliers"] == 1
    assert "primary_size_outliers" in _codes(q)


def test_position_jump():
    boxes = [(20, 50, 80, 80)] * 5 + [(110, 50, 80, 80)] * 5
    q = assess_crop_quality(_samples(boxes), 0, 300, 200, 0.18)
    assert q["counts"]["position_jumps"] >= 1
    assert "primary_position_jumps" in _codes(q)


def test_competing_detections():
    samples = _samples([(50, 50, 100, 100)] * 10)
    q = assess_crop_quality(samples, 0, 200, 200, 0.18,
                            competing_counts={0: 1, 30: 2})
    assert q["counts"]["competing_detections"] == 2
    msg = [w["message"] for w in q["warnings"]
           if w["code"] == "competing_detections_present"][0]
    assert "does not prove multiple people" in msg


def test_low_coverage_and_missing_detections():
    boxes = [(50, 50, 100, 100)] * 5 + [None] * 5
    q = assess_crop_quality(_samples(boxes), 0, 200, 200, 0.18)
    assert q["primary_coverage"] == pytest.approx(0.5)
    assert q["counts"]["missing_detections"] == 5
    assert "low_primary_coverage" in _codes(q)
    assert "face_not_detected_in_some_samples" in _codes(q)


def test_clipped_margins():
    q = assess_crop_quality(_samples([(0, 0, 100, 100)] * 10), 0, 200, 200, 0.18)
    assert q["counts"]["clipped_crop_margins"] == 10
    msg = [w["message"] for w in q["warnings"]
           if w["code"] == "clipped_crop_margins"][0]
    assert "does not by itself prove a partial face" in msg


def test_consistently_off_center_track_is_missed_by_design():
    # Stable size/position at frame edge-of-centre: rules check change,
    # not absolute centring, so this is documented as missed.
    q = assess_crop_quality(_samples([(150, 50, 80, 80)] * 10), 0, 400, 200, 0.18)
    assert q["warnings"] == []


def test_not_assessed_states():
    assert assess_crop_quality([], 0, 200, 200, 0.18)["status"] == "not_assessed"
    q = assess_crop_quality(_samples([(50, 50, 100, 100)]), 0, None, None, 0.18)
    assert q["status"] == "not_assessed"
    assert q["counts"] is None


def test_video_result_quality_backward_compatible(tmp_path, config, fake_session):
    capture = FakeCapture(_frames(300), fps=30.0)
    result = analyze_video(
        _video_file(tmp_path), config=config,
        detector=__import__("ml.tests.conftest", fromlist=["FakeDetector"]).FakeDetector([(50, 50, 100, 100)]),
        model_session=fake_session, capture_factory=lambda p: capture,
    )
    d = result.to_dict()
    assert d["quality"]["status"] == "assessed"
    assert d["quality"]["sampled_frames"] == 10
    assert d["quality"]["primary_scored_frames"] == 10
    assert d["quality"]["warnings"] == []
    # scoring unchanged
    assert result.fake_score == pytest.approx(0.1)
    assert result.verdict == "inconclusive"
