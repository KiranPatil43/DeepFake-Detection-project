from pathlib import Path

import cv2
import numpy as np
import pytest

from ml.config import MLConfig
from ml.model import ModelSession
from ml.tests.conftest import FakeDetector, FakeRawSession
from ml.video import analyze_video, associate_track, box_iou, sampling_plan


class FakeCapture:
    def __init__(self, frames, fps=30.0, frame_count=None, opened=True):
        self.frames = list(frames)
        self.fps = fps
        self.frame_count = len(frames) if frame_count is None else frame_count
        self._opened = opened
        self.released = False

    def isOpened(self):
        return self._opened

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(self.frame_count)
        return 0.0

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


def _frames(n):
    return [np.full((200, 200, 3), 128, dtype=np.uint8) for _ in range(n)]


def _video_file(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"\x00\x00\x00\x10ftypisom\x00\x00\x00\x00")  # capture injected
    return path


def test_sampling_spread_cap_and_short_clip(config):
    plan = sampling_plan(fps=30.0, frame_count=30 * 120, config=config)
    assert len(plan["target_frame_indices"]) == 24  # cap
    assert plan["target_frame_indices"][0] > 0
    assert plan["target_frame_indices"][-1] > 30 * 100  # spread, not first frames

    short = sampling_plan(fps=30.0, frame_count=45, config=config)  # 1.5s
    assert 1 <= len(short["target_frame_indices"]) <= 2

    invalid = sampling_plan(fps=0.0, frame_count=0, config=config)
    assert invalid["mode"] == "fallback_stride"
    assert invalid["reliable_metadata"] is False


def test_video_full_pipeline_and_cleanup(tmp_path, config, fake_session):
    capture = FakeCapture(_frames(300), fps=30.0)  # 10 seconds
    result = analyze_video(
        _video_file(tmp_path), config=config,
        detector=FakeDetector([(50, 50, 100, 100)]),
        model_session=fake_session,
        capture_factory=lambda p: capture,
    )
    assert capture.released is True
    assert result.processing_status == "completed"
    assert result.coverage["sampled"] == 10
    assert result.coverage["usable"] == 10
    assert result.fake_score == pytest.approx(0.1)
    assert result.ranked_timestamps[0]["fake_score"] == pytest.approx(0.1)
    assert all(s.timestamp_seconds is not None for s in result.frame_samples)


def test_still_image_disguised_as_video(
    tmp_path: Path, config: MLConfig, fake_session: ModelSession
) -> None:
    path = tmp_path / "sample.mp4"
    ok, jpeg = cv2.imencode(".jpg", _frames(1)[0])
    assert ok
    path.write_bytes(jpeg.tobytes())
    result = analyze_video(
        path, config=config, detector=FakeDetector([(50, 50, 100, 100)]),
        model_session=fake_session,
    )
    assert result.processing_status == "failed"
    assert result.reason == "video_open_failed"
    assert result.real_score is result.fake_score is None
    assert result.quality is not None and result.quality["status"] == "not_assessed"


def test_video_no_faces_insufficient(tmp_path, config, fake_session):
    capture = FakeCapture(_frames(300), fps=30.0)
    result = analyze_video(
        _video_file(tmp_path), config=config, detector=FakeDetector([]),
        model_session=fake_session, capture_factory=lambda p: capture,
    )
    assert result.verdict == "inconclusive"
    assert result.reason == "no_usable_face_samples"
    assert result.fake_score is None
    assert result.coverage["skipped"] == result.coverage["sampled"]


def test_video_invalid_metadata_fallback(tmp_path, config, fake_session):
    capture = FakeCapture(_frames(95), fps=0.0, frame_count=0)
    result = analyze_video(
        _video_file(tmp_path), config=config,
        detector=FakeDetector([(50, 50, 100, 100)]),
        model_session=fake_session, capture_factory=lambda p: capture,
    )
    assert capture.released is True
    assert result.coverage["sampled"] == 4  # frames 0, 30, 60, 90
    assert all(s.timestamp_seconds is None for s in result.frame_samples)
    assert all(s.timestamp_estimated for s in result.frame_samples)
    assert any("unreliable" in w for w in result.warnings)


def test_video_decode_failure_and_cleanup(tmp_path, config, fake_session):
    capture = FakeCapture([], fps=30.0, frame_count=300)
    result = analyze_video(
        _video_file(tmp_path), config=config,
        detector=FakeDetector([(50, 50, 100, 100)]),
        model_session=fake_session, capture_factory=lambda p: capture,
    )
    assert capture.released is True
    assert result.processing_status == "failed"
    assert result.reason == "video_decode_failed"


def test_track_separation_and_iou():
    assert box_iou((0, 0, 100, 100), (0, 0, 100, 100)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (100, 100, 10, 10)) == 0.0
    tracks = []
    first = associate_track((50, 50, 100, 100), tracks)
    tracks[first]["last_box"] = (50, 50, 100, 100)
    same = associate_track((55, 52, 100, 100), tracks)
    other = associate_track((500, 400, 80, 80), tracks)
    assert same == first
    assert other != first
    assert len(tracks) == 2


def test_video_median_aggregation(tmp_path, config):
    probabilities = iter([0.9, 0.8, 0.2, 0.9, 0.9])
    session = ModelSession(
        FakeRawSession(probability=lambda tensor: next(probabilities)), config
    )
    capture = FakeCapture(_frames(150), fps=30.0)  # 5 samples
    result = analyze_video(
        _video_file(tmp_path), config=config,
        detector=FakeDetector([(50, 50, 100, 100)]),
        model_session=session, capture_factory=lambda p: capture,
    )
    # fake scores: .1,.2,.8,.1,.1 -> median .1
    assert result.fake_score == pytest.approx(0.1)
    assert result.track_summaries[0].usable_samples == 5
