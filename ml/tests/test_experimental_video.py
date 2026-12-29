import numpy as np
import pytest

from ml.experimental_video import fuse, gc_input, gc_score
from ml.results import AnalysisResult, FrameSample, TrackSummary


def tensor():
    return np.zeros((1, 224, 224, 3), dtype=np.float32)


class Session:
    def __init__(self, values):
        self.values = iter(values)

    def run(self, outputs, inputs):
        assert outputs == ["output"] and inputs["input"].shape == (1, 3, 224, 224)
        return [np.array([[next(self.values), 4.]])]


def test_rgb_normalization_does_not_change_input():
    rgb = tensor()
    rgb[..., 0] = 255
    x = gc_input(rgb)
    assert x.dtype == np.float32 and x.flags.c_contiguous
    np.testing.assert_allclose(x[0, :, 0, 0], [.515/.229, -.456/.224, -.406/.225], rtol=1e-6)
    assert rgb[0, 0, 0, 0] == 255


def test_fusion_preserves_track_and_uses_sigmoid_before_mean():
    base = AnalysisResult("video", reason="threshold_not_validated", fake_score=.25,
        track_summaries=[TrackSummary(3, 2, is_primary=True)], frame_samples=[
            FrameSample(0), FrameSample(1, track_id=3, fake_score=.2),
            FrameSample(2, track_id=5, fake_score=.8),
            FrameSample(3, track_id=3, fake_score=.3)])
    before = base.to_dict()
    result = fuse(base, [tensor() for _ in range(3)], Session([0., 1000.]), .5)
    assert result["combined_score"] == .5 and result["above_experimental_cutoff"]
    assert result["verdict"] == "inconclusive" and not result["validated"]
    assert base.to_dict() == before
    with pytest.raises(ValueError):
        fuse(base, [], Session([]))


@pytest.mark.parametrize("reason", ["ambiguous_tracking", "insufficient_coverage", "no_usable_face_samples"])
def test_no_forced_classification(reason):
    result = fuse(AnalysisResult("video", reason=reason), [], None, .4)
    assert result["combined_score"] is None and result["above_experimental_cutoff"] is None
    assert result["reason"] == reason


def test_rejects_images_and_nonfinite_scores():
    with pytest.raises(ValueError):
        fuse(AnalysisResult("image"), [], None)
    with pytest.raises(ValueError):
        gc_score(Session([float("nan")]), tensor())