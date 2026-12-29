import numpy as np
import pytest

from ml.diagnostics import (
    colour_map_array,
    crop_variant_box,
    delta_mass_by_region,
    diverging_colour,
    legend_ticks,
    match_paired_samples,
    paired_ranking_accuracy,
    ranking_summary,
    shared_vmax,
    signed_deltas,
)
from ml.evaluate import compute_metrics, evaluate_manifest
from ml.explain import occlusion_deltas
from ml.face import expand_box
from ml.model import ModelSession
from ml.tests.conftest import FakeRawSession


def test_signed_delta_direction():
    deltas = signed_deltas(0.8, [[0.3, 0.9]])
    assert deltas[0, 0] == pytest.approx(0.5)  # masking reduced fake -> positive
    assert deltas[0, 1] == pytest.approx(-0.1)  # masking increased fake -> negative


def test_occlusion_delta_direction_mock(config):
    # Raw output p(real) falls with brightness, so fake_score = 1-p rises
    # with brightness: masking a bright cell with the crop mean lowers
    # brightness, fake drops, delta must be positive.
    session = ModelSession(
        FakeRawSession(probability=lambda t: 1.0 - float(t.mean()) / 255.0), config
    )
    crop = np.full((70, 70, 3), 60, dtype=np.uint8)
    crop[:10, :10] = 255
    deltas, original_fake = occlusion_deltas(crop, session, config)
    assert deltas.shape == (config.occlusion_grid, config.occlusion_grid)
    assert original_fake == pytest.approx(float(crop.mean()) / 255.0, abs=0.02)
    assert deltas[0, 0] > 0


def test_shared_colour_scale_no_per_map_normalisation():
    vmax = shared_vmax([np.array([[0.1, -0.4]]), np.array([[0.2]])])
    assert vmax == pytest.approx(0.4)
    # Same delta -> same colour in every map; 0 neutral; endpoints red/blue.
    assert diverging_colour(0.0, vmax) == (247, 247, 247)
    assert diverging_colour(vmax, vmax) == (178, 24, 43)
    assert diverging_colour(-vmax, vmax) == (33, 102, 172)
    weak = colour_map_array(np.array([[0.04]]), vmax)[0, 0]
    strong = colour_map_array(np.array([[0.4]]), vmax)[0, 0]
    assert tuple(weak) != tuple(strong)  # weak delta not exaggerated to full red
    assert legend_ticks(0.4) == [-0.4, -0.2, 0.0, 0.2, 0.4]
    with pytest.raises(ValueError):
        diverging_colour(0.1, 0.0)


def test_heatmap_alignment_grid_cells():
    # A single hot cell must colourise at its own grid position only.
    deltas = np.zeros((7, 7))
    deltas[2, 5] = 0.5
    colours = colour_map_array(deltas, 0.5)
    assert tuple(colours[2, 5]) == (178, 24, 43)
    assert tuple(colours[5, 2]) == (247, 247, 247)
    assert colours.shape == (7, 7, 3)


def test_paired_timestamp_matching():
    original = [
        {"frame_index": 14, "timestamp_seconds": 0.466},
        {"frame_index": 41, "timestamp_seconds": 1.365},
        {"frame_index": 69, "timestamp_seconds": 2.298},
    ]
    manipulated = [
        {"frame_index": 41, "timestamp_seconds": 1.367},
        {"frame_index": 14, "timestamp_seconds": 0.467},
        {"frame_index": 200, "timestamp_seconds": 6.6},
    ]
    pairs = match_paired_samples(original, manipulated)
    matched = [p for p in pairs if p["original"] and p["manipulated"]]
    assert len(matched) == 2
    assert {p["original"]["frame_index"] for p in matched} == {14, 41}
    unmatched = [p for p in pairs if not (p["original"] and p["manipulated"])]
    assert len(unmatched) == 2  # disclosed, not dropped or force-matched


def test_crop_variant_matches_production_and_clips():
    box = (159, 434, 409, 409)
    assert crop_variant_box(box, 720, 1280, margin=0.18) == expand_box(
        box, 0.18, 720, 1280
    )
    assert crop_variant_box(box, 720, 1280, margin=0.10)[2] < crop_variant_box(
        box, 720, 1280, margin=0.25
    )[2]
    shifted = crop_variant_box((0, 0, 100, 100), 720, 1280, margin=0.18, dx=-50, dy=-50)
    assert shifted[0] == 0 and shifted[1] == 0  # clipped to frame


def test_ranking_summary_and_paired_accuracy():
    summary = ranking_summary([0.75, 0.70, 0.60], [0.71, 0.80, 0.60])
    assert summary["matched_frames"] == 3
    assert summary["per_frame_manipulated_higher"] == 1
    assert summary["per_frame_ties"] == 1
    assert summary["per_frame_win_rate"] == pytest.approx(0.5)
    result = paired_ranking_accuracy([(0.2, 0.8), (0.9, 0.1), (0.5, 0.5), (None, 0.7)])
    assert result["complete_pairs"] == 3
    assert result["incomplete_pairs"] == 1
    assert result["paired_ranking_accuracy"] == pytest.approx(0.5)


def test_delta_mass_inside_vs_ring():
    deltas = np.zeros((7, 7))
    deltas[3, 3] = 0.7  # centre cell, inside face rect
    deltas[0, 0] = -0.2  # corner cell, margin ring
    mass = delta_mass_by_region(deltas, (0.15, 0.15, 0.85, 0.85))
    assert mass["inside_face_box"]["positive_mass"] == pytest.approx(0.7)
    assert mass["margin_ring"]["negative_mass"] == pytest.approx(0.2)
    assert mass["inside_share_of_positive_mass"] == pytest.approx(1.0)


def test_metrics_fpr_fnr_coverage_timing():
    examples = [
        {"label": "fake", "fake_score": 0.9, "pair_id": "p1",
         "face_detected": True, "inference_seconds": 0.2},
        {"label": "real", "fake_score": 0.8, "pair_id": "p1",
         "face_detected": True, "inference_seconds": 0.3},
        {"label": "fake", "fake_score": 0.1, "pair_id": "p2",
         "face_detected": True, "inference_seconds": 0.1},
        {"label": "real", "fake_score": 0.2, "pair_id": "p2",
         "face_detected": False, "inference_seconds": 0.1},
    ]
    report = compute_metrics(examples, threshold=0.5)
    assert report["false_positive_rate"] == pytest.approx(0.5)
    assert report["false_negative_rate"] == pytest.approx(0.5)
    assert report["face_detection_coverage"] == pytest.approx(0.75)
    assert report["inference_time_seconds"]["total"] == pytest.approx(0.7)
    assert report["paired_ranking"]["paired_ranking_accuracy"] == pytest.approx(0.5)


def test_new_manifest_format_splits_and_leakage(tmp_path, config):
    manifest = tmp_path / "eval.csv"
    manifest.write_text(
        "file_path,label,pair_id,source_id,split\n"
        "a.mp4,real,p1,s1,validation\n"
        "b.mp4,fake,p1,s1,validation\n"
        "c.mp4,real,p2,s2,test\n"
        "d.mp4,fake,p2,s2,test\n",
        encoding="utf-8",
    )
    scores = {"a.mp4": 0.2, "b.mp4": 0.9, "c.mp4": 0.8, "d.mp4": 0.7}
    report = evaluate_manifest(
        manifest, config=config, analyzer=lambda path, cfg: scores[path.name]
    )
    assert report["status"] == "completed"
    assert set(report["per_split"]) == {"validation", "test"}
    assert report["per_split"]["validation"]["paired_ranking"][
        "paired_ranking_accuracy"
    ] == 1.0
    assert report["paired_ranking"]["complete_pairs"] == 2

    leaky = tmp_path / "leaky.csv"
    leaky.write_text(
        "file_path,label,pair_id,source_id,split\n"
        "a.mp4,real,p1,s1,validation\n"
        "b.mp4,fake,p1,s1,test\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="same split"):
        evaluate_manifest(leaky, config=config, analyzer=lambda path, cfg: 0.5)