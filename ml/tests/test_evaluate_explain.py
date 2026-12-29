import dataclasses

import numpy as np
import pytest

from ml.evaluate import aggregate_groups, compute_metrics, evaluate_manifest, roc_auc
from ml.explain import explain_image_face, occlusion_deltas
from ml.model import ModelSession
from ml.tests.conftest import FakeRawSession


def test_roc_auc_and_undefined():
    assert roc_auc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert roc_auc([0.5, 0.5], [True, False]) == 0.5
    assert roc_auc([0.9], [True]) is None


def test_metrics_abstentions_and_denominators():
    examples = [
        {"label": "fake", "fake_score": 0.9},
        {"label": "fake", "fake_score": 0.2},
        {"label": "real", "fake_score": 0.1},
        {"label": "real", "fake_score": None},  # abstention
    ]
    report = compute_metrics(examples, threshold=0.5)
    assert report["confusion_matrix"] == {"tp": 1, "fp": 0, "tn": 1, "fn": 1}
    assert report["abstentions"] == 1
    assert report["accuracy"] == pytest.approx(2 / 3)
    assert report["precision"] == 1.0
    assert report["recall"] == 0.5
    assert report["threshold_validated"] is False


def test_group_aggregation_counts_once():
    rows = [
        {"label": "fake", "group_id": "v1", "fake_score": 0.9},
        {"label": "fake", "group_id": "v1", "fake_score": 0.7},
        {"label": "real", "group_id": None, "fake_score": 0.1},
    ]
    examples = aggregate_groups(rows)
    assert len(examples) == 2
    grouped = [e for e in examples if e.get("group_id") == "v1"][0]
    assert grouped["fake_score"] == pytest.approx(0.8)
    assert grouped["members"] == 2


def test_evaluate_manifest_not_run_and_completed(tmp_path, config):
    missing = evaluate_manifest(tmp_path / "nope.csv", config=config)
    assert missing["status"] == "not_run"

    manifest = tmp_path / "eval.csv"
    manifest.write_text(
        "path,label,group_id\na.jpg,fake,v1\nb.jpg,fake,v1\nc.jpg,real,\n",
        encoding="utf-8",
    )
    scores = {"a.jpg": 0.9, "b.jpg": 0.7, "c.jpg": 0.1}
    report = evaluate_manifest(
        manifest, config=config,
        analyzer=lambda path, cfg: scores[path.name],
    )
    assert report["status"] == "completed"
    assert report["manifest_rows"] == 3
    assert report["examples_total"] == 2  # group v1 counts once
    assert report["roc_auc"] == 1.0


def test_occlusion_delta_direction_and_no_save_by_default(tmp_path, config):
    cfg = dataclasses.replace(config, occlusion_grid=2)
    # Model: fake score rises with mean brightness. Masking a bright cell
    # with the crop mean lowers brightness -> fake drops -> positive delta.
    session = ModelSession(
        FakeRawSession(probability=lambda t: 1.0 - float(t.mean()) / 255.0), cfg
    )
    image = np.full((100, 100, 3), 200, dtype=np.uint8)
    explanation = explain_image_face(image, (10, 10, 80, 80), session, cfg)
    assert explanation["method"] == "occlusion_sensitivity"
    assert explanation["artifacts"] == []  # nothing saved unless requested
    assert len(explanation["deltas"]) == 2

    out = tmp_path / "out"
    explanation = explain_image_face(
        image, (10, 10, 80, 80), session, cfg, output_dir=out
    )
    assert sorted(explanation["artifacts"]) == [
        "face_crop.png", "occlusion_heatmap.png", "occlusion_overlay.png",
    ]
    assert (out / "occlusion_overlay.png").is_file()


def test_occlusion_calls_grid(config):
    cfg = dataclasses.replace(config, occlusion_grid=3)
    raw = FakeRawSession(0.5)
    session = ModelSession(raw, cfg)
    crop = np.full((90, 90, 3), 100, dtype=np.uint8)
    deltas, original_fake = occlusion_deltas(crop, session, cfg)
    assert deltas.shape == (3, 3)
    assert original_fake == pytest.approx(0.5)
    assert raw.calls == 2  # original + one batched masked call