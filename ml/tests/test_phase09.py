"""Phase 09 single-video safety and preprocessing contracts. No model downloads."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from ml import phase09 as p


def test_gc_rounds_endpoints() -> None:
    assert p.gc_bounds((686,348,425,425),1920,1080)==(610,272,578,578)
    assert p.gc_bounds((0,0,100,100),110,110)==(0,0,110,110)


def test_rgb_to_genconvit() -> None:
    crop = np.zeros((1,224,224,3),np.float32)
    crop[0,0,0] = [255,128,0]
    output = p.preprocess(crop)
    assert output.shape==(1,3,224,224) and output.flags.c_contiguous and output.dtype==np.float32
    np.testing.assert_allclose(output[0,:,0,0],[(1-.485)/.229,(128/255-.456)/.224,-.406/.225],atol=1e-6)
    assert crop[0,0,0,0]==255
    crop[0,0,0,1] = np.nan
    with pytest.raises(p.Stop,match="invalid_primary_crop"):
        p.preprocess(crop)


def test_gc_order_and_sigmoid_before_mean(monkeypatch: pytest.MonkeyPatch) -> None:
    values = iter([[[0,0]],[[2,-3]],[[np.nan,1]]])
    def node(name: str, shape: list) -> SimpleNamespace:
        return SimpleNamespace(name=name,type="tensor(float)",shape=shape)
    model = SimpleNamespace(get_inputs=lambda:[node("input",[None,3,224,224])],
        get_outputs=lambda:[node("output",[None,2])],run=lambda *_:[np.array(next(values))])
    monkeypatch.setattr(p,"session",lambda *_:model)
    rgb = np.ones((1,224,224,3),np.float32)
    a,b = p.gc_scores([rgb,rgb])
    assert a==pytest.approx((.5+1/(1+np.exp(-2)))/2)
    assert b==pytest.approx((.5+1/(1+np.exp(3)))/2)
    with pytest.raises(p.Stop,match="invalid_genconvit_output"):
        p.gc_scores([rgb])


def test_reject_asset_tampering(tmp_path: Path) -> None:
    f = tmp_path/"wrong"
    f.write_bytes(b"invalid")
    with pytest.raises(p.Stop,match="candidate_hash_mismatch"):
        p.candidate(f)
    with pytest.raises(p.Stop,match="genconvit_hash_mismatch"):
        p.session(f,p.GC_HASH,"genconvit")


def test_no_missing_detector_fallback(monkeypatch: pytest.MonkeyPatch,tmp_path: Path) -> None:
    path = tmp_path/"a file.mp4"
    path.write_bytes(b"test")
    threads = cv2.getNumThreads()
    monkeypatch.setattr(p.base,"check_video",lambda *_:None)
    monkeypatch.setattr(p,"candidate",lambda *_:{})
    monkeypatch.setattr(p.base,"WORKER",path)
    monkeypatch.setattr(p,"primary_features",lambda *_:((),[np.zeros(1)]))
    monkeypatch.setattr(p,"GENCONVIT",tmp_path/"missing.onnx")
    result = p.analyze(path)
    assert result["reason"]=="genconvit_missing" and result["experimental_label"] is None
    assert result["verdict"]=="inconclusive" and result["margin"] is None
    assert cv2.getNumThreads()==threads and str(path) not in json.dumps(result)


@pytest.mark.parametrize("frames,reason",[(10,"insufficient_sifta_clips"),(60,"no_usable_face_samples")])
def test_empty_scenes(tmp_path: Path,frames: int,reason: str) -> None:
    if not (p.CANDIDATE.is_file() and p.MLConfig().model_path.is_file() and p.base.WORKER.is_file()):
        pytest.skip("Requires installed local research assets")
    path = tmp_path/"zero face.mp4"
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),25,(320,240))
    assert writer.isOpened()
    try:
        for _ in range(frames):
            writer.write(np.zeros((240,320,3),np.uint8))
    finally:
        writer.release()
    result = p.analyze(path)
    assert result["reason"]==reason and result["experimental_label"] is None
    assert result["processing_status"]=="completed" and result["verdict"]=="inconclusive"


def test_task_quoted_path(monkeypatch: pytest.MonkeyPatch,capsys: Any) -> None:
    path = Path("Folder With Spaces")/"One File.mp4"
    seen = []
    def inspect(video: Path) -> dict:
        seen.append(video)
        return dict(processing_status="completed",reason="unit_test")
    monkeypatch.setattr(p,"analyze",inspect)
    monkeypatch.setattr(p.sys,"argv",["ml.phase09","--from-vscode","--json"])
    monkeypatch.setenv("PHASE09_VIDEO_PATH",f'"{path}"')
    assert p.main()==0 and seen==[path]
    assert json.loads(capsys.readouterr().out)["reason"]=="unit_test"


def test_no_label_for_missing_sifta() -> None:
    with pytest.raises(p.Stop,match="insufficient_sifta_faces") as error:
        p.fuse({"dual":{}},(),{"reason":"insufficient_sifta_faces"},.75)
    assert not error.value.failed


def test_fusion_boundary_and_invalid_input(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(p.base,"combine",lambda *_:dict(margin=0.,sifta_score=.25))
    model = dict(dual={},gc_center=0.,gc_scale=1.,gc_weight=1.)
    for gc,expected in [(0.,"REAL"),(.5,"FAKE"),(1.,"FAKE")]:
        out = p.fuse(model,(),{},gc)
        assert out["experimental_label"]==expected and np.isfinite(out["margin"])
    with pytest.raises(p.Stop,match="invalid_genconvit_score"):
        p.fuse(model,(),{},float("nan"))


def test_cli_reject_other_media(tmp_path: Path) -> None:
    output = p.analyze(tmp_path/"photo.jpg")
    assert output["reason"]=="unsupported_video_format"
    assert output["processing_status"]=="failed" and output["experimental_label"] is None
    assert output["validated"] is False and output["verdict"]=="inconclusive"