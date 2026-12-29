"""No device, weights or personal media needed for the single-video contract tests."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from ml import standalone as app
from ml.results import AnalysisResult, FrameSample, TrackSummary


@pytest.mark.parametrize("quote", ['"', "'", ""])
def test_vscode_pasted_video(tmp_path: Path, quote: str) -> None:
    path = tmp_path / "Kiran Patil" / "deepFake  test.mp4"
    path.parent.mkdir()
    path.write_bytes(b"invalid mp4")
    proc = subprocess.run([sys.executable, "-m", "ml.standalone", "--from-vscode", "--json"],
                          cwd=app.REPO_ROOT, capture_output=True, text=True,
                          env=dict(os.environ, PHASE06_VIDEO_PATH=f" {quote}{path}{quote} "))
    assert proc.returncode == 1, proc.stderr
    assert json.loads(proc.stdout)["reason"] == "invalid_mp4"


def test_cli_and_task_keep_single_path_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    path = Path("sample videos") / "two  spaces.mp4"
    assert app.video_path(f'"{path}"') == path
    monkeypatch.setenv("PHASE06_VIDEO_PATH",str(path))
    for args in (["--from-vscode",str(path)], ["one.mp4","two.mp4"], [], ['"a.mp4" "b.mp4"']):
        monkeypatch.setattr(sys,"argv",["ml.standalone",*args])
        with pytest.raises(SystemExit) as exc:
            app.main()
        assert exc.value.code == 2


def test_actual_primary_only() -> None:
    samples = [FrameSample(i,fake_score=p,track_id=t) for i,(p,t) in
               enumerate(((.9,1),(None,None),(.2,0),(.4,0)))]
    result = AnalysisResult("video",reason="threshold_not_validated",fake_score=.3,
        frame_samples=samples,track_summaries=[TrackSummary(0,2,.7,.3,True),TrackSummary(1,1,.1,.9)])
    values = [np.array([x]) for x in (1,2,3)]
    assert [float(t.item()) for t,_ in app.primary(result,values)]==[2,3]
    with pytest.raises(app.Stop,match="alignment"):
        app.primary(result,values[1:])
    result.fake_score = .2
    with pytest.raises(app.Stop,match="mismatch"):
        app.primary(result,values)


@pytest.mark.parametrize("reason",["no_usable_face_samples","ambiguous_tracking","insufficient_coverage"])
def test_inconclusive_no_prediction(reason: str) -> None:
    with pytest.raises(app.Stop) as caught:
        app.primary(AnalysisResult("video",reason=reason),[])
    assert caught.value.reason==reason and not caught.value.failed


@pytest.mark.parametrize("suffix,data,reason",[
    (".jpg",b"abc","unsupported_video_format"),(".mp4",None,"file_not_found"),
    (".mp4",b"not an mp4","invalid_mp4"),(".mp4",b"","invalid_mp4")])
def test_bad_file(tmp_path: Path,suffix: str,data: bytes|None,reason: str) -> None:
    p=tmp_path/("private name"+suffix)
    if data is not None:
        p.write_bytes(data)
    out=app.analyze(p)
    assert out["experimental_label"] is None and out["processing_status"]=="failed"
    assert out["reason"]==reason and str(tmp_path) not in str(out)


def test_bad_artifact(tmp_path: Path) -> None:
    file=tmp_path/"m.json"
    with pytest.raises(app.Stop,match="candidate_missing"):
        app.candidate(file)
    file.write_text("{}",encoding="utf8")
    with pytest.raises(app.Stop,match="hash_mismatch"):
        app.candidate(file)


@pytest.mark.parametrize("reply",[
    {"count":3}, {"count":4,"starts":[2,2,3,4],"score":.4},
    {"count":4,"starts":[1,2,3,4],"score":float("nan")}])
def test_no_partial_or_invalid_fusion(reply: dict) -> None:
    with pytest.raises(app.Stop,match="contract_mismatch"):
        app.combine({},(),reply)


def test_worker_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def timeout(*args: object,**kwargs: object) -> None:
        raise subprocess.TimeoutExpired("test",600)
    monkeypatch.setattr(app,"WORKER",Path(__file__))
    monkeypatch.setattr(app.subprocess,"run",timeout)
    with pytest.raises(app.Stop,match="timeout"):
        app.sifta_features(Path("input.mp4"))


def test_missing_sifta_face() -> None:
    with pytest.raises(app.Stop) as caught:
        app.combine({},(),dict(reason="insufficient_sifta_faces",count=3))
    assert not caught.value.failed


def test_offline_response(tmp_path: Path,monkeypatch: pytest.MonkeyPatch) -> None:
    p=tmp_path/"secret.mp4"
    p.write_bytes(b"fixture")
    monkeypatch.setattr(app,"check_video",lambda *a:None)
    monkeypatch.setattr(app,"candidate",lambda *a:{})
    monkeypatch.setattr(app,"WORKER",Path(__file__))
    monkeypatch.setattr(app,"deepfakeguard",lambda *a:(.6,np.zeros(1280),np.zeros(1280)))
    data=dict(starts=[1,2,3,4],score=.8,count=4,mean=[.01]*512,sd=[.02]*512,multiple=1)
    monkeypatch.setattr(app,"sifta_features",lambda *a:data)
    monkeypatch.setattr(app,"score_one",lambda *a:dict(margin=0.,experimental_flag=True))
    out=app.analyze(p)
    assert out["experimental_label"]=="FAKE" and not out["validated"]
    assert out["verdict"]=="inconclusive" and "secret" not in str(out)
    assert "mean" not in out and out["warnings"]
    def change(*args: object) -> dict:
        p.write_bytes(b"changed video")
        return data
    monkeypatch.setattr(app,"sifta_features",change)
    out=app.analyze(p)
    assert out["reason"]=="input_changed" and out["experimental_label"] is None