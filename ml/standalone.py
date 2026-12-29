"""Offline Phase 06 research command. One local video, no reference or training data."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, cast

import cv2
import numpy as np

from ml.assets import load_labels, sha256_of
from ml.config import MLConfig, REPO_ROOT
from ml.model import ModelSession
from ml.results import AnalysisResult
from ml.sifta_visual import score_one
from ml.sifta_worker import peak_mib
from ml.video import _MP4_FIRST_BOXES, analyze_video

CANDIDATE = Path.home()/".deepfake-detector"/"phase06"/"candidate.json"
CANDIDATE_HASH = "994f2de6f52b3a87f656d1122d125141d6ab1e43cd991859fc85dc932d4996e6"
DG_HASH = "87facafa6ff2752f9e4d463ee22a43c369efa7e247eb627886f2b42c50ee9212"
WORKER = REPO_ROOT/"storage/sifta-env"/("Scripts/python.exe" if os.name=="nt" else "bin/python")


class Stop(Exception):
    """Only machine-readable reason codes are passed to the caller."""
    def __init__(self, reason: str, failed: bool = True):
        super().__init__(reason)
        self.reason = reason
        self.failed = failed


def check_video(path: Path, cfg: MLConfig) -> None:
    if path.suffix.lower() != ".mp4":
        raise Stop("unsupported_video_format")
    if not path.is_file():
        raise Stop("file_not_found")
    if path.stat().st_size > cfg.max_video_bytes:
        raise Stop("video_too_large")
    with path.open("rb") as stream:
        if stream.read(8)[4:] not in _MP4_FIRST_BOXES:
            raise Stop("invalid_mp4")
    cap = cv2.VideoCapture(str(path))
    try:
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not all(math.isfinite(v) and v>0 for v in (fps,n)):
            raise Stop("invalid_video_metadata")
        if n/fps > cfg.max_video_duration_seconds:
            raise Stop("video_too_long")
        if n < 15:
            raise Stop("insufficient_sifta_clips",False)
    finally:
        cap.release()


def candidate(path: Path) -> dict:
    if not path.is_file():
        raise Stop("candidate_missing")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CANDIDATE_HASH:
        raise Stop("candidate_hash_mismatch")
    model = json.loads(data)
    if model.get("visual_kernel_weight") != 4. or model.get("validated") is not False:
        raise Stop("candidate_contract_mismatch")
    return model


class Collector:
    """Retain at most 24 cropped tensors in memory, aligned to successful scores."""
    def __init__(self, session: ModelSession):
        self.session = session
        self.providers = session.providers
        self.inputs: list[np.ndarray] = []

    def predict_scores(self, tensor: np.ndarray) -> list[tuple[float,float]]:
        values = self.session.predict_scores(tensor)
        if tensor.shape != (1,224,224,3) or len(values)!=1:
            raise Stop("detector_contract_mismatch")
        self.inputs.append(tensor.copy())
        return values


def primary(result: AnalysisResult, tensors: list[np.ndarray]) -> list[tuple[np.ndarray,float]]:
    if result.processing_status != "completed":
        raise Stop(result.reason or "video_failed")
    if result.reason != "threshold_not_validated":
        raise Stop(result.reason or "insufficient_coverage",False)
    tracks = [t for t in result.track_summaries if t.is_primary]
    used = [s for s in result.frame_samples if s.fake_score is not None]
    if len(tracks)!=1 or len(used)!=len(tensors) or result.fake_score is None:
        raise Stop("primary_alignment_failed")
    pairs = [(x,float(s.fake_score)) for s,x in zip(used,tensors,strict=True)
             if s.track_id==tracks[0].track_id and s.fake_score is not None]
    if not pairs or len(pairs)!=tracks[0].usable_samples:
        raise Stop("primary_alignment_failed")
    if not math.isclose(float(np.median([v for _,v in pairs])),result.fake_score,abs_tol=1e-9):
        raise Stop("primary_score_mismatch")
    return pairs


def deepfakeguard(path: Path, cfg: MLConfig, result: dict) -> tuple:
    import onnxruntime as ort

    if sha256_of(cfg.model_path)!=DG_HASH:
        raise Stop("deepfakeguard_hash_mismatch")
    load_labels(cfg.labels_path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(cfg.model_path),opts,providers=["CPUExecutionProvider"])
    collector = Collector(ModelSession(session,cfg))
    analysis = analyze_video(path,config=cfg,model_session=cast(ModelSession,collector))
    result.update(quality=analysis.quality, warnings=list(analysis.warnings))
    pairs = primary(analysis,collector.inputs)
    net = cv2.dnn.readNetFromONNX(str(cfg.model_path))
    layer, = [k for k in net.getLayerNames() if "/global_average_pooling2d_1/Mean_Squeeze" in k]
    vecs = []
    for tensor,expected in pairs:
        net.setInput(tensor)
        feat,raw = net.forward([layer,"output_0"])
        if (feat.shape!=(1,1280) or not np.isfinite(feat).all()
                or not abs(1.-float(raw.item())-expected)<=1e-4):
            raise Stop("deepfakeguard_feature_mismatch")
        vecs.append(feat[0].copy())
    values = np.asarray(vecs,dtype=float)
    result["primary_frames"] = len(pairs)
    result["deepfakeguard_score"] = analysis.fake_score
    return analysis.fake_score,values.mean(0),values.std(0)


def sifta_features(path: Path) -> dict:
    if not WORKER.is_file():
        raise Stop("sifta_environment_missing")
    try:
        proc = subprocess.run([str(WORKER),"-m","ml.sifta_worker"], cwd=REPO_ROOT,
                input=json.dumps(str(path)).encode("utf8"), stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, timeout=600, check=True)
        reply = json.loads(proc.stdout)
    except subprocess.TimeoutExpired:
        raise Stop("sifta_timeout") from None
    except (OSError,ValueError,subprocess.CalledProcessError):
        raise Stop("sifta_worker_failed") from None
    if not isinstance(reply,dict):
        raise Stop("sifta_worker_failed")
    if "error" in reply:
        code = reply["error"]
        raise Stop(code if code in ("sifta_load_failed","sifta_device_error","sifta_extraction_failed")
                   else "sifta_worker_failed")
    return reply

def combine(model: dict, dg: tuple, reply: dict) -> dict:
    if reply.get("reason") in ("insufficient_sifta_faces","insufficient_sifta_clips"):
        raise Stop(reply["reason"],False)
    starts = reply.get("starts",[])
    if (reply.get("count")!=4 or len(starts)!=4 or not all(type(i) is int and i>=0 for i in starts)
            or starts!=sorted(set(starts)) or not 0<=reply.get("score",-1)<=1):
        raise Stop("sifta_contract_mismatch")
    score,mean,sd = dg
    out = score_one(model,score,reply["score"],mean,sd,np.asarray(reply["mean"]),np.asarray(reply["sd"]))
    return dict(margin=out["margin"], experimental_label="FAKE" if out["experimental_flag"] else "REAL",
                sifta_score=reply["score"],sifta_clip_starts=starts,reason="threshold_not_validated")


def analyze(path: str | Path) -> dict[str,Any]:
    """Run locally from the main environment. No media or feature arrays in the response."""
    start = time.perf_counter()
    cfg = MLConfig()
    result: dict[str,Any] = dict(processing_status="completed",verdict="inconclusive",validated=False,
        experimental_label=None,margin=None,reason=None,quality=None,warnings=[],device="CPU",
        candidate_sha256=CANDIDATE_HASH, timings_s={}, memory_mib={},
        note="Research only. Margin >= 0 indicates FAKE. Scores are not confidence or proof. "
             "Tracks across detectors may differ. No audio analysis.")
    stage = "input"
    threads = cv2.getNumThreads()
    try:
        video = Path(path).expanduser().resolve()
        check_video(video,cfg)
        original = video.stat()
        model = candidate(CANDIDATE)
        if not WORKER.is_file():
            raise Stop("sifta_environment_missing")
        stage = "deepfakeguard"
        cv2.setNumThreads(4)
        before = time.perf_counter()
        dg = deepfakeguard(video,cfg,result)
        result["timings_s"]["deepfakeguard"] = round(time.perf_counter()-before,3)
        stage = "sifta"
        before = time.perf_counter()
        reply = sifta_features(video)
        result["timings_s"].update(sifta_worker=round(time.perf_counter()-before,3),
                                   sifta_load=reply.get("load_s"),sifta_analysis=reply.get("analysis_s"))
        result["memory_mib"]["sifta_worker_peak"] = reply.get("peak_mib")
        result["sifta_clips"] = reply.get("count")
        if reply.get("multiple"):
            result["warnings"].append("Multiple SIFTA detections. Only the largest face per clip was scored.")
        current = video.stat()
        if (original.st_size,original.st_mtime_ns)!=(current.st_size,current.st_mtime_ns):
            raise Stop("input_changed")
        stage = "fusion"
        result.update(combine(model,dg,reply))
    except Stop as exc:
        result.update(reason=exc.reason,processing_status="failed" if exc.failed else "completed")
    except Exception:
        result.update(reason=stage+"_failed",processing_status="failed")
    finally:
        cv2.setNumThreads(threads)
        result["timings_s"]["total"] = round(time.perf_counter()-start,3)
        result["memory_mib"]["main_peak"] = peak_mib()
    return result


def video_path(value: str) -> Path:
    """Accept a single pasted Explorer path, preserving internal whitespace."""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        value = value[1:-1]
    if not value.strip() or '"' in value or '\n' in value or '\r' in value:
        raise argparse.ArgumentTypeError("Paste one MP4 path with matching quotes or no quotes.")
    return Path(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("video", nargs="?", type=video_path)
    source.add_argument("--from-vscode", action="store_true", help="Read the Phase 06 task input.")
    parser.add_argument("--json",action="store_true",help="Print a machine-readable result.")
    args = parser.parse_args()
    if args.from_vscode:
        try:
            args.video = video_path(os.environ.pop("PHASE06_VIDEO_PATH", ""))
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    if not args.json:
        print("Analysing one video locally on CPU. This may take a minute.",file=sys.stderr,flush=True)
    result = analyze(args.video)
    if args.json:
        print(json.dumps(result,indent=2,allow_nan=False))
    else:
        label = result["experimental_label"]
        print("Experimental prediction:",label or "UNAVAILABLE")
        print("Verdict: inconclusive |",result["reason"])
        if label:
            print(f"Decision margin: {result['margin']:+.4f}")
            print(f"Primary frames: {result['primary_frames']} | SIFTA clips: {result['sifta_clips']}")
        for warning in result["warnings"]:
            print("Warning:",warning)
        for item in (result["quality"] or {}).get("warnings",[]):
            print(f"Quality: {item['message']} ({item['count']})")
        print(result["note"])
        print("Elapsed:",result["timings_s"]["total"],"s | Per-process peaks (MiB):",result["memory_mib"])
    return 1 if result["processing_status"]=="failed" else 0


if __name__=="__main__":
    raise SystemExit(main())