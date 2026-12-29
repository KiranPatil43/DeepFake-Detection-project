"""Offline experimental DeepfakeGuard + SIFTA + GenConViT-ED video detector."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, cast

import cv2
import numpy as np
import onnxruntime as ort

from ml import standalone as base
from ml.config import MLConfig, REPO_ROOT
from ml.face import BBox, HaarFaceDetector, select_largest
from ml.model import ModelSession
from ml.standalone import Stop

CANDIDATE = Path.home()/".deepfake-detector/phase09/candidate.json"
CANDIDATE_HASH = "16ac9339ddf246d75d0cd575757167136178010267fcc1946a3db73e0e7bf5c8"
GENCONVIT = REPO_ROOT/"ml/weights/genconvit_ed_inference.onnx"
GC_HASH = "59605cda6b03322d1c2d892b4ba058d0a004b6c79b886fdbc2f420c897f7b9ae"
MEAN = np.array([.485,.456,.406],dtype=np.float32)
STD = np.array([.229,.224,.225],dtype=np.float32)


def candidate(path: Path) -> dict:
    if not path.is_file():
        raise Stop("candidate_missing")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=CANDIDATE_HASH:
        raise Stop("candidate_hash_mismatch")
    model = json.loads(data)
    if (model["format"]!="three-video-v1" or model["validated"] is not False
            or model["gc_hash"]!=GC_HASH or model["gc_index"]!=0 or model["cutoff"]!=0
            or not model["gc_scale"]>0 or model["dual"]["validated"] is not False):
        raise Stop("candidate_contract_mismatch")
    return model


def session(path: Path, expected: str, stage: str) -> ort.InferenceSession:
    if not path.is_file():
        raise Stop(stage+"_missing")
    if base.sha256_of(path)!=expected:
        raise Stop(stage+"_hash_mismatch")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2 if stage=="genconvit" else 1
    s = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    if s.get_providers()!=["CPUExecutionProvider"]:
        raise Stop(stage+"_device_error")
    return s


def preprocess(rgb: np.ndarray) -> np.ndarray:
    if (rgb.shape!=(1,224,224,3) or rgb.dtype!=np.float32 or not np.isfinite(rgb).all()
            or rgb.min()<0 or rgb.max()>255):
        raise Stop("invalid_primary_crop")
    normalized = (rgb/np.float32(255.) - MEAN)/STD
    return np.ascontiguousarray(normalized.transpose(0,3,1,2))


def gc_scores(crops: list[np.ndarray]) -> tuple[float,float]:
    if not crops:
        raise Stop("no_usable_face_samples",False)
    model = session(GENCONVIT,GC_HASH,"genconvit")
    inputs,outputs = model.get_inputs(),model.get_outputs()
    if (len(inputs)!=1 or len(outputs)!=1 or inputs[0].name!="input" or outputs[0].name!="output"
            or inputs[0].shape[1:]!=[3,224,224] or outputs[0].shape[1:]!=[2]
            or any(a.type!="tensor(float)" for a in (inputs[0],outputs[0]))):
        raise Stop("genconvit_contract_mismatch")
    scores = []
    for face in crops:
        logits, = model.run(["output"],{"input":preprocess(face)})
        if logits.shape!=(1,2) or not np.isfinite(logits).all():
            raise Stop("invalid_genconvit_output")
        scores.append(np.exp(-np.logaddexp(0.,-logits[0].astype(float))))
    a,b = np.mean(scores,axis=0)
    return float(a),float(b)


def gc_bounds(box: BBox, width: int, height: int) -> BBox:
    """Group A rounded the four coordinates, which differs from rounding padding."""
    x,y,w,h = box
    left,top = max(0,round(x-.18*w)),max(0,round(y-.18*h))
    right,bottom = min(width,round(x+w+.18*w)),min(height,round(y+h+.18*h))
    return left,top,right-left,bottom-top


class SharedDetector:
    """One Haar pass. Preserve the exact RGB crop used in the GenConViT study."""
    def __init__(self) -> None:
        self.haar = HaarFaceDetector()
        self.records: list[tuple[BBox | None,np.ndarray | None]] = []

    def detect(self, image_bgr: np.ndarray) -> list[BBox]:
        faces = self.haar.detect(image_bgr)
        box = select_largest(faces)
        tensor = None
        if box is not None:
            h,w = image_bgr.shape[:2]
            x,y,cw,ch = gc_bounds(box,w,h)
            if cw>0 and ch>0:
                rgb = cv2.cvtColor(image_bgr[y:y+ch,x:x+cw],cv2.COLOR_BGR2RGB)
                tensor = cv2.resize(rgb,(224,224),interpolation=cv2.INTER_AREA)[None].astype(np.float32)
        self.records.append((box,tensor))
        return faces

    def selected(self, analysis: base.AnalysisResult) -> list[np.ndarray]:
        track, = [t.track_id for t in analysis.track_summaries if t.is_primary]
        crops = []
        for i,sample in enumerate(analysis.frame_samples):
            if sample.fake_score is None or sample.track_id!=track:
                continue
            if i>=len(self.records):
                raise Stop("genconvit_alignment_failed")
            box,tensor = self.records[i]
            if box is None or list(box)!=sample.bbox or tensor is None:
                raise Stop("genconvit_alignment_failed")
            crops.append(tensor)
        return crops


def primary_features(video: Path, cfg: MLConfig, result: dict) -> tuple[tuple,list[np.ndarray]]:
    base.load_labels(cfg.labels_path)
    collector = base.Collector(ModelSession(session(cfg.model_path,base.DG_HASH,"deepfakeguard"),cfg))
    detector = SharedDetector()
    analysis = base.analyze_video(video,config=cfg,detector=detector,model_session=cast(ModelSession,collector))
    result.update(quality=analysis.quality,warnings=list(analysis.warnings))
    pairs = base.primary(analysis,collector.inputs)
    net = cv2.dnn.readNetFromONNX(str(cfg.model_path))
    layer, = [k for k in net.getLayerNames() if "/global_average_pooling2d_1/Mean_Squeeze" in k]
    vectors = []
    for tensor,score in pairs:
        net.setInput(tensor)
        feat,raw = net.forward([layer,"output_0"])
        if (feat.shape!=(1,1280) or not np.isfinite(feat).all()
                or not abs(1.-float(raw.item())-score)<=1e-4):
            raise Stop("deepfakeguard_feature_mismatch")
        vectors.append(feat[0].copy())
    a = np.asarray(vectors,dtype=float)
    result.update(primary_frames=len(pairs),deepfakeguard_score=analysis.fake_score)
    crops = detector.selected(analysis)
    if len(crops)!=len(pairs):
        raise Stop("genconvit_alignment_failed")
    return (analysis.fake_score,a.mean(0),a.std(0)), crops


def fuse(model: dict, dg: tuple, reply: dict, gc: float) -> dict:
    # Reuse the existing feature validation and projection with the refitted coefficients.
    partial = base.combine(model["dual"],dg,reply)
    if not 0<=gc<=1:
        raise Stop("invalid_genconvit_score")
    p = min(1-1e-6,max(1e-6,gc))
    z = (math.log(p/(1-p))-model["gc_center"])/model["gc_scale"]
    margin = float(partial["margin"]+model["gc_weight"]*z)
    if not math.isfinite(margin):
        raise Stop("invalid_margin")
    return dict(margin=margin,experimental_label="FAKE" if margin>=0 else "REAL",
                reason="threshold_not_validated",sifta_score=partial["sifta_score"])


def analyze(path: str | Path) -> dict[str,Any]:
    start = time.perf_counter()
    threads = cv2.getNumThreads()
    result: dict[str,Any] = dict(processing_status="completed",device="CPU",validated=False,
        verdict="inconclusive",margin=None,experimental_label=None,reason=None,
        quality=None,warnings=[],timings_s={},memory_mib={},candidate_sha256=CANDIDATE_HASH,
        note="Experimental face-swap signal only. Margins are not probabilities. "
             "GenConViT output order is provisional. SIFTA may follow a different face. No audio analysis.")
    stage = "input"
    try:
        cfg = MLConfig()
        video = Path(path).expanduser().resolve()
        base.check_video(video,cfg)
        original = video.stat()
        stage = "candidate"
        model = candidate(CANDIDATE)
        if not base.WORKER.is_file():
            raise Stop("sifta_environment_missing")
        stage = "deepfakeguard"
        cv2.setNumThreads(4)
        t = time.perf_counter()
        dg,crops = primary_features(video,cfg,result)
        timings = result["timings_s"]
        timings[stage] = round(time.perf_counter()-t,3)
        stage = "genconvit"
        t = time.perf_counter()
        gc0,gc1 = gc_scores(crops)
        result.update(gc_score_0=gc0,gc_score_1=gc1,genconvit_frames=len(crops))
        del crops
        timings[stage] = round(time.perf_counter()-t,3)
        stage = "sifta"
        t = time.perf_counter()
        reply = base.sifta_features(video)
        timings[stage] = round(time.perf_counter()-t,3)
        result["memory_mib"]["sifta_worker_peak"] = reply.get("peak_mib")
        result["sifta_clips"] = reply.get("count")
        if reply.get("multiple"):
            result["warnings"].append("SIFTA selected the largest face among multiple detections.")
        current = video.stat()
        if (original.st_size,original.st_mtime_ns)!=(current.st_size,current.st_mtime_ns):
            raise Stop("input_changed")
        stage = "fusion"
        result.update(fuse(model,dg,reply,gc0))
    except Stop as exc:
        result.update(reason=exc.reason,processing_status="failed" if exc.failed else "completed")
    except Exception:
        result.update(reason=stage+"_failed",processing_status="failed")
    finally:
        cv2.setNumThreads(threads)
        result["memory_mib"]["main_peak"] = base.peak_mib()
        result["timings_s"]["total"] = round(time.perf_counter()-start,3)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("video",nargs="?",type=base.video_path)
    source.add_argument("--from-vscode",action="store_true")
    parser.add_argument("--json",action="store_true")
    args = parser.parse_args()
    if args.from_vscode:
        try:
            args.video = base.video_path(os.environ.pop("PHASE09_VIDEO_PATH",""))
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    if not args.json:
        print("Analysing one local MP4 on CPU...",flush=True)
    answer = analyze(args.video)
    if args.json:
        print(json.dumps(answer,indent=2,allow_nan=False))
    else:
        print("Experimental prediction",answer["experimental_label"] or "UNAVAILABLE")
        print("Verdict inconclusive |",answer["reason"])
        if answer["margin"] is not None:
            print(f"Signed margin {answer['margin']:+.4f}")
        for warning in answer["warnings"]:
            print("Warning",warning)
        for warning in (answer["quality"] or {}).get("warnings",[]):
            print("Quality",warning["message"],warning["count"])
        print(answer["note"])
        print("Elapsed seconds",answer["timings_s"])
        print("Per-process peak MiB",answer["memory_mib"])
    return int(answer["processing_status"]=="failed")


if __name__=="__main__":
    raise SystemExit(main())