"""Train a research-only three-model stack on verified Group A development scores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ml.evaluate import roc_auc
from ml.single_video_eval import CLIPS, folds, load_scores, metrics, scored_rows, fit
from ml.stacking import EPS, FEATURES, heldout, score_video, train

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "storage/sifta_eval_01"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8-sig"))


def inputs(data: Path) -> tuple:
    paths = [data / s for s in ("group_a/inference_results.csv",
             "genconvit_groupa_01/per_video_scores.csv", "validation_plan_01/group_a_manifest.csv")]
    table = load_scores(paths)
    for gen in ("inswapper", "uniface"):
        if len(table) != 100 or sum(v[0] == gen for v in table.values()) != 50:
            raise ValueError("Unexpected Group A composition")
    plan = read(CACHE / "plan.json")
    if plan["manifest"] != sha(paths[2]) or read(CACHE / "state.json")["stage"] != "complete":
        raise ValueError("Group A provenance mismatch")
    cache = CACHE / "scores.csv"
    rows = scored_rows(cache)
    keys = [(pid, c) for pid in sorted(table) for c in CLIPS]
    if set(rows) != set(keys):
        raise ValueError("Missing or extra SIFTA scores")
    matrix = []
    for pid, c in keys:
        gen, real, fake = table[pid]
        dg, gc, _ = real if c == "original" else fake
        r = rows[pid, c]
        raw = read(CACHE / f"{pid}_{c}.json")
        if (r["generator"] != gen or float(r["dg_half"]) != dg or float(r["gc_argmax"]) != gc
                or raw["score"] != float(r["sifta"]) or not raw["aggregation_ok"]
                or raw["pair_id"] != pid or raw["clip"] != c or raw["generator"] != gen):
            raise ValueError("Cached scores disagree")
        matrix.append([dg, gc, raw["score"]])
    return (table, keys, np.array(matrix), np.array([c == "manipulated" for _, c in keys]),
            {p.name: sha(p) for p in [*paths, cache, CACHE/"plan.json", Path(__file__), ROOT/"ml/stacking.py"]})


def partition(table: dict, keys: list, seed: int) -> list[list[int]]:
    return [[i for i, (pid, _) in enumerate(keys) if pid in group] for group in folds(table, seed)]


def baseline(scores: np.ndarray, y: np.ndarray, groups: list) -> np.ndarray:
    pred = np.zeros(len(y), dtype=bool)
    for ids in groups:
        keep = np.ones(len(y), dtype=bool)
        keep[ids] = False
        threshold = fit(list(zip(scores[keep].tolist(), y[keep].tolist())), "balanced")
        if threshold is not None:
            pred[ids] = scores[ids] >= threshold
    return pred


def summary(y: np.ndarray, scores: np.ndarray, flags: np.ndarray) -> dict:
    result = metrics(list(zip(y.tolist(), flags.tolist())))
    tp, fp, fn = (result[k] for k in ("tp", "fp", "fn"))
    result["f1"] = 2 * tp / (2 * tp + fp + fn)
    result["auc"] = roc_auc(scores.tolist(), y.tolist())
    result["correct"] = int((flags == y).sum())
    return result


def compare(y: np.ndarray, candidate: np.ndarray, other: np.ndarray) -> dict:
    a, b = candidate == y, other == y
    diff = (a.astype(float) - b.astype(float)).reshape(-1, 2).mean(axis=1)
    rng = np.random.default_rng(42)
    resampled = rng.choice(diff, (5000, len(diff))).mean(axis=1)
    return dict(corrected=int((a & ~b).sum()), newly_wrong=int((b & ~a).sum()),
                delta=float(diff.mean()), fixed_prediction_pair_ci95=np.quantile(resampled, [.025,.975]).tolist())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home()/"Deepfake-Evaluation")
    parser.add_argument("--out", type=Path, default=ROOT/"storage/stacking_01")
    args = parser.parse_args()
    table, keys, x, y, hashes = inputs(args.data)
    out = args.out
    if out.exists():
        raise FileExistsError("Keep past results. Choose a new --out folder.")
    scores = {"sifta_balanced": x[:,2], "previous_mean": x[:,:2].mean(axis=1)}
    flags = {}
    runs = []
    for seed in range(42, 62):
        groups = partition(table, keys, seed)
        s = heldout(x, y, groups)
        solo = heldout(x[:,2:], y, groups)
        old = baseline(x[:,2], y, groups)
        runs.append([float(np.mean((s>=.5)==y)), float(np.mean((solo>=.5)==y)), float(np.mean(old==y))])
        if seed == 42:
            fold_id = {i:k for k, group in enumerate(groups) for i in group}
            scores.update(stack=s, sifta_logistic=solo)
            flags.update(stack=s>=.5, sifta_logistic=solo>=.5, sifta_balanced=old,
                         previous_mean=baseline(scores["previous_mean"], y, groups))
    results = {k:summary(y, scores[k], flags[k]) for k in flags}
    if results["sifta_balanced"]["correct"] != 159 or results["previous_mean"]["correct"] != 139:
        raise ValueError("Failed to reproduce earlier baseline policies")
    report = dict(scope="Video Group A development only. GenConViT scores use provisional fake-side convention. No calibrated probabilities.",
        design="Primary seed 42. Five source-pair folds stratified by generator. Standardized clipped log-odds, L2 logistic regression with unit penalty, intercept unpenalized. Fixed 0.5 logistic cutoff. Previous baselines use training-fold balanced thresholds.",
        uncertainty="5000 paired bootstrap draws from fixed held-out predictions. Does not cover refitting or transfer to new datasets.",
        input_hashes=hashes, metrics=results,
        comparison={k:compare(y,flags["stack"],v) for k,v in flags.items() if k!="stack"},
        split_sensitivity_42_61_min_median_max={k:np.quantile(np.array(runs)[:,i],[0,.5,1]).tolist()
            for i,k in enumerate(["stack","sifta_logistic","sifta_balanced"])}, generators={})
    for gen in ("inswapper","uniface"):
        use=np.array([table[p][0]==gen for p,_ in keys])
        report["generators"][gen]={k:summary(y[use],scores[k][use],flags[k][use]) for k in flags}
    params=train(x,y)
    model=dict(format="video-stack-v1", features=list(FEATURES),epsilon=EPS,cutoff=.5,
               params=params.to_dict(),validated=False,trained_on="Group A, 100 pairs",input_hashes=hashes)
    out.mkdir(parents=True)
    for file,obj in (("stack.json",model),("summary.json",report)):
        (out/file).write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")
    saved=read(out/"stack.json")
    restored=[score_video(saved,**dict(zip(FEATURES,row)))["stack_score"] for row in x]
    np.testing.assert_allclose(restored,params.predict(x),rtol=1e-12,atol=1e-12)
    with (out/"heldout.csv").open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["pair_id","clip","generator","fold",*scores,*[k+"_flag" for k in flags]])
        for i,(pid,c) in enumerate(keys):
            writer.writerow([pid,c,table[pid][0],fold_id[i],*[v[i] for v in scores.values()],*[int(v[i]) for v in flags.values()]])
    print(json.dumps({k:v for k,v in report.items() if k not in ("input_hashes","generators")}))
    print("Full A refit, serialized score replay OK",model["params"])


if __name__=="__main__":
    main()