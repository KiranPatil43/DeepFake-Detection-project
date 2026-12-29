"""Offline Group A development experiment for single-video temporal features."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from ml.stacking import EPS, FEATURES, Stack, heldout, train
from ml.train_stack import ROOT, baseline, compare, inputs, partition, read, sha, summary

DIRECTORY = ROOT / "storage" / "temporal_01"
NAMES = list(FEATURES) + [f"{source}_{key}" for source in ("dg", "sifta")
                          for key in ("max", "sd", "mean_abs_step")]
MODELS = {"temporal": list(range(9)), "stack": [0, 1, 2], "sifta_logistic": [2],
          "only_dg_extras": list(range(6)), "only_sifta_extras": [0, 1, 2, 6, 7, 8]}


def describe(series: Sequence[Sequence[float]]) -> list[float]:
    """Variation between successive usable samples, not a per-second rate."""
    a = np.asarray(series, dtype=float)
    if (a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or not np.isfinite(a).all()
            or np.any(a[:, 0] < 0) or np.any(np.diff(a[:, 0]) <= 0)
            or np.any(a[:, 1] < 0) or np.any(a[:, 1] > 1)):
        raise ValueError("Need two or more increasing frame indices and finite scores in [0,1]")
    scores = a[:, 1]
    return [float(scores.max()), float(scores.std()), float(np.abs(np.diff(scores)).mean())]


def video_features(base: Sequence[float], dg: Sequence[Sequence[float]],
                   sifta: Sequence[Sequence[float]]) -> list[float]:
    if len(base) != 3 or not all(0 <= x <= 1 for x in base):
        raise ValueError("Expected three finite detector scores")
    d, s = describe(dg), describe(sifta)
    if abs(float(np.median([p for _, p in dg])) - base[0]) > 1e-5:
        raise ValueError("DeepfakeGuard frames disagree with video score")
    if abs(float(np.mean([p for _, p in sifta])) - base[2]) > .000061:
        raise ValueError("Rounded clip scores disagree with SIFTA video score")
    return [*base, *d, *s]


def score_one(model: dict, base: Sequence[float], dg: Sequence[Sequence[float]],
              sifta: Sequence[Sequence[float]]) -> dict:
    if (model.get("features") != NAMES or model.get("format") != "temporal-v1"
            or model.get("epsilon") != EPS or model.get("cutoff") != .5):
        raise ValueError("Unexpected temporal model contract")
    values = np.array([video_features(base, dg, sifta)])
    p = float(Stack(**model["params"]).predict(values)[0])
    if not 0 <= p <= 1:
        raise ValueError("Invalid output")
    return dict(score=p, experimental_flag=p >= .5, validated=False, verdict="inconclusive")


def gather(folder: Path) -> tuple:
    table, keys, x, y, hashes = inputs(Path.home() / "Deepfake-Evaluation")
    dg, sifta = [], []
    audit = {}
    for name, samples in (("dg", dg), ("sifta", sifta)):
        state = read(folder / f"{name}.json")
        if state["stage"] != "complete" or state["done"] != 200:
            raise ValueError("Incomplete extraction")
        errors = []
        for pid, clip in keys:
            r = read(folder / name / f"{pid}_{clip}.json")
            if (r["pair_id"], r["clip"], r["generator"]) != (pid, clip, table[pid][0]):
                raise ValueError("Misaligned scores")
            samples.append(r["values"])
            errors.append(abs(r["delta"]))
        count = sum(map(len, samples))
        if not max(errors) <= 1e-5 or count != {"dg": 3304, "sifta": 800}[name]:
            raise ValueError(f"Unexpected {name} count or score mismatch: {count}, {max(errors)}")
        audit[name] = dict(max_delta=max(errors), samples=count)
    matrix = np.array([video_features(row, d, s) for row,d,s in zip(x,dg,sifta,strict=True)])
    hashes.update({p.name: sha(p) for p in (folder/"extract.py", folder/"plan.txt", Path(__file__))})
    return table, keys, matrix, y, hashes, audit, dg, sifta


def main() -> None:
    table, keys, x, y, hashes, audit, dg, sifta = gather(DIRECTORY)
    out = DIRECTORY / "results"
    scores, flags = {}, {}
    repeats = {k: [] for k in [*MODELS, "sifta_balanced"]}
    for seed in range(42, 62):
        groups = partition(table, keys, seed)
        current = {k: heldout(x[:, cols], y, groups) for k, cols in MODELS.items()}
        decisions = {k: v >= .5 for k, v in current.items()}
        current["sifta_balanced"] = x[:, 2]
        decisions["sifta_balanced"] = baseline(x[:, 2], y, groups)
        for k, v in decisions.items():
            repeats[k].append(float(np.mean(v == y)))
        if seed == 42:
            scores, flags = current, decisions
            fold_id = {i: f for f, group in enumerate(groups) for i in group}

    prior = DIRECTORY.parent / "stacking_01" / "heldout.csv"
    hashes["prior_heldout.csv"] = sha(prior)
    with prior.open(encoding="utf-8-sig", newline="") as stream:
        old = {(row["pair_id"], row["clip"]): row for row in csv.DictReader(stream)}
    for i, key in enumerate(keys):
        if int(old[key]["fold"]) != fold_id[i]:
            raise ValueError("Original fold assignment changed")
        for k in ("stack", "sifta_logistic", "sifta_balanced"):
            if (abs(scores[k][i] - float(old[key][k])) > 1e-10
                    or int(flags[k][i]) != int(old[key][k+"_flag"])):
                raise ValueError("Could not reproduce earlier results")

    report = dict(scope="Group A development data only. GenConViT orientation remains provisional.",
        protocol="Scores and summaries use clipped log-odds transformation and training-fold standardization. Five source-paired folds stratified by generator, seed 42. Logistic decisions use 0.5. SIFTA balanced uses training-fold cutoffs.",
        interpretation="Steps are absolute changes between sampled observations. Movement, pose, varying faces, and compression may contribute. No identity or continuity guarantee. Intervals resample pairs of fixed predictions, not full retraining.",
        provenance=hashes, replay=audit, metrics={k:summary(y,scores[k],f) for k,f in flags.items()},
        vs={k:compare(y,flags["temporal"],f) for k,f in flags.items() if k!="temporal"},
        accuracy_min_median_max_20={k:np.quantile(v,[0,.5,1]).tolist() for k,v in repeats.items()},
        generators={})
    for g in ("inswapper","uniface"):
        select = np.array([table[pid][0]==g for pid,_ in keys])
        report["generators"][g] = {k:summary(y[select],scores[k][select],v[select]) for k,v in flags.items()}
    refit = train(x,y)
    model = dict(format="temporal-v1",features=NAMES,epsilon=EPS,cutoff=.5,validated=False,
                 trained_on="Group A only",params=refit.to_dict(),provenance=hashes)
    saved = json.loads(json.dumps(model,allow_nan=False))
    restored = [score_one(saved,r[:3],d,s)["score"] for r,d,s in zip(x,dg,sifta,strict=True)]
    np.testing.assert_allclose(restored,refit.predict(x),rtol=1e-12,atol=1e-12)
    out.mkdir(exist_ok=False)
    with (out/"heldout.csv").open("x",encoding="utf8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair_id","clip","generator","fold",*scores,*[k+"_flag" for k in flags]])
        for i,(pid,c) in enumerate(keys):
            writer.writerow([pid,c,table[pid][0],fold_id[i],*[v[i] for v in scores.values()],
                             *[int(v[i]) for v in flags.values()]])
    with (out/"features.csv").open("x",encoding="utf8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair_id","clip",*NAMES])
        for key,row in zip(keys,x,strict=True):
            writer.writerow([*key,*row])
    for name,obj in (("model.json",model),("summary.json",report)):
        (out/name).write_text(json.dumps(obj,allow_nan=False,indent=2),encoding="utf8")
    print(json.dumps(report["metrics"]))


if __name__ == "__main__":
    main()