"""CPU-only Group A classifier comparison. Never imported by the live detector."""
from __future__ import annotations

import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from ml.stacking import Stack, features, train
from ml.temporal import DIRECTORY, NAMES, gather
from ml.train_stack import compare, partition, sha, summary

ROOT = DIRECTORY.parent / "nonlinear_01"
SETS = {"dg_sifta": [0, 2], "three": [0, 1, 2],
        "three_clips": [0, 1, 2, 6, 7, 8], "all": list(range(9))}
SPECS = {"stack": ("logistic", "three")}
for group in SETS:
    for kernel in ("quadratic", "rbf"):
        SPECS[f"{kernel}_{group}"] = (kernel, group)
OPTIONS = tuple(SPECS)
SPECS["clip_stack"] = ("logistic", "three_clips")  # descriptive only


def gram(a: np.ndarray, b: np.ndarray, method: str) -> np.ndarray:
    d = a.shape[1]
    if method == "quadratic":
        return (1 + a @ b.T / d) ** 2
    if method == "rbf":
        sq = (a*a).sum(1)[:, None] + (b*b).sum(1) - 2 * (a @ b.T)
        return np.exp(-np.maximum(sq, 0.) / (2*d))
    raise ValueError("Invalid kernel")


def fit_model(x: np.ndarray, y: np.ndarray, name: str) -> dict:
    method, group = SPECS[name]
    cols = SETS[group]
    if y.shape != (len(x),) or set(y) != {0, 1}:
        raise ValueError("Both classes required")
    spec = dict(name=name, columns=[NAMES[i] for i in cols], validated=False,
                format="video-nonlinear-1", trained_on=len(y))
    if method == "logistic":
        return dict(spec, params=train(x[:, cols], y).to_dict())
    data = features(x[:, cols])
    mean, scale = data.mean(axis=0), data.std(axis=0)
    scale[scale < 1e-10] = 1.
    z = (data - mean) / scale
    # Solve for dual coefficients and an unpenalized intercept in one system.
    n = len(z)
    lhs = np.ones((n+1, n+1))
    lhs[-1, -1] = 0.
    lhs[:n, :n] = gram(z, z, method) + np.eye(n)
    solution = np.linalg.solve(lhs, np.r_[2.*y - 1., 0.])
    return dict(spec, mean=mean.tolist(), scale=scale.tolist(), centers=z.tolist(),
                coef=solution[:-1].tolist(), bias=float(solution[-1]))


def margin(model: dict, data: np.ndarray) -> np.ndarray:
    method, group = SPECS[model["name"]]
    if (model.get("format") != "video-nonlinear-1" or model.get("validated") is not False
            or model["columns"] != [NAMES[i] for i in SETS[group]]
            or data.ndim != 2 or data.shape[1] != len(model["columns"])):
        raise ValueError("Incompatible feature contract")
    if method == "logistic":
        values = 2. * Stack(**model["params"]).predict(data) - 1.
    else:
        z = (features(data) - model["mean"]) / model["scale"]
        values = gram(z, np.asarray(model["centers"]), method) @ model["coef"] + model["bias"]
    if values.shape != (len(data),) or not np.isfinite(values).all():
        raise ValueError("Invalid decision margins")
    return values


def score_one(model: dict, row: dict[str, float]) -> dict:
    """One video's selected features only. A margin is not a confidence."""
    v = float(margin(model, np.array([[row[k] for k in model["columns"]]]))[0])
    return dict(margin=v, experimental_flag=v >= 0, validated=False, verdict="inconclusive")


def choose(scores: dict, y: np.ndarray) -> str:
    return max(OPTIONS, key=lambda k: int(np.count_nonzero((scores[k] >= 0) == y)))


def evaluate(x: np.ndarray, y: np.ndarray, buckets: list[list[int]]) -> tuple:
    """Evaluate a selector with four inner folds inside each of five outer folds."""
    n = len(y)
    if (x.shape != (n, len(NAMES)) or n % 2 or len(buckets) != 5 or not all(buckets)
            or sorted(i for b in buckets for i in b) != list(range(n))):
        raise ValueError("Invalid fold assignment")
    fold = np.empty(n, dtype=int)
    for f, b in enumerate(buckets):
        fold[b] = f
    if not np.array_equal(fold[::2], fold[1::2]):
        raise ValueError("Split source pair")
    scores = {k: np.full(n, np.nan) for k in [*SPECS, "nested"]}
    # Holding out folds f and g leaves identical training data in either order.
    inner = [{k: np.full(n, np.nan) for k in OPTIONS} for _ in buckets]
    for f, g in combinations(range(5), 2):
        keep = (fold != f) & (fold != g)
        for k in OPTIONS:
            model = fit_model(x[keep], y[keep], k)
            cols = SETS[SPECS[k][1]]
            for outer, val in ((f, g), (g, f)):
                inner[outer][k][fold == val] = margin(model, x[fold == val][:, cols])
    choices = []
    for f in range(5):
        keep = fold != f
        local = {k: pred[keep] for k, pred in inner[f].items()}
        if not all(np.isfinite(v).all() for v in local.values()):
            raise ValueError("Incomplete inner folds")
        winner = choose(local, y[keep])
        choices.append(winner)
        for k, (_, group) in SPECS.items():
            model = fit_model(x[keep], y[keep], k)
            scores[k][~keep] = margin(model, x[~keep][:, SETS[group]])
        scores["nested"][~keep] = scores[winner][~keep]
    return fold, scores, choices

def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    dest = ROOT / "results"
    if dest.exists():
        raise FileExistsError("Keep the existing results")
    old = DIRECTORY / "results"
    saved = old / "features.csv"
    plan = ROOT / "plan.txt"
    if sha(saved) not in plan.read_text(encoding="utf8"):
        raise ValueError("Feature cache changed")
    table, keys, x, y, hashes, *_ = gather(DIRECTORY)
    hashes["nonlinear.py"] = sha(Path(__file__))
    hashes["nonlinear_plan"] = sha(plan)
    hashes["features.csv"] = sha(saved)
    hashes["temporal_predictions"] = sha(old / "heldout.csv")
    reference = rows(old / "heldout.csv")
    cache = rows(saved)
    for records in (reference, cache):
        if [(r["pair_id"], r["clip"]) for r in records] != keys:
            raise ValueError("Cache misalignment")
    if not np.array_equal(x, np.array([[float(r[k]) for k in NAMES] for r in cache])):
        raise ValueError("Feature reconstruction mismatch")
    if any(keys[i][0] != keys[i+1][0] or y[i] or not y[i+1] for i in range(0, len(y), 2)):
        raise ValueError("Invalid pair order")

    repeats = []
    for seed in range(42, 62):
        ids, predictions, selected = evaluate(x, y, partition(table, keys, seed))
        repeats.append(dict(seed=seed, choices=selected,
                            correct={k: int(((p >= 0) == y).sum()) for k,p in predictions.items()}))
        if seed == 42:
            fold, scores, choices = ids, predictions, selected
    if fold.tolist() != [int(r["fold"]) for r in reference]:
        raise ValueError("Earlier folds changed")
    for k, old_name in [("stack","stack"), ("clip_stack","only_sifta_extras")]:
        np.testing.assert_allclose(scores[k], [2*float(r[old_name])-1 for r in reference],
                                   atol=1e-10, rtol=0)
    def metrics(mask: np.ndarray) -> dict:
        return {k: summary(y[mask], v[mask], v[mask] >= 0) for k,v in scores.items()}

    winner = choose(scores, y)
    model = fit_model(x, y, winner)
    model["provenance"] = hashes
    frozen = json.loads(json.dumps(model, allow_nan=False))
    singles = [score_one(frozen, dict(zip(NAMES, r)))["margin"] for r in x]
    np.testing.assert_allclose(singles, margin(model, x[:, SETS[SPECS[winner][1]]]), atol=1e-10)
    report = dict(scope="Group A research only. GenConViT labels provisional. No image or Group B validation.",
                  primary="nested vs stack. Pooled margins may mix scales. CIs resample fixed predictions by pair.",
                  metrics=metrics(np.ones(len(y),dtype=bool)), choices=choices, refit=winner,
                  selections=Counter(k for r in repeats for k in r["choices"]),
                  generators={g:metrics(np.array([table[p][0]==g for p,_ in keys]))
                              for g in ("inswapper","uniface")},
                  vs_stack={k:compare(y,v>=0,scores["stack"]>=0) for k,v in scores.items()},
                  accuracy_range={k:np.quantile([r["correct"][k]/len(y) for r in repeats],
                                               [0,.5,1]).tolist() for k in scores},
                  provenance=hashes)
    dest.mkdir(exist_ok=False)
    with (dest/"heldout.csv").open("x", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id","clip","generator","fold","choice",*scores])
        for i,(p,c) in enumerate(keys):
            w.writerow([p,c,table[p][0],fold[i],choices[fold[i]],*[v[i] for v in scores.values()]])
    for name, value in (("summary",report),("repeats", repeats),("model",model)):
        (dest/(name+".json")).write_text(json.dumps(value,indent=2,allow_nan=False), encoding="utf8")
    print(json.dumps({k: report[k] for k in ("choices","refit","selections","accuracy_range")}))
    for name, m in report["metrics"].items():
        print(name, m["correct"], m["tp"], m["fp"], m["auc"])
    print(report["vs_stack"]["nested"])


if __name__ == "__main__":
    main()