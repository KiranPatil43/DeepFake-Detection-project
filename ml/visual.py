"""Group A visual-feature study for single-video inference, separate from the API."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ml.stacking import features
from ml.temporal import DIRECTORY
from ml.train_stack import compare, inputs, partition, read, sha, summary

DATA = Path.home() / "Deepfake-Evaluation"
CACHE = DATA / "visual_01"
WORK = DIRECTORY.parent / "visual_01"
MODES = {"base": ("scores",), "visual": ("mean", "sd"), "plus_mean": ("scores", "mean"),
         "plus_sd": ("scores", "sd"), "combined": ("scores", "mean", "sd")}


def blocks(x: np.ndarray, params: dict | None = None) -> tuple[dict, dict]:
    """Fit on training rows only. Each row contains DG, SIFTA, 1280 means and 1280 SDs."""
    if (x.ndim != 2 or x.shape[1] != 2562 or not len(x) or not np.isfinite(x).all()
            or np.any(x[:, 1282:] < 0)):
        raise ValueError("Expected complete finite video features with nonnegative SD")
    logits = features(x[:, :2])
    raw = {"scores": logits, "mean": x[:, 2:1282], "sd": x[:, 1282:]}
    if params is None:
        params = {}
        for name, a in raw.items():
            mu = a.mean(axis=0)
            scale = a.std(axis=0) if name == "scores" else np.sqrt(np.sum((a-mu)**2) / len(a))
            params[name] = (mu.tolist(), np.where(scale < 1e-10, 1., scale).tolist())
    result = {}
    for name, a in raw.items():
        mu, scale = params[name]
        result[name] = (a - mu) / scale
    # Inner product equals (1 + dot(z,z')/2)^2, up to the constant absorbed by bias.
    u, v = result["scores"].T
    result["scores"] = np.column_stack([u, v, u*u/2, u*v/np.sqrt(2.), v*v/2])
    return result, params


def design(b: dict, mode: str) -> np.ndarray:
    keys = MODES[mode]
    denom = np.sqrt(max(1, sum(k != "scores" for k in keys)))
    return np.column_stack([b[k] if k == "scores" else b[k]/denom for k in keys])


def ridge(a: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Dual ridge with unit penalty and unpenalized intercept. Export primal weights only."""
    if y.shape != (len(a),) or set(y) != {0, 1}:
        raise ValueError("Need aligned labels from both classes")
    center = a.mean(0)
    z = a - center
    t = 2.*y-1.
    w = z.T @ np.linalg.solve(z @ z.T + np.eye(len(a)), t-t.mean())
    return w, float(t.mean() - center @ w)


def fit(x: np.ndarray, y: np.ndarray) -> dict:
    b, params = blocks(x)
    w, bias = ridge(design(b, "combined"), y)
    return dict(format="dg-sifta-visual-v1", params=params, weights=w.tolist(), bias=bias,
                features=["dg_median","sifta_mean","dg_pool_mean_1280","dg_pool_sd_1280"],
                trained_on="Group A", validated=False)


def score_one(model: dict, dg: float, sifta: float, mean: np.ndarray, sd: np.ndarray) -> dict:
    """Score one video, without a reference. Do not interpret this margin as confidence."""
    if (model.get("format") != "dg-sifta-visual-v1" or model.get("validated") is not False
            or np.shape(mean) != (1280,) or np.shape(sd) != (1280,)):
        raise ValueError("Unexpected model or visual features")
    b, _ = blocks(np.r_[dg,sifta,mean,sd][None,:], model["params"])
    value = float(design(b,"combined")[0] @ model["weights"] + model["bias"])
    if not np.isfinite(value):
        raise ValueError("Nonfinite margin")
    return dict(margin=value, experimental_flag=value>=0., validated=False, verdict="inconclusive")


def evaluate(x: np.ndarray, y: np.ndarray, buckets: list[list[int]]) -> tuple[np.ndarray, dict]:
    if (len(y) != len(x) or len(x)%2 or len(buckets)<2 or not all(buckets)
            or sorted(i for group in buckets for i in group) != list(range(len(x)))):
        raise ValueError("Invalid fold assignment")
    fold = np.empty(len(x), dtype=int)
    for i, group in enumerate(buckets):
        fold[group] = i
    if not np.array_equal(fold[::2], fold[1::2]):
        raise ValueError("Split source pair")
    scores = {k: np.full(len(x), np.nan) for k in MODES}
    for f in range(len(buckets)):
        train = fold != f
        b, params = blocks(x[train])
        test, _ = blocks(x[~train], params)
        for name in MODES:
            w, bias = ridge(design(b, name), y[train])
            scores[name][~train] = design(test, name) @ w + bias
    if any(not np.isfinite(s).all() for s in scores.values()):
        raise ValueError("Incomplete predictions")
    return fold, scores

def load_group() -> tuple:
    table,keys,base,y,hashes = inputs(DATA)
    meta, state = read(CACHE/"meta.json"), read(CACHE/"state.json")
    if (state["stage"] != "complete" or state["done"] != 200 or state["frames"] != 3304
            or not state["max_error"] <= 1e-4 or meta["manifest"] != hashes["group_a_manifest.csv"]
            or meta["crops"] != sha(DATA/"group_a/comparison.csv")
            or meta["code"] != sha(WORK/"pool.py") or meta["plan"] != sha(WORK/"plan.txt")
            or meta["weights"] != sha(DIRECTORY.parents[1]/"ml/weights/deepfakeguard_v2.onnx")):
        raise ValueError("Incomplete or changed input cache")
    hashes.update({"visual.py": sha(Path(__file__)), "meta.json": sha(CACHE/"meta.json")})
    vectors = []
    for i,(pid,c) in enumerate(keys):
        path = CACHE / f"{pid}_{c}.npz"
        expected = read(DIRECTORY/"dg"/f"{path.stem}.json")
        if pid != keys[i - i%2][0] or bool(y[i]) != bool(i%2):
            raise ValueError("Unexpected pair order")
        with np.load(path, allow_pickle=False) as a:
            if (str(a["key"]) != path.stem or int(a["n"]) != len(expected["values"])
                    or not 0 <= float(a["error"]) <= 1e-4
                    or a["mean"].shape != (1280,) or a["sd"].shape != (1280,)):
                raise ValueError("Visual checkpoint mismatch")
            vectors.append(np.r_[base[i,0],base[i,2],a["mean"],a["sd"]])
        hashes[path.name] = sha(path)
    return table,keys,np.stack(vectors),y,hashes,state


def main() -> None:
    destination = WORK / "results"
    if destination.exists() or (CACHE/"model.json").exists():
        raise FileExistsError("Previous results preserved")
    table, keys, x, y, hashes, state = load_group()
    old = DIRECTORY.parent/"nonlinear_01/results/heldout.csv"
    hashes["prior_predictions"] = sha(old)
    with old.open(encoding="utf-8-sig", newline="") as stream:
        prior = list(csv.DictReader(stream))
    if [(r["pair_id"],r["clip"]) for r in prior] != keys:
        raise ValueError("Earlier video keys changed")
    gens = np.array([table[pid][0] for pid,_ in keys])
    repeats = []
    for seed in range(42,62):
        ids, current = evaluate(x,y,partition(table,keys,seed))
        repeats.append(dict(seed=seed,correct={k:int(((p>=0)==y).sum()) for k,p in current.items()}))
        if seed == 42:
            fold, scores = ids, current
            if fold.tolist() != [int(r["fold"]) for r in prior]:
                raise ValueError("Earlier folds changed")
            np.testing.assert_allclose(scores["base"], [float(r["quadratic_dg_sifta"]) for r in prior],
                                       atol=1e-9,rtol=0)
    groups = {g:np.flatnonzero(gens==g).tolist() for g in ("inswapper","uniface")}
    _, transfer = evaluate(x,y,list(groups.values()))

    def stats(pred: dict, ids: list[int]) -> dict:
        return {k:summary(y[ids],v[ids],v[ids]>=0) for k,v in pred.items()}

    report = dict(scope="Group A video development. No Group B or image validation.",
        primary="combined vs base. Fixed-prediction intervals resample pairs without retraining.",
        replay=state, metrics=stats(scores,list(range(len(y)))),
        generators={g:stats(scores,ids) for g,ids in groups.items()},
        train_other_generator_test_on={g:stats(transfer,ids) for g,ids in groups.items()},
        vs_base={k:compare(y,v>=0,scores["base"]>=0) for k,v in scores.items()},
        accuracy_range={k:np.quantile([r["correct"][k]/len(y) for r in repeats],
                                      [0,.5,1]).tolist() for k in scores})
    model = fit(x,y)
    restored = json.loads(json.dumps(model, allow_nan=False))
    single = [score_one(restored,row[0],row[1],row[2:1282],row[1282:])["margin"] for row in x]
    b,_ = blocks(x)
    np.testing.assert_allclose(single,design(b,"combined")@model["weights"]+model["bias"],
                               rtol=0,atol=1e-9)
    destination.mkdir(exist_ok=False)
    with (destination/"heldout.csv").open("x",encoding="utf8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id","clip","generator","fold",*scores,*["transfer_"+k for k in transfer]])
        for i,(p,c) in enumerate(keys):
            writer.writerow([p,c,gens[i],fold[i],*[v[i] for v in scores.values()],
                             *[v[i] for v in transfer.values()]])
    with (CACHE/"model.json").open("x",encoding="utf8") as f:
        json.dump(model,f,allow_nan=False)
    hashes["model.json"] = sha(CACHE/"model.json")
    for name,value in (("provenance",hashes),("repeats",repeats),("summary",report)):
        (destination/f"{name}.json").write_text(json.dumps(value,allow_nan=False,indent=2),encoding="utf8")
    print(json.dumps(report["metrics"]))
    print(report["vs_base"]["combined"], report["accuracy_range"])


if __name__ == "__main__":
    main()