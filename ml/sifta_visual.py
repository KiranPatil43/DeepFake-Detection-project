"""Offline Group A comparison of pooled X-CLIP and EfficientNet features."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ml import visual
from ml.train_stack import compare, partition, read, sha, summary

WORK = visual.WORK.parent / "sifta_visual_01"
CACHE = visual.DATA / "sifta_visual_01"
MODES = ("prior", "combined", "plus_mean", "plus_sd", "replace")
COLUMNS = ["dg_median", "sifta_mean", "dg_pool_mean_1280", "dg_pool_sd_1280",
           "sifta_pool_mean_512", "sifta_pool_sd_512"]


def blocks(x: np.ndarray, params: dict | None = None) -> tuple[dict, dict]:
    """Training-fold normalization. One row per video, without source information."""
    if (x.ndim != 2 or x.shape[1] != 3586 or not np.isfinite(x).all()
            or np.any(x[:, 3074:] < 0)):
        raise ValueError("Invalid feature vector")
    b, earlier = visual.blocks(x[:, :2562], None if params is None else params["prior"])
    if params is None:
        params = {"prior": earlier}
        for k, values in (("clip_mean",x[:,2562:3074]),("clip_sd",x[:,3074:])):
            center = values.mean(0)
            rms = float(np.sqrt(np.sum((values-center)**2)/len(values)))
            params[k] = (center.tolist(), rms if rms >= 1e-10 else 1.)
    for k, values in (("clip_mean",x[:,2562:3074]),("clip_sd",x[:,3074:])):
        mu, scale = params[k]
        if not np.isfinite(scale) or scale <= 0 or np.shape(mu) != (512,):
            raise ValueError("Invalid clip normalization")
        b[k] = (values-mu)/scale
    return b, params


def design(b: dict, mode: str) -> np.ndarray:
    if mode not in MODES:
        raise ValueError("Unknown comparison")
    old = visual.design(b,"combined")
    if mode == "prior":
        return old
    if mode == "plus_mean":
        return np.column_stack((old,b["clip_mean"]))
    if mode == "plus_sd":
        return np.column_stack((old,b["clip_sd"]))
    extra = np.column_stack((b["clip_mean"],b["clip_sd"]))/np.sqrt(2.)
    return np.column_stack((old if mode=="combined" else b["scores"],extra))


def fit(x: np.ndarray, y: np.ndarray) -> dict:
    b, params = blocks(x)
    w,bias = visual.ridge(design(b,"combined"),y)
    return dict(format="dual-visual-v1",columns=COLUMNS,params=params,weights=w.tolist(),bias=bias,
                trained_on="Group A",validated=False)


def score_one(model: dict, dg: float, sifta: float, dg_mean: np.ndarray, dg_sd: np.ndarray,
              clip_mean: np.ndarray, clip_sd: np.ndarray) -> dict:
    """Single-video margin only. There is no calibrated verdict."""
    vectors = (dg_mean,dg_sd,clip_mean,clip_sd)
    if (model.get("format")!="dual-visual-v1" or model.get("validated") is not False
            or model.get("columns") != COLUMNS or np.shape(model.get("weights")) != (3589,)
            or [np.shape(a) for a in vectors] != [(1280,),(1280,),(512,),(512,)]):
        raise ValueError("Invalid visual model or features")
    row = np.concatenate(([dg,sifta],*vectors)).astype(float)
    b,_ = blocks(row[None,:],model["params"])
    value = float(design(b,"combined")[0]@model["weights"]+model["bias"])
    if not np.isfinite(value):
        raise ValueError("Invalid margin")
    return dict(margin=value, experimental_flag=value>=0., validated=False, verdict="inconclusive")


def evaluate(x: np.ndarray, y: np.ndarray, buckets: list[list[int]]) -> tuple[np.ndarray,dict]:
    if (len(y)!=len(x) or len(y)%2 or len(buckets)<2 or not all(buckets)
            or sorted(i for group in buckets for i in group)!=list(range(len(y)))):
        raise ValueError("Invalid partition")
    fold = np.empty(len(x),dtype=int)
    for i,ids in enumerate(buckets):
        fold[ids] = i
    if not np.array_equal(fold[::2],fold[1::2]):
        raise ValueError("Split source pair")
    scores = {k:np.full(len(x),np.nan) for k in MODES}
    for f in range(len(buckets)):
        keep = fold != f
        train,params = blocks(x[keep])
        test,_ = blocks(x[~keep],params)
        for k in MODES:
            w,bias = visual.ridge(design(train,k),y[keep])
            scores[k][~keep] = design(test,k)@w+bias
    if any(not np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Missing predictions")
    return fold,scores

def load_group() -> tuple:
    table,keys,prior,y,hashes,_ = visual.load_group()
    meta, state = read(CACHE/"meta.json"), read(CACHE/"state.json")
    weights = WORK.parents[1]/"ml/weights/sifta"
    old = visual.WORK/"results"
    prior_hashes = read(old/"provenance.json")
    if (state["stage"]!="complete" or state["done"]!=200 or state["clips"]!=800
            or meta["manifest"]!=hashes["group_a_manifest.csv"] or meta["scores"]!=hashes["scores.csv"]
            or meta["plan"]!=sha(WORK/"plan.txt") or meta["code"]!=sha(WORK/"pool.py")
            or meta["weights"]!=sha(weights/"model.safetensors")
            or meta["handler"]!=sha(weights/"handler.py")
            or sha(old/"heldout.csv") not in (WORK/"plan.txt").read_text()
            or any(prior_hashes.get(k)!=v for k,v in hashes.items())):
        raise ValueError("Incomplete or changed Group A inputs")
    hashes.update({"sifta_visual.py":sha(Path(__file__)), "sv_meta":sha(CACHE/"meta.json"),
                   "visual_predictions":sha(old/"heldout.csv"),"sv_plan":sha(WORK/"plan.txt")})
    extra = []
    for pid,c in keys:
        file = CACHE/f"{pid}_{c}.npz"
        ref = visual.DIRECTORY/"sifta"/f"{file.stem}.json"
        with np.load(file,allow_pickle=False) as a:
            if (str(a["key"])!=file.stem or str(a["reference"])!=sha(ref)
                    or not 0<=float(a["error"])<=1e-5 or not 0<=float(a["clip_error"])<=.000051
                    or a["mean"].shape!=(512,) or a["sd"].shape!=(512,)):
                raise ValueError("Mismatched SIFTA summary")
            extra.append(np.r_[a["mean"],a["sd"]])
        hashes["sifta_"+file.name] = sha(file)
    return table,keys,np.column_stack((prior,np.stack(extra))),y,hashes,state


def main() -> None:
    out = WORK/"results"
    if out.exists() or (CACHE/"model.json").exists():
        raise FileExistsError("Preserving earlier results")
    table,keys,x,y,hashes,state = load_group()
    with (visual.WORK/"results/heldout.csv").open(encoding="utf8",newline="") as f:
        old = list(csv.DictReader(f))
    if keys!=[(r["pair_id"],r["clip"]) for r in old]:
        raise ValueError("Group A key mismatch")
    gens = np.array([table[p][0] for p,_ in keys])
    repeats = []
    for seed in range(42,62):
        ids,pred = evaluate(x,y,partition(table,keys,seed))
        repeats.append(dict(seed=seed,correct={k:int(((v>=0)==y).sum()) for k,v in pred.items()}))
        if seed==42:
            fold,scores = ids,pred
            if fold.tolist()!=[int(r["fold"]) for r in old]:
                raise ValueError("Prior folds changed")
            np.testing.assert_allclose(scores["prior"],[float(r["combined"]) for r in old],atol=1e-9,rtol=0)
    groups = {g:np.flatnonzero(gens==g).tolist() for g in ("inswapper","uniface")}
    _,transfer = evaluate(x,y,list(groups.values()))
    np.testing.assert_allclose(transfer["prior"],[float(r["transfer_combined"]) for r in old],atol=1e-9,rtol=0)

    def stats(predictions: dict, ids: list[int]) -> dict:
        return {k:summary(y[ids],v[ids],v[ids]>=0) for k,v in predictions.items()}

    report = dict(scope="Development video data, Group A only. No Group B or image validation.",
        primary="combined vs prior. Fixed prediction pair bootstrap without retraining.",
        replay=state,metrics=stats(scores,list(range(len(y)))),
        generators={g:stats(scores,ids) for g,ids in groups.items()},
        train_other_generator_test_on={g:stats(transfer,ids) for g,ids in groups.items()},
        vs_prior={k:compare(y,v>=0,scores["prior"]>=0) for k,v in scores.items()},
        accuracy_range={k:np.quantile([r["correct"][k]/len(y) for r in repeats],
                                      [0,.5,1]).tolist() for k in scores})
    model = fit(x,y)
    restored = json.loads(json.dumps(model,allow_nan=False))
    one = [score_one(restored,r[0],r[1],r[2:1282],r[1282:2562],r[2562:3074],r[3074:])["margin"] for r in x]
    b,_ = blocks(x)
    np.testing.assert_allclose(one,design(b,"combined")@model["weights"]+model["bias"],atol=1e-9,rtol=0)
    out.mkdir(exist_ok=False)
    with (out/"heldout.csv").open("x",encoding="utf8",newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id","clip","generator","fold",*scores,*["transfer_"+k for k in transfer]])
        for i,(p,c) in enumerate(keys):
            w.writerow([p,c,gens[i],fold[i],*[v[i] for v in scores.values()],
                        *[v[i] for v in transfer.values()]])
    with (CACHE/"model.json").open("x",encoding="utf8") as f:
        json.dump(model,f,allow_nan=False)
    hashes["sv_model.json"] = sha(CACHE/"model.json")
    for name,obj in (("repeats",repeats),("provenance",hashes),("summary",report)):
        (out/f"{name}.json").write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(report["metrics"]))
    print(report["vs_prior"]["combined"],report["accuracy_range"])


if __name__=="__main__":
    main()