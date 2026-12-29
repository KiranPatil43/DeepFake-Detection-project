"""Group A error audit. No access to app or held-back media."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

from ml import sifta_visual as sv
from ml.single_video_eval import fit as cutoff
from ml.train_stack import compare, partition, read, sha, summary

ROOT = sv.WORK.parent / "error_analysis_01"
WEIGHTS = (1.,4.,.25)


def rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def key(r: dict) -> tuple[str,str]:
    return r["pair_id"],r["clip"]


def buckets(groups: list[list[int]], n: int) -> np.ndarray:
    if (n%2 or len(groups)<2 or not all(groups)
            or sorted(i for g in groups for i in g)!=list(range(n))):
        raise ValueError("Invalid partition")
    fold = np.empty(n,dtype=int)
    for i,indices in enumerate(groups):
        fold[indices] = i
    if np.any(fold[::2]!=fold[1::2]):
        raise ValueError("Source leakage")
    return fold


def predict(x: np.ndarray,y: np.ndarray,train: np.ndarray,test: np.ndarray) -> np.ndarray:
    """Equivalent to the two-detector ridge design, with adjustable visual weight."""
    if np.any(train & test) or not test.any() or set(y[train])!={False,True}:
        raise ValueError("Invalid train or evaluation mask")
    a,params = sv.blocks(x[train])
    b,_ = sv.blocks(x[test],params)
    data = np.vstack((sv.design(a,"combined"),sv.design(b,"combined")))
    n = int(train.sum())
    score = data[:,:5] @ data[:n,:5].T
    visual = data[:,5:] @ data[:n,5:].T
    result = []
    for weight in WEIGHTS:
        gram = score + weight*visual
        lhs = np.ones((n+1,n+1))
        lhs[:n,:n] = gram[:n]+np.eye(n)
        lhs[-1,-1] = 0.
        beta = np.linalg.solve(lhs,np.r_[2.*y[train]-1.,0.])
        result.append(gram[n:]@beta[:-1]+beta[-1])
    out = np.column_stack(result)
    if not np.isfinite(out).all():
        raise ValueError("Invalid prediction")
    return out


def choose(pred: np.ndarray,y: np.ndarray) -> tuple[int,float|None]:
    """Tie order is the original model, stronger visual weight, weaker visual weight."""
    if not np.isfinite(pred).all() or pred.shape!=(len(y),len(WEIGHTS)):
        raise ValueError("Invalid inner predictions")
    flags = pred>=0
    best = max(range(len(WEIGHTS)),key=lambda i: (
        int(np.sum(flags[:,i]==y)), -int(np.sum(flags[:,i]&~y))))
    return best,cutoff(list(zip(pred[:,0].tolist(),y.tolist())),"balanced")


def evaluate(x: np.ndarray,y: np.ndarray,fold: np.ndarray,outer: np.ndarray|None=None) -> tuple:
    if outer is None:
        outer = fold
    if (len(x)!=len(y) or y.dtype!=bool or fold.shape!=y.shape or outer.shape!=y.shape
            or len(y)%2 or np.any(fold[::2]!=fold[1::2]) or np.any(outer[::2]!=outer[1::2])):
        raise ValueError("Invalid source pairing")
    margins = np.full((len(x),2),np.nan)
    shifted = np.zeros(len(y),dtype=bool)
    choices = {}
    for g in np.unique(outer):
        keep = outer!=g
        inner = np.full((len(x),len(WEIGHTS)),np.nan)
        for f in np.unique(fold[keep]):
            val = keep & (fold==f)
            inner[val] = predict(x,y,keep & ~val,val)
        best,t = choose(inner[keep],y[keep])
        v = predict(x,y,keep,~keep)
        margins[~keep] = v[:,[0,best]]
        shifted[~keep] = v[:,0]>=t if t is not None else False
        choices[str(g)] = dict(weight=WEIGHTS[best],threshold=t)
    if not np.isfinite(margins).all():
        raise ValueError("Missing decisions")
    return margins,dict(prior=margins[:,0]>=0,weighted=margins[:,1]>=0,threshold=shifted),choices


def review_map(comparison: list[dict],review: list[dict]) -> dict:
    active = {(*key(r),int(r["frame_index"]),tuple(json.loads(r["baseline_box"])))
              for r in comparison if r["baseline_category"]=="primary"}
    result = defaultdict(list)
    seen = set()
    for r in review:
        k = (*key(r),int(r["frame_index"]),tuple(json.loads(r["box"])))
        if k in seen:
            raise ValueError("Duplicate review")
        seen.add(k)
        if k in active:
            result[key(r)].append(r["label"])
    return result


def detector_flags(v: np.ndarray,y: np.ndarray,fold: np.ndarray) -> np.ndarray:
    flags = np.zeros(len(y),dtype=bool)
    for f in np.unique(fold):
        keep = fold!=f
        t = cutoff(list(zip(v[keep].tolist(),y[keep].tolist())),"balanced")
        if t is not None:
            flags[~keep] = v[~keep]>=t
    return flags

def audit(keys: list, x: np.ndarray, y: np.ndarray, fold: np.ndarray, old: list[dict],
          margins: np.ndarray, flags: dict, choices: dict, cross: dict) -> list[dict]:
    folder = sv.visual.DATA/"group_a"
    reviews = review_map(rows(folder/"comparison.csv"),rows(folder/"review_reconciliation.csv"))
    if Counter(a for scores in reviews.values() for a in scores)!=dict(full_face=100,partial_face=4,no_face=2):
        raise ValueError("Human labels do not match scored boxes")
    counts = {key(r):r for r in rows(folder/"inference_results.csv")}
    sifta = {key(r):r for r in rows(ROOT.parent/"sifta_eval_01/scores.csv")}
    d,s = [detector_flags(x[:,i],y,fold) for i in (0,1)]
    records = []
    for i,(pid,c) in enumerate(keys):
        k = pid,c
        q = read(ROOT/"quality"/f"{pid}_{c}.json")
        if key(q)!=k or q["generator"]!=old[i]["generator"] or q["primary"]!=int(counts[k]["baseline_primary"]):
            raise ValueError("Mismatched crop measurements")
        series = {}
        for j,source in enumerate(("dg","sifta")):
            raw = read(ROOT.parent/"temporal_01"/source/f"{pid}_{c}.json")
            vals = np.array([v for _,v in raw["values"]])
            expected = np.median(vals) if not j else np.mean(vals)
            if (key(raw)!=k or len(vals)!=(4 if j else q["primary"])
                    or abs(expected-x[i,j])>(.000051 if j else 1e-5)):
                raise ValueError("Temporal scores changed")
            series.update({source+"_peak_gap":float(vals.max()-x[i,j]),source+"_sd":float(vals.std()),
                           source+"_step":float(np.abs(np.diff(vals)).mean())})
        labels = reviews[k]
        coverage = q["primary"]/int(counts[k]["sampled"])
        outcome = ("TP" if y[i] else "FP") if flags["prior"][i] else ("FN" if y[i] else "TN")
        records.append(dict(**q,fold=int(fold[i]),outcome=outcome,wrong=outcome in ("FN","FP"),
            margin=float(margins[i,0]),abs_margin=abs(float(margins[i,0])),
            weighted_margin=float(margins[i,1]),**choices[str(fold[i])],
            weighted_flag=bool(flags["weighted"][i]),threshold_flag=bool(flags["threshold"][i]),
            other_generator_wrong=bool(cross["prior"][i]!=y[i]),
            dg_score=float(x[i,0]),sifta_score=float(x[i,1]),dg_flag=bool(d[i]),sifta_flag=bool(s[i]),
            disagree=bool(d[i]!=s[i]),both_wrong=bool(d[i]!=y[i] and s[i]!=y[i]),
            **series,coverage=coverage,low_coverage=coverage<.8,
            edge=q["edge_samples"]>0,unstable=(q["jumps"]+q["size_outliers"])>0,
            multi_track=int(sifta[k]["faces"])>1,reviewed=len(labels),
            reviewed_bad=labels.count("partial_face")+labels.count("no_face"),
            within_01=abs(margins[i,0])<=.1))
    return records


def describe(records: list[dict]) -> dict:
    result = {}
    for name in ("FN","TP","FP","TN","errors","controls"):
        group = [r for r in records if (r["wrong"] if name=="errors" else
                  not r["wrong"] if name=="controls" else r["outcome"]==name)]
        result[name] = dict(n=len(group),
            generators=dict(Counter(r["generator"] for r in group)),
            both_right=sum(not r["disagree"] and not r["both_wrong"] for r in group),
            dg_only_right=sum(r["disagree"] and r["dg_flag"]==(r["clip"]=="manipulated") for r in group),
            sifta_only_right=sum(r["disagree"] and r["sifta_flag"]==(r["clip"]=="manipulated") for r in group),
            **{k:sum(int(r[k]) for r in group) for k in ("disagree","both_wrong","low_coverage",
                "edge","unstable","multi_track","reviewed","reviewed_bad","within_01","other_generator_wrong")},
            medians={k:float(median(r[k] for r in group)) for k in ("abs_margin","bpp","luma",
                "sharpness","width","height","face_width","coverage","dg_peak_gap","dg_sd","dg_step",
                "sifta_peak_gap","sifta_sd","sifta_step")})
    return result


def metrics(y: np.ndarray, m: np.ndarray, f: dict) -> dict:
    return {name:summary(y,m[:,int(name=="weighted")],v) for name,v in f.items()}


def save_csv(path: Path, records: list[dict]) -> None:
    with path.open("x",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def main() -> None:
    dest = ROOT/"results"
    if dest.exists():
        raise FileExistsError("Earlier audit preserved")
    state = read(ROOT/"state.json")
    held = sv.WORK/"results/heldout.csv"
    if state["stage"]!="complete" or state["done"]!=200 or sha(held) not in (ROOT/"plan.txt").read_text():
        raise ValueError("Incomplete quality audit or prediction change")
    old = rows(held)
    table,keys,x,y,hashes,_ = sv.load_group()
    provenance = read(sv.WORK/"results/provenance.json")
    if [key(r) for r in old]!=keys or any(provenance.get(k)!=v for k,v in hashes.items()):
        raise ValueError("Source alignment problem")
    repeats = []
    for seed in range(42,62):
        fold = buckets(partition(table,keys,seed),len(x))
        margins,flags,choices = evaluate(x,y,fold)
        repeats.append(dict(seed=seed,choices=choices,
                            correct={k:int((v==y).sum()) for k,v in flags.items()}))
        if seed!=42:
            continue
        if fold.tolist()!=[int(r["fold"]) for r in old]:
            raise ValueError("Prior fold mismatch")
        np.testing.assert_allclose(margins[:,0],[float(r["combined"]) for r in old],atol=1e-9,rtol=0)
        gen = np.array([r["generator"] for r in old])
        cm,cf,cc = evaluate(x,y,fold,gen)
        np.testing.assert_allclose(cm[:,0],[float(r["transfer_combined"]) for r in old],atol=1e-9,rtol=0)
        records = audit(keys,x,y,fold,old,margins,flags,choices,cf)
        if Counter(r["outcome"] for r in records)!=dict(TP=86,FP=12,TN=88,FN=14):
            raise ValueError("Baseline counts changed")
        tests = {}
        for name in np.unique(gen):
            mask = gen==name
            tests[str(name)] = metrics(y[mask],cm[mask],{k:v[mask] for k,v in cf.items()})
        for i,r in enumerate(records):
            r.update(transfer_prior=float(cm[i,0]),transfer_weighted=float(cm[i,1]),
                     transfer_threshold_flag=bool(cf["threshold"][i]))
        report = dict(scope="Group A video development. Group B untouched. Associations are descriptive.",
            performance=metrics(y,margins,flags),folds=choices,by_outcome=describe(records),
            vs_prior={k:compare(y,v,flags["prior"]) for k,v in flags.items() if k!="prior"},
            transfer=tests,transfer_choices=cc,
            files={p.name:sha(p) for p in (held, ROOT/"plan.txt",ROOT/"quality.py",Path(__file__),
                   sv.visual.DATA/"group_a/review_reconciliation.csv",sv.visual.DATA/"group_a/comparison.csv")})
    report["range_correct"] = {k:np.quantile([r["correct"][k] for r in repeats],
                                            [0,.5,1]).tolist() for k in flags}
    report["change_counts"] = {k:dict(Counter(int(np.sign(r["correct"][k]-r["correct"]["prior"]))
                                             for r in repeats)) for k in ("weighted","threshold")}
    errors = sorted((r for r in records if r["wrong"]),key=lambda r:-r["abs_margin"])
    dest.mkdir(exist_ok=False)
    save_csv(dest/"per_video.csv",records)
    save_csv(dest/"errors.csv",errors)
    for k,v in (("summary",report),("repeats",repeats)):
        (dest/(k+".json")).write_text(json.dumps(v,indent=2,allow_nan=False),encoding="utf8")
    print(report["performance"],report["change_counts"])


if __name__=="__main__":
    main()