"""Offline Group A experiment. No app imports this module or its thresholds.

All policies take one video's scores. Source pairs are used only to split
development data and calculate metrics. GenConViT label order is provisional.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from ml.evaluate import roc_auc

NAMES = ("deepfakeguard", "genconvit", "equal_mean")
RULES = ("balanced", "max_fpr_05")
CLIPS = ("original", "manipulated")
Table = dict[str, tuple[str, list[float], list[float]]]


def scored_rows(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["pair_id"], row["clip"])
            if key in rows or key[1] not in CLIPS:
                raise ValueError("Duplicate video or invalid clip label")
            rows[key] = row
    return rows


def combine(dg: float, gc: float) -> list[float]:
    if not (0 <= dg <= 1 and 0 <= gc <= 1):
        raise ValueError("Invalid or missing score")
    return [dg, gc, (dg + gc) / 2]


def load_scores(paths: list[Path]) -> Table:
    dg, gc = map(scored_rows, paths[:2])
    table = {}
    sources, photos = set(), set()
    with paths[2].open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            pid, gen = row["pair_id"], row["generator"]
            source, donor = row["source_video_id"].strip(), row["source_photo"].strip()
            if (not source or not donor or source in sources or donor in photos
                    or pid in table or not pid.startswith("groupa_")):
                raise ValueError("Expected unique Group A pairs, sources and donors")
            sources.add(source)
            photos.add(donor)
            scores = []
            for clip in CLIPS:
                key = pid, clip
                if key not in dg or key not in gc:
                    raise ValueError("Missing paired video")
                a, b = dg[key], gc[key]
                if (gen != a["generator"] or gen != b["generator"]
                        or a["sampled"] != b["sampled"]
                        or a["baseline_primary"] != b["primary"]
                        or not 0 < int(b["primary"]) <= int(b["sampled"])
                        or float(a["baseline_fake"]) != float(b["dg_fake"])):
                    raise ValueError("Scores or frame counts are misaligned")
                scores.append(combine(float(a["baseline_fake"]), float(b["gc_fake"])))
            table[pid] = (gen, scores[0], scores[1])
    if not table or len(dg) != 2 * len(table) or dg.keys() != gc.keys():
        raise ValueError("Unexpected or incomplete evaluation rows")
    return table


def folds(data: Table, seed: int) -> list[list[str]]:
    by_generator: dict[str, list[str]] = defaultdict(list)
    for key, (gen, _, _) in sorted(data.items()):
        by_generator[gen].append(key)
    buckets: list[list[str]] = [[] for _ in range(5)]
    rng = random.Random(seed)
    for group in by_generator.values():
        if len(group) < len(buckets):
            raise ValueError("Insufficient pairs for stratification")
        rng.shuffle(group)
        for i, key in enumerate(group):
            buckets[i % len(buckets)].append(key)
    return buckets


def fit(rows: list[tuple[float, bool]], rule: str) -> float | None:
    """Equal class counts. Maximize TP-FP or TP subject to FP cap.

    Classify score >= cutoff. Keep ties together. Prefer fewer FP, then
    higher cutoffs. None denotes flagging nothing, including scores of 1.
    """
    n = sum(y for _, y in rows)
    if not n or len(rows) != 2*n or rule not in RULES:
        raise ValueError("Expected a known rule and complete balanced pairs")
    best, cutoff = (0, 0), None
    tp = fp = 0
    for score, group in itertools.groupby(sorted(rows, reverse=True), lambda r: r[0]):
        for _, positive in group:
            tp += int(positive)
            fp += int(not positive)
        if rule == "max_fpr_05" and fp * 20 > n:
            break
        value = (tp - fp if rule == "balanced" else tp, -fp)
        if value > best:
            best, cutoff = value, score
    return cutoff


def metrics(predictions: list[tuple[bool, bool]]) -> dict[str, Any]:
    tp = sum(y and pred for y, pred in predictions)
    fp = sum(not y and pred for y, pred in predictions)
    p = sum(y for y, _ in predictions)
    n = len(predictions) - p
    return dict(tp=tp, fp=fp, tn=n-fp, fn=p-tp, recall=tp/p, fpr=fp/n,
                precision=tp/(tp+fp) if tp+fp else None,
                balanced_accuracy=(tp/p + (n-fp)/n)/2)


def crossfit(data: Table, model: int, rule: str, seed: int) -> dict[str, Any]:
    thresholds = []
    predictions = []
    for held in folds(data, seed):
        training = [(data[k][j][model], j == 2) for k in sorted(data.keys() - set(held))
                    for j in (1, 2)]
        t = fit(training, rule)
        thresholds.append(t)
        for k in held:
            for j in (1, 2):
                predictions.append((j == 2, t is not None and data[k][j][model] >= t))
    return {**metrics(predictions), "fold_cutoffs": thresholds}


def report(data: Table) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for i, name in enumerate(NAMES):
        rows = [(values[j][i], j == 2) for values in data.values() for j in (1, 2)]
        stats = output[name] = {
            "auc": roc_auc([s for s, _ in rows], [y for _, y in rows]),
            "at_half": metrics([(y, s >= 0.5) for s, y in rows]),
        }
        for rule in RULES:
            primary = crossfit(data, i, rule, 42)
            runs = [primary] + [crossfit(data, i, rule, seed) for seed in range(43, 62)]
            primary["sensitivity_to_split"] = {}
            for field in ("balanced_accuracy", "recall", "fpr"):
                values = [r[field] for r in runs]
                primary["sensitivity_to_split"][field] = [
                    min(values), statistics.median(values), max(values)
                ]
            primary["exploratory_refit_on_A"] = fit(rows, rule)
            stats[rule] = primary
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.evaluation_root / p for p in ("group_a/inference_results.csv",
             "genconvit_groupa_01/per_video_scores.csv", "validation_plan_01/group_a_manifest.csv")]
    data = load_scores(paths)
    if len(data) != 100 or any(sum(row[0] == gen for row in data.values()) != 50
                              for gen in ("inswapper", "uniface")):
        raise ValueError("Expected the complete 50+50 Group A cohort")
    results = report(data)
    summary = {
        "scope": "Group A video development only. GenConViT order provisional. No validated cutoff.",
        "protocol": "5 folds stratified by generator, split by source pair. Primary seed 42. "
                    "Min/median/max over seeds 42-61 measure split sensitivity only, not independent tests. "
                    "5 percent training FPR cap. The equal mean averages raw DG and GC fake scores.",
        "pairs": len(data),
        "input_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "results": results,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()