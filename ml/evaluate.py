"""Lightweight evaluation over a local CSV manifest.

Two manifest formats are supported (backward compatible):

1. Original: ``path,label[,group_id]`` (``source_video_id`` also accepted
   as the group column).
2. Paired/split: ``file_path,label,pair_id,source_id,split`` where label
   is real or fake, pair_id links an original with its manipulated
   counterpart, source_id identifies the source recording, and split is
   e.g. validation or test.

Use only consented or appropriately licensed samples. Rows sharing a
group (group_id, or source_id+label when no group_id is given — for
example frames from one source video) are aggregated to ONE example by
median fake_score before metrics: sampled frames are never counted as
independent video examples. A pair_id or source_id must never span
splits; that is rejected as split leakage. Keep threshold selection on
a validation split, separate from final testing; this module never
auto-tunes a threshold on test data.

For evaluation, fake is the positive class and fake_score drives ROC-AUC.
(This differs from labels_v2.json, where "positive_class_name": "real"
names the sigmoid output class.) Abstentions — samples with no score —
are counted separately and excluded from confusion-matrix denominators.
Exploratory fixed-threshold metrics (default fake_score >= 0.5) are NOT
application verdicts; no operating threshold is validated yet. Paired
ranking accuracy is the fraction of complete pairs where the manipulated
(fake) sample's fake_score exceeds its original (real) counterpart's;
ties count 0.5 and incomplete pairs are excluded and counted.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

from ml.config import MLConfig
from ml.diagnostics import paired_ranking_accuracy


def roc_auc(scores: list[float], is_positive: list[bool]) -> float | None:
    """Mann-Whitney ROC-AUC with tie handling; None when undefined."""
    positives = [s for s, p in zip(scores, is_positive) if p]
    negatives = [s for s, p in zip(scores, is_positive) if not p]
    if not positives or not negatives:
        return None
    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def _paired_ranking(examples: list[dict[str, Any]]) -> dict[str, Any]:
    by_pair: dict[str, dict[str, float | None]] = {}
    for example in examples:
        pair_id = example.get("pair_id")
        if not pair_id:
            continue
        slot = by_pair.setdefault(str(pair_id), {"real": None, "fake": None})
        slot[example["label"]] = example.get("fake_score")
    return paired_ranking_accuracy(
        [(slot["real"], slot["fake"]) for slot in by_pair.values()]
    )


def compute_metrics(
    examples: list[dict[str, Any]], threshold: float = 0.5
) -> dict[str, Any]:
    """Metrics over scored examples; fake is the positive class."""
    scored = [e for e in examples if e.get("fake_score") is not None]
    abstained = len(examples) - len(scored)
    tp = fp = tn = fn = 0
    for example in scored:
        predicted_fake = float(example["fake_score"]) >= threshold
        actual_fake = example["label"] == "fake"
        if predicted_fake and actual_fake:
            tp += 1
        elif predicted_fake:
            fp += 1
        elif actual_fake:
            fn += 1
        else:
            tn += 1
    total = tp + fp + tn + fn

    def ratio(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall)
        else None
    )
    face_flags = [e["face_detected"] for e in examples if e.get("face_detected") is not None]
    face_coverage = (
        sum(1 for flag in face_flags if flag) / len(face_flags)
        if face_flags
        else ratio(len(scored), len(examples))
    )
    inference_times = [
        float(e["inference_seconds"])
        for e in examples
        if e.get("inference_seconds") is not None
    ]
    return {
        "positive_class": "fake",
        "exploratory_threshold_fake_score": threshold,
        "threshold_validated": False,
        "examples_total": len(examples),
        "examples_scored": len(scored),
        "abstentions": abstained,
        "usable_coverage": ratio(len(scored), len(examples)),
        "face_detection_coverage": face_coverage,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "denominators": {
            "accuracy": total,
            "precision": tp + fp,
            "recall": tp + fn,
            "false_positive_rate": fp + tn,
            "false_negative_rate": fn + tp,
            "note": "abstentions excluded from confusion denominators",
        },
        "accuracy": ratio(tp + tn, total),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": ratio(fp, fp + tn),
        "false_negative_rate": ratio(fn, fn + tp),
        "roc_auc": roc_auc(
            [float(e["fake_score"]) for e in scored],
            [e["label"] == "fake" for e in scored],
        ),
        "paired_ranking": _paired_ranking(examples),
        "inference_time_seconds": {
            "total": sum(inference_times) if inference_times else None,
            "mean_per_example": (
                statistics.fmean(inference_times) if inference_times else None
            ),
            "per_example": inference_times,
        },
    }


def aggregate_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse grouped rows into one example each (median fake_score).

    Group key is group_id when present, otherwise source_id+label (so
    frames of one video count once, while an original and its manipulated
    counterpart sharing a source_id remain separate examples). Rows with
    neither stay individual. Pair/source/split metadata is preserved;
    a group spanning splits or labels is rejected.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    examples: list[dict[str, Any]] = []
    for row in rows:
        group = row.get("group_id")
        if not group and row.get("source_id"):
            group = f"{row['source_id']}:{row['label']}"
        if group:
            grouped.setdefault(str(group), []).append(row)
        else:
            examples.append(row)
    for group, members in grouped.items():
        labels = {m["label"] for m in members}
        if len(labels) != 1:
            raise ValueError(f"group {group} has mixed labels: {sorted(labels)}")
        splits = {m.get("split") for m in members if m.get("split")}
        if len(splits) > 1:
            raise ValueError(f"group {group} spans splits {sorted(splits)}: split leakage")
        scores = [m["fake_score"] for m in members if m.get("fake_score") is not None]
        times = [
            float(m["inference_seconds"])
            for m in members
            if m.get("inference_seconds") is not None
        ]
        face_flags = [m["face_detected"] for m in members if m.get("face_detected") is not None]
        examples.append(
            {
                "label": members[0]["label"],
                "group_id": members[0].get("group_id") or group,
                "pair_id": members[0].get("pair_id"),
                "source_id": members[0].get("source_id"),
                "split": members[0].get("split"),
                "members": len(members),
                "fake_score": statistics.median(scores) if scores else None,
                "face_detected": any(face_flags) if face_flags else None,
                "inference_seconds": sum(times) if times else None,
            }
        )
    return examples


def _check_split_leakage(rows: list[dict[str, Any]]) -> None:
    for key in ("pair_id", "source_id"):
        splits_by_value: dict[str, set[str]] = {}
        for row in rows:
            value, split = row.get(key), row.get("split")
            if value and split:
                splits_by_value.setdefault(str(value), set()).add(str(split))
        for value, splits in splits_by_value.items():
            if len(splits) > 1:
                raise ValueError(
                    f"{key} {value} spans splits {sorted(splits)}: related "
                    "original/manipulated samples must stay in the same split"
                )


def _default_analyzer(path: Path, config: MLConfig) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png"}:
        from ml.image import analyze_image

        result = analyze_image(path, config=config)
        return {
            "fake_score": result.fake_score,
            "face_detected": bool(result.face_count),
        }
    if suffix == ".mp4":
        from ml.video import analyze_video

        result = analyze_video(path, config=config)
        usable = (result.coverage or {}).get("usable", 0)
        return {"fake_score": result.fake_score, "face_detected": bool(usable)}
    return {"fake_score": None, "face_detected": None}


def evaluate_manifest(
    manifest_path: str | Path,
    config: MLConfig | None = None,
    threshold: float = 0.5,
    analyzer: Callable[[Path, MLConfig], Any] | None = None,
) -> dict[str, Any]:
    config = config or MLConfig()
    manifest = Path(manifest_path)
    started = time.perf_counter()
    if not manifest.is_file():
        return {
            "status": "not_run",
            "reason": "manifest_not_found",
            "note": "Provide a local CSV manifest; see "
            "ml/evaluation_manifest.example.csv. No dataset is downloaded.",
        }
    rows: list[dict[str, Any]] = []
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        path_column = "file_path" if "file_path" in fields else "path"
        if reader.fieldnames is None or path_column not in fields or "label" not in fields:
            raise ValueError(
                "manifest needs path,label or file_path,label,pair_id,source_id,split columns"
            )
        for line in reader:
            label = (line.get("label") or "").strip().lower()
            if label not in {"real", "fake"}:
                raise ValueError(f"label must be real or fake, got {label!r}")
            media = Path((line.get(path_column) or "").strip())
            if not media.is_absolute():
                media = manifest.parent / media
            item_started = time.perf_counter()
            outcome = (analyzer or _default_analyzer)(media, config)
            elapsed = time.perf_counter() - item_started
            if isinstance(outcome, dict):
                score = outcome.get("fake_score")
                face_detected = outcome.get("face_detected")
                inference_seconds = outcome.get("inference_seconds", elapsed)
            else:  # backward-compatible analyzer returning a bare score
                score, face_detected, inference_seconds = outcome, None, elapsed
            rows.append(
                {
                    "label": label,
                    "group_id": (line.get("group_id") or line.get("source_video_id") or "").strip() or None,
                    "pair_id": (line.get("pair_id") or "").strip() or None,
                    "source_id": (line.get("source_id") or "").strip() or None,
                    "split": (line.get("split") or "").strip().lower() or None,
                    "fake_score": score,
                    "face_detected": face_detected,
                    "inference_seconds": inference_seconds,
                }
            )
    if not rows:
        return {
            "status": "not_run",
            "reason": "manifest_empty",
            "note": "Add consented/licensed labeled samples; evaluation was not run.",
        }
    _check_split_leakage(rows)
    examples = aggregate_groups(rows)
    report = compute_metrics(examples, threshold=threshold)
    splits = sorted({e["split"] for e in examples if e.get("split")})
    if splits:
        report["per_split"] = {
            split: compute_metrics(
                [e for e in examples if e.get("split") == split], threshold=threshold
            )
            for split in splits
        }
    report.update(
        {
            "status": "completed",
            "manifest_rows": len(rows),
            "runtime_seconds": time.perf_counter() - started,
            "test_conditions": "CPU, local media, fake_score from Part 02 engine",
            "warnings": [
                "Exploratory threshold metrics are not application verdicts.",
                "Select any operating threshold on a validation split only, "
                "separate from final testing; never tune on the test split.",
                "Do not reuse the model author's reported accuracy as this "
                "project's result.",
                "A single pair cannot support a generalisation accuracy claim.",
            ],
        }
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate on a local CSV manifest")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = evaluate_manifest(args.manifest, threshold=args.threshold)
    print(json.dumps(report, indent=2))
    return 0 if report.get("status") == "completed" else 2


if __name__ == "__main__":
    sys.exit(main())
