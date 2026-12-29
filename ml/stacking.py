"""Small, offline logistic stack for video scores only. No live API imports."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import numpy as np

FEATURES = ("deepfakeguard", "genconvit", "sifta")
EPS = 1e-5


def features(scores: np.ndarray) -> np.ndarray:
    """Use bounded log odds to retain resolution near zero and one."""
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Expected a complete matrix of finite scores from zero to one")
    x = np.clip(x, EPS, 1 - EPS)
    return np.log(x) - np.log1p(-x)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0., -z))


@dataclass(frozen=True)
class Stack:
    mean: list[float]
    scale: list[float]
    weight: list[float]
    intercept: float

    def predict(self, scores: np.ndarray) -> np.ndarray:
        x = features(scores)
        if x.shape[1] != len(self.weight):
            raise ValueError("Missing or extra detector scores")
        return sigmoid(((x - self.mean) / self.scale) @ self.weight + self.intercept)

    def to_dict(self) -> dict:
        return asdict(self)


def train(scores: np.ndarray, targets: np.ndarray) -> Stack:
    """Newton solve for summed logistic loss + 0.5 * ||w||^2, unpenalized bias."""
    x = features(scores)
    y = np.asarray(targets, dtype=np.float64)
    if y.shape != (len(x),) or set(y) != {0., 1.}:
        raise ValueError("Need aligned scores and labels from both classes")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-10] = 1.
    design = np.column_stack((np.ones(len(y)), (x - mean) / scale))
    beta = np.zeros(design.shape[1])
    penalty = np.eye(len(beta))
    penalty[0, 0] = 0.
    for _ in range(80):
        p = sigmoid(design @ beta)
        grad = design.T @ (p - y) + penalty @ beta
        if np.max(np.abs(grad)) < 1e-8:
            return Stack(mean.tolist(), scale.tolist(), beta[1:].tolist(), float(beta[0]))
        hessian = design.T @ (design * (p * (1 - p))[:, None]) + penalty
        beta -= np.linalg.solve(hessian, grad)
    raise ArithmeticError("Stack failed to converge")


def score_video(model: dict, *, deepfakeguard: float, genconvit: float, sifta: float) -> dict:
    """Research inference on one video's three scores, without a reference."""
    if (model.get("features") != list(FEATURES) or model.get("format") != "video-stack-v1"
            or model.get("epsilon") != EPS or model.get("cutoff") != .5):
        raise ValueError("Unexpected model or feature order")
    score = float(Stack(**model["params"]).predict(np.array([[deepfakeguard, genconvit, sifta]]))[0])
    if not math.isfinite(score):
        raise ValueError("Invalid stack output")
    return {"stack_score": score, "experimental_flag": score >= .5,
            "validated": False, "verdict": "inconclusive"}


def heldout(x: np.ndarray, y: np.ndarray, buckets: Sequence[Sequence[int]]) -> np.ndarray:
    """Evaluate each sample once, with scaling and fitting inside its fold."""
    if sorted(i for group in buckets for i in group) != list(range(len(x))):
        raise ValueError("Invalid fold partition")
    out = np.full(len(x), np.nan)
    for group in buckets:
        ids = np.array(group, dtype=int)
        keep = np.ones(len(x), dtype=bool)
        keep[ids] = False
        out[ids] = train(x[keep], y[keep]).predict(x[ids])
    if not np.isfinite(out).all():
        raise ValueError("Incomplete predictions")
    return out