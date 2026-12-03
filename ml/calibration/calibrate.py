"""Probability calibration (Temperature Scaling, Isotonic) & calibration metrics."""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.isotonic import IsotonicRegression


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) over confidence bins."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)


def compute_brier_nll(probs: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    """Compute multi-class Brier score and Negative Log-Likelihood."""
    n, c = probs.shape
    one_hot = np.eye(c, dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    eps = 1e-12
    p_true = np.clip(probs[np.arange(n), y_true], eps, 1.0)
    nll = float(-np.mean(np.log(p_true)))
    return {"ece": compute_ece(probs, y_true), "brier": brier, "nll": nll}


class TemperatureScaler:
    """Post-hoc temperature scaling on validation logits."""

    def __init__(self, init_temp: float = 1.0):
        self.temperature = float(init_temp)

    def fit(self, logits: np.ndarray, y_true: np.ndarray, max_iter: int = 100) -> "TemperatureScaler":
        logits_t = torch.tensor(logits, dtype=torch.float32)
        y_t = torch.tensor(y_true, dtype=torch.long)
        log_temp = nn.Parameter(torch.zeros(1))
        opt = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=max_iter)
        criterion = nn.CrossEntropyLoss()

        def closure():
            opt.zero_grad()
            temp = torch.exp(log_temp).clamp(0.05, 10.0)
            loss = criterion(logits_t / temp, y_t)
            loss.backward()
            return loss

        opt.step(closure)
        self.temperature = float(torch.exp(log_temp).clamp(0.05, 10.0).item())
        return self

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        scaled = logits / self.temperature
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        exp_s = np.exp(scaled)
        return exp_s / exp_s.sum(axis=1, keepdims=True)


class OneVsRestIsotonicCalibrator:
    """Post-hoc isotonic calibration for multi-class probabilities (e.g., GBDTs)."""

    def __init__(self):
        self.calibrators: list[IsotonicRegression] = []

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "OneVsRestIsotonicCalibrator":
        n_classes = probs.shape[1]
        self.calibrators = []
        for c in range(n_classes):
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(probs[:, c], (y_true == c).astype(np.float64))
            self.calibrators.append(iso)
        return self

    def predict_proba(self, probs: np.ndarray) -> np.ndarray:
        out = np.column_stack([cal.transform(probs[:, c]) for c, cal in enumerate(self.calibrators)])
        row_sums = out.sum(axis=1, keepdims=True)
        out = np.where(row_sums > 0, out / np.maximum(row_sums, 1e-12), 1.0 / probs.shape[1])
        return out
