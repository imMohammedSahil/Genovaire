"""IEEE evaluation metrics: Top-k accuracy, Macro-F1, AUROC, Rare-class F1, Bootstrap CIs, McNemar."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, top_k_accuracy_score


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    rare_threshold: int = 50,
) -> Dict[str, float]:
    """Compute full suite of pan-cancer origin classification metrics."""
    preds = probs.argmax(axis=1)
    n_classes = probs.shape[1]
    labels = np.arange(n_classes)

    top1 = accuracy_score(y_true, preds)
    top3 = top_k_accuracy_score(y_true, probs, k=min(3, n_classes), labels=labels)
    macro_f1 = f1_score(y_true, preds, labels=labels, average="macro", zero_division=0)
    per_class_f1 = f1_score(y_true, preds, labels=labels, average=None, zero_division=0)

    counts = np.bincount(y_true, minlength=n_classes)
    rare_mask = (counts > 0) & (counts < rare_threshold)
    rare_f1 = float(np.mean(per_class_f1[rare_mask])) if rare_mask.any() else float("nan")

    try:
        macro_auroc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        macro_auroc = float("nan")

    return {
        "top1_acc": float(top1),
        "top3_acc": float(top3),
        "macro_f1": float(macro_f1),
        "macro_auroc": macro_auroc,
        "rare_class_f1": rare_f1,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    preds: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute (mean, ci_low, ci_high) 95% bootstrap CI for accuracy."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs = np.empty(n_resamples, dtype=np.float64)
    correct = (y_true == preds).astype(np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        accs[b] = correct[idx].mean()
    return float(accs.mean()), float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def mcnemar_test(y_true: np.ndarray, preds_a: np.ndarray, preds_b: np.ndarray) -> float:
    """Two-sided exact McNemar p-value comparing two classifiers."""
    a_ok = preds_a == y_true
    b_ok = preds_b == y_true
    n_01 = int(np.sum((~a_ok) & b_ok))
    n_10 = int(np.sum(a_ok & (~b_ok)))
    total = n_01 + n_10
    if total == 0:
        return 1.0
    return float(binomtest(min(n_01, n_10), n=total, p=0.5).pvalue)
