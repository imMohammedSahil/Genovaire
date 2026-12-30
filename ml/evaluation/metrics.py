"""IEEE evaluation metrics: Top-k accuracy, Macro-F1, AUROC, Rare-class F1, Bootstrap CIs, McNemar."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.stats import binomtest, norm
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


def _delong_binary_components(y_bin: np.ndarray, scores: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute structural components (AUC, V10, V01) for DeLong et al. (1988)."""
    pos = scores[y_bin == 1]
    neg = scores[y_bin == 0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return float("nan"), np.array([]), np.array([])

    # Vectorized Mann-Whitney kernel using sorted ranks
    order = np.argsort(scores)
    # Compute pairwise comparison efficiently via searchsorted on sorted negatives/positives
    neg_sorted = np.sort(neg)
    pos_sorted = np.sort(pos)

    left_pos = np.searchsorted(neg_sorted, pos, side="left")
    right_pos = np.searchsorted(neg_sorted, pos, side="right")
    v10 = (left_pos + 0.5 * (right_pos - left_pos)) / n

    left_neg = np.searchsorted(pos_sorted, neg, side="left")
    right_neg = np.searchsorted(pos_sorted, neg, side="right")
    v01 = 1.0 - (left_neg + 0.5 * (right_neg - left_neg)) / m

    auc = float(v10.mean())
    return auc, v10, v01


def delong_roc_test(
    y_bin: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> Dict[str, float]:
    """Two-sided paired DeLong test comparing two binary ROC AUCs (DeLong et al. 1988)."""
    y_bin = np.asarray(y_bin, dtype=int)
    auc_a, v10_a, v01_a = _delong_binary_components(y_bin, np.asarray(scores_a, dtype=np.float64))
    auc_b, v10_b, v01_b = _delong_binary_components(y_bin, np.asarray(scores_b, dtype=np.float64))
    if np.isnan(auc_a) or np.isnan(auc_b):
        return {"auc_a": auc_a, "auc_b": auc_b, "z_stat": float("nan"), "p_value": float("nan")}

    m, n = len(v10_a), len(v01_a)
    if m < 2 or n < 2:
        return {"auc_a": auc_a, "auc_b": auc_b, "z_stat": 0.0, "p_value": 1.0}

    s10 = np.cov(v10_a, v10_b, ddof=1)
    s01 = np.cov(v01_a, v01_b, ddof=1)
    var_diff = (s10[0, 0] + s10[1, 1] - 2.0 * s10[0, 1]) / m + (
        s01[0, 0] + s01[1, 1] - 2.0 * s01[0, 1]
    ) / n
    if var_diff <= 1e-18:
        return {"auc_a": auc_a, "auc_b": auc_b, "z_stat": 0.0, "p_value": 1.0}

    z = float((auc_a - auc_b) / np.sqrt(var_diff))
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return {"auc_a": auc_a, "auc_b": auc_b, "delta_auc": float(auc_a - auc_b), "z_stat": z, "p_value": p}


def delong_multiclass_ovr_test(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
) -> Dict[str, float]:
    """Macro one-vs-rest DeLong test across all classes (combined variance across OvR AUCs)."""
    n_classes = probs_a.shape[1]
    deltas, vars_list = [], []
    per_class_sig = 0
    tested = 0
    for c in range(n_classes):
        y_bin = (y_true == c).astype(int)
        if y_bin.sum() < 2 or (len(y_bin) - y_bin.sum()) < 2:
            continue
        res = delong_roc_test(y_bin, probs_a[:, c], probs_b[:, c])
        if np.isnan(res["p_value"]):
            continue
        tested += 1
        if res["p_value"] < 0.05:
            per_class_sig += 1
        deltas.append(res["auc_a"] - res["auc_b"])
        if abs(res["z_stat"]) > 1e-12:
            se = (res["auc_a"] - res["auc_b"]) / res["z_stat"]
            vars_list.append(se * se)
        else:
            vars_list.append(0.0)

    if tested == 0:
        return {"macro_delta_auc": float("nan"), "z_stat": float("nan"), "p_value": float("nan"), "n_classes_tested": 0}

    mean_delta = float(np.mean(deltas))
    se_macro = float(np.sqrt(np.sum(vars_list)) / tested)
    if se_macro <= 1e-18:
        z, p = 0.0, 1.0
    else:
        z = float(mean_delta / se_macro)
        p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return {
        "macro_delta_auc": mean_delta,
        "z_stat": z,
        "p_value": p,
        "n_classes_tested": int(tested),
        "n_classes_p_lt_005": int(per_class_sig),
    }


def summarize_cv_folds(fold_metrics: list[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregate a list of per-fold metric dicts into {metric: {mean, std}}."""
    keys = list(fold_metrics[0].keys())
    summary: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = np.array([fm[k] for fm in fold_metrics], dtype=np.float64)
        valid = vals[~np.isnan(vals)]
        summary[k] = {
            "mean": float(valid.mean()) if len(valid) else float("nan"),
            "std": float(valid.std(ddof=1)) if len(valid) > 1 else 0.0,
        }
    return summary
