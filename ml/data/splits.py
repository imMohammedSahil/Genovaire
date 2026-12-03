"""Strict patient-level splitting to prevent clonal data leakage."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assert_no_patient_leakage(
    patient_ids: pd.Series | np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
) -> None:
    """Assert zero overlap of patient IDs between train and eval indices."""
    pids = np.asarray(patient_ids)
    overlap = set(pids[train_idx]) & set(pids[eval_idx])
    if overlap:
        raise AssertionError(f"Patient leakage detected: {len(overlap)} shared patients.")


def make_patient_splits(
    y: pd.Series | np.ndarray,
    patient_ids: pd.Series | np.ndarray,
    n_splits: int = 5,
    test_size: float = 0.15,
    seed: int = 42,
) -> Dict[str, object]:
    """Create a held-out patient-separated test split and 5-fold StratifiedGroupKFold CV.

    Returns:
        dict with keys: 'train_val_idx', 'test_idx', 'folds' (list of (tr, va) relative to train_val_idx).
    """
    y_arr = np.asarray(y)
    pids = np.asarray(patient_ids)

    # Use StratifiedGroupKFold with n_splits=round(1/test_size) to carve out ~15% test set
    n_outer = max(2, int(round(1.0 / test_size)))
    outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    train_val_idx, test_idx = next(outer_cv.split(np.zeros(len(y_arr)), y_arr, groups=pids))
    assert_no_patient_leakage(pids, train_val_idx, test_idx)

    # Inner 5-fold StratifiedGroupKFold on train_val
    inner_cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y_tv = y_arr[train_val_idx]
    pids_tv = pids[train_val_idx]

    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for tr_rel, va_rel in inner_cv.split(np.zeros(len(y_tv)), y_tv, groups=pids_tv):
        assert_no_patient_leakage(pids_tv, tr_rel, va_rel)
        folds.append((tr_rel, va_rel))

    return {
        "train_val_idx": train_val_idx,
        "test_idx": test_idx,
        "folds": folds,
    }
