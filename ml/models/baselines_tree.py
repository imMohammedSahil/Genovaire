"""Classical & GBDT baseline models with NaN vs 0-imputation missingness support."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
from catboost import CatBoostClassifier

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


def build_tree_or_linear_baseline(
    name: str,
    n_classes: int,
    seed: int = 42,
    use_class_weight: bool = True,
) -> Any:
    """Instantiate a classical or GBDT baseline classifier."""
    cw = "balanced" if use_class_weight else None
    key = name.lower()

    if key == "logreg":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, class_weight=cw, random_state=seed, C=1.0)),
        ])
    if key == "rf":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("clf", RandomForestClassifier(n_estimators=300, class_weight=cw, n_jobs=-1, random_state=seed)),
        ])
    if key == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            class_weight=cw,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    if key == "catboost":
        return CatBoostClassifier(
            iterations=400,
            learning_rate=0.06,
            depth=6,
            auto_class_weights="Balanced" if use_class_weight else None,
            random_seed=seed,
            verbose=0,
        )
    if key == "xgboost":
        if not HAS_XGB:
            raise ImportError("xgboost is not installed. Run: pip install xgboost")
        return xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown baseline model: {name}")


def prepare_tabular_features(
    X_mut: np.ndarray,
    M_obs: np.ndarray,
    missing_mode: str = "nan",
) -> np.ndarray:
    """Prepare tabular features: 'nan' (missingness-aware GBDT) or 'zero' (naive imputation)."""
    X = X_mut.astype(np.float32, copy=True)
    if missing_mode == "nan":
        X[M_obs == 0] = np.nan
    elif missing_mode == "zero":
        X[M_obs == 0] = 0.0
    else:
        raise ValueError(f"Unknown missing_mode: {missing_mode}")
    return X
