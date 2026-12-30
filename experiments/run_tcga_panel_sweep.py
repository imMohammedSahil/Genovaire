"""TCGA PanCanAtlas Clinical RNA-Panel Degradation Sweep + Shuffled-Label Leakage Check.

Loads cached `tcga_rna_mc3_primary.npz` (9,875 unique primary tumor patients, 33 types).
Runs:
  1. 5-fold patient-level CV across compact RNA panel sizes K in (20, 50, 100, 200, 400)
     using fast GPU XGBoost (strictly in-fold variance gene selection).
  2. Shuffled-label sanity check (K=100, Fold 0) to confirm zero data leakage.

Saves JSON to outputs/tcga_results/tcga_panel_sweep.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from ml.evaluation.metrics import compute_classification_metrics, summarize_cv_folds

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "data" / "raw" / "tcga_pancan" / "tcga_rna_mc3_primary.npz"
OUT_PATH = ROOT / "outputs" / "tcga_results" / "tcga_panel_sweep.json"


def _make_xgb(n_classes: int, seed: int) -> XGBClassifier:
    return XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        n_estimators=250,
        learning_rate=0.06,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=2.0,
        tree_method="hist",
        device="cuda" if torch.cuda.is_available() else "cpu",
        random_state=seed,
        eval_metric="mlogloss",
        verbosity=0,
    )


def main(panel_sizes: tuple[int, ...] = (20, 50, 100, 200, 400), n_folds: int = 5) -> None:
    t0 = time.time()
    d = np.load(CACHE_PATH, allow_pickle=True)
    X_rna = d["X_rna"].astype(np.float32)
    le = LabelEncoder()
    y = le.fit_transform(d["labels"])
    n_classes = len(le.classes_)
    print(f"Loaded cache: n={len(y)}, classes={n_classes}, pool={X_rna.shape[1]}, CUDA={torch.cuda.is_available()}", flush=True)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    splits = list(skf.split(X_rna, y))

    results: Dict[str, object] = {"panel_sweep_5fold": {}}
    for k in panel_sizes:
        kt0 = time.time()
        fmetrics: List[Dict[str, float]] = []
        for fold, (tr, te) in enumerate(splits):
            # Strictly in-fold variance selection
            v = X_rna[tr].var(axis=0)
            idx = np.argsort(-v)[:k]
            model = _make_xgb(n_classes, seed=42 + fold * 11 + k)
            model.fit(X_rna[tr][:, idx], y[tr])
            probs = model.predict_proba(X_rna[te][:, idx])
            fmetrics.append(compute_classification_metrics(y[te], probs, rare_threshold=100))
        summ = summarize_cv_folds(fmetrics)
        results["panel_sweep_5fold"][f"K={k}"] = summ
        print(
            f"Panel K={k:3d} ({time.time()-kt0:.1f}s) | "
            f"Top-1={summ['top1_acc']['mean']*100:.2f}%±{summ['top1_acc']['std']*100:.2f}% | "
            f"Top-3={summ['top3_acc']['mean']*100:.2f}% | "
            f"Macro-F1={summ['macro_f1']['mean']*100:.2f}%±{summ['macro_f1']['std']*100:.2f}% | "
            f"AUROC={summ['macro_auroc']['mean']*100:.2f}%",
            flush=True,
        )

    # Shuffled-label leakage sanity check (K=100, Fold 0)
    tr0, te0 = splits[0]
    rng = np.random.default_rng(123)
    y_shuf = rng.permutation(y)
    idx100 = np.argsort(-X_rna[tr0].var(axis=0))[:100]
    m_shuf = _make_xgb(n_classes, seed=999)
    m_shuf.fit(X_rna[tr0][:, idx100], y_shuf[tr0])
    p_shuf = m_shuf.predict_proba(X_rna[te0][:, idx100])
    shuf_metrics = compute_classification_metrics(y_shuf[te0], p_shuf, rare_threshold=100)
    results["shuffled_label_sanity_check_K100_fold0"] = shuf_metrics
    print(
        f"Shuffled-label check (K=100, fold 0) | "
        f"Top-1={shuf_metrics['top1_acc']*100:.2f}% (expected ~3-8%) | "
        f"Macro-F1={shuf_metrics['macro_f1']*100:.2f}% | "
        f"AUROC={shuf_metrics['macro_auroc']*100:.2f}% (expected ~50%)",
        flush=True,
    )

    results["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
