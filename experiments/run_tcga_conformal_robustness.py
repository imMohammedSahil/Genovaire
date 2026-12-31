"""TCGA PanCanAtlas Conformal Prediction & Missing-Modality Robustness Experiment.

Directly addresses two open 2025-2026 IEEE research gaps:
  1. Rare-vs-common class-conditional conformal guarantees (Mondrian APS/RAPS vs Global APS)
     on 33-class multi-omics pan-cancer classification (alpha=0.10 -> 90% target).
  2. Test-time robustness when hospital data is incomplete:
       - Complete (RNA-seq + SNV)
       - Missing SNV modality (has_snv=0, SNV=0)
       - 20% random RNA gene dropout (train-median imputed)
       - 50% random RNA gene dropout (train-median imputed)

Uses cached `tcga_rna_mc3_primary.npz` (9,875 unique primary tumor patients, 33 types).
Strictly zero leakage: patient-level train/cal/test split (65% / 17.5% / 17.5%),
in-fold variance/frequency feature selection, and train-only median imputation.
Saves JSON to outputs/tcga_results/tcga_conformal_robustness.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from ml.calibration.conformal import (
    AdaptiveConformalPredictor,
    MondrianConformalPredictor,
    evaluate_group_coverage_generic,
)
from ml.evaluation.metrics import compute_classification_metrics

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "data" / "raw" / "tcga_pancan" / "tcga_rna_mc3_primary.npz"
OUT_PATH = ROOT / "outputs" / "tcga_results" / "tcga_conformal_robustness.json"


def _freq_tier(class_counts: np.ndarray, y: np.ndarray) -> np.ndarray:
    c = class_counts[y]
    tiers = np.full(len(y), "common", dtype=object)
    tiers[c < 400] = "medium"
    tiers[c < 150] = "rare"
    return tiers


def _eval_conformal(
    name: str,
    y_te: np.ndarray,
    probs_te: np.ndarray,
    out_sets: Dict[str, object],
    class_to_freq_group: np.ndarray,
) -> Dict[str, object]:
    m = compute_classification_metrics(y_te, probs_te, rare_threshold=150)
    pred_sets = out_sets["sets"]
    cov = evaluate_group_coverage_generic(pred_sets, y_te, class_to_freq_group)
    return {
        "condition": name,
        "top1_acc": m["top1_acc"],
        "top3_acc": m["top3_acc"],
        "macro_f1": m["macro_f1"],
        "macro_auroc": m["macro_auroc"],
        "marginal_coverage": cov["coverage"],
        "avg_set_size": float(np.mean(out_sets["set_sizes"])),
        "worst_group_coverage": cov["worst_group_coverage"],
        "coverage_gap": cov["coverage_gap"],
        "group_coverage": cov["per_freq_group_coverage"],
    }


def main(k_rna: int = 800, k_snv: int = 250, alpha: float = 0.10, seed: int = 42) -> None:
    t0 = time.time()
    d = np.load(CACHE_PATH, allow_pickle=True)
    X_rna_pool = d["X_rna"].astype(np.float32)
    X_snv_pool = d["X_snv"].astype(np.float32)
    has_snv = d["has_snv"].astype(bool)

    le = LabelEncoder()
    y = le.fit_transform(d["labels"])
    n_classes = len(le.classes_)
    class_counts = np.bincount(y, minlength=n_classes)
    print(f"Loaded TCGA cache: n={len(y)}, classes={n_classes}, CUDA={torch.cuda.is_available()}", flush=True)

    # Stratified patient-level split: 65% train / 17.5% cal / 17.5% test
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.35, random_state=seed)
    tr, cal_te = next(sss1.split(X_rna_pool, y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    cal_rel, te_rel = next(sss2.split(X_rna_pool[cal_te], y[cal_te]))
    cal, te = cal_te[cal_rel], cal_te[te_rel]

    y_tr, y_cal, y_te = y[tr], y[cal], y[te]
    tiers_cal = _freq_tier(class_counts, y_cal)
    tiers_te = _freq_tier(class_counts, y_te)
    print(f"Split: train={len(tr)}, cal={len(cal)}, test={len(te)}", flush=True)
    for t in ("rare", "medium", "common"):
        print(f"  test {t:6s}: {(tiers_te == t).sum()} samples", flush=True)

    # Strictly in-fold feature selection (train only)
    r_idx = np.argsort(-X_rna_pool[tr].var(axis=0))[:k_rna]
    s_idx = np.argsort(-X_snv_pool[tr].sum(axis=0))[:k_snv]
    rna_med = np.median(X_rna_pool[tr][:, r_idx], axis=0).astype(np.float32)

    X_tr = np.hstack([X_rna_pool[tr][:, r_idx], X_snv_pool[tr][:, s_idx], has_snv[tr, None].astype(np.float32)])
    X_cal = np.hstack([X_rna_pool[cal][:, r_idx], X_snv_pool[cal][:, s_idx], has_snv[cal, None].astype(np.float32)])
    X_te_full = np.hstack([X_rna_pool[te][:, r_idx], X_snv_pool[te][:, s_idx], has_snv[te, None].astype(np.float32)])

    # Train GPU XGBoost with light modality dropout (15% missing SNV) so it learns to handle missing SNV cleanly
    rng = np.random.default_rng(seed)
    X_tr_aug = X_tr.copy()
    drop_snv_tr = rng.random(len(tr)) < 0.15
    X_tr_aug[drop_snv_tr, k_rna:] = 0.0

    print("Training GPU XGBoost (modality-dropout robust)...", flush=True)
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        n_estimators=350,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.35,
        reg_alpha=0.5,
        reg_lambda=2.0,
        tree_method="hist",
        device="cuda" if torch.cuda.is_available() else "cpu",
        random_state=seed,
        eval_metric="mlogloss",
        verbosity=0,
    )
    model.fit(X_tr_aug, y_tr)

    p_cal = model.predict_proba(X_cal)
    p_te_full = model.predict_proba(X_te_full)

    # Fit 3 conformal predictors on calibration split (alpha=0.10 -> 90% target)
    train_counts = np.bincount(y_tr, minlength=n_classes)
    global_aps = AdaptiveConformalPredictor(alpha=alpha, score_type="aps")
    global_aps.fit(p_cal, y_cal)

    mond_aps = MondrianConformalPredictor(alpha=alpha, score_type="aps", randomized=False)
    mond_aps.fit(p_cal, y_cal, class_counts=train_counts)

    mond_raps = MondrianConformalPredictor(alpha=alpha, score_type="raps", k_reg=2, lam_reg=0.05, randomized=False)
    mond_raps.fit(p_cal, y_cal, class_counts=train_counts)

    c2g = mond_aps.class_to_freq_group

    conformal_compare = {}
    sets_g_full = global_aps.predict_sets(p_te_full)
    sets_ma_full = mond_aps.predict_sets(p_te_full)
    sets_mr_full = mond_raps.predict_sets(p_te_full)

    conformal_compare["Global_APS"] = _eval_conformal("Complete_Global_APS", y_te, p_te_full, sets_g_full, c2g)
    conformal_compare["Mondrian_APS"] = _eval_conformal("Complete_Mondrian_APS", y_te, p_te_full, sets_ma_full, c2g)
    conformal_compare["Mondrian_RAPS"] = _eval_conformal("Complete_Mondrian_RAPS", y_te, p_te_full, sets_mr_full, c2g)

    # Build corrupted test sets (strictly test-time!)
    # 1. Missing SNV
    X_te_nosnv = X_te_full.copy()
    X_te_nosnv[:, k_rna:] = 0.0

    # 2. 20% RNA gene dropout (train-median imputed)
    X_te_d20 = X_te_full.copy()
    mask20 = rng.random((len(te), k_rna)) < 0.20
    X_te_d20[:, :k_rna] = np.where(mask20, rna_med[None, :], X_te_d20[:, :k_rna])

    # 3. 50% RNA gene dropout (train-median imputed)
    X_te_d50 = X_te_full.copy()
    mask50 = rng.random((len(te), k_rna)) < 0.50
    X_te_d50[:, :k_rna] = np.where(mask50, rna_med[None, :], X_te_d50[:, :k_rna])

    # 4. Missing SNV + 50% RNA dropout (worst-case messy clinic)
    X_te_both = X_te_d50.copy()
    X_te_both[:, k_rna:] = 0.0

    stress_results = []
    for label, X_cond in [
        ("Complete (RNA + SNV)", X_te_full),
        ("Missing SNV (RNA only)", X_te_nosnv),
        ("20% RNA gene dropout", X_te_d20),
        ("50% RNA gene dropout", X_te_d50),
        ("Missing SNV + 50% RNA drop", X_te_both),
    ]:
        pc = model.predict_proba(X_cond)
        sc_g = global_aps.predict_sets(pc)
        sc_m = mond_aps.predict_sets(pc)
        res_g = _eval_conformal(label, y_te, pc, sc_g, c2g)
        res_m = evaluate_group_coverage_generic(sc_m["sets"], y_te, c2g)
        res_g["mondrian_marginal_cov"] = res_m["coverage"]
        res_g["mondrian_worst_group_cov"] = res_m["worst_group_coverage"]
        res_g["mondrian_gap"] = res_m["coverage_gap"]
        res_g["mondrian_avg_set_size"] = float(np.mean(sc_m["set_sizes"]))
        res_g["mondrian_group_coverage"] = res_m["per_freq_group_coverage"]
        stress_results.append(res_g)
        print(
            f"{label:28s} | Top-1={res_g['top1_acc']*100:.2f}% | "
            f"Macro-F1={res_g['macro_f1']*100:.2f}% | "
            f"G-APS cov={res_g['marginal_coverage']*100:.1f}% (gap={res_g['coverage_gap']*100:.1f}%, sz={res_g['avg_set_size']:.2f}) | "
            f"M-APS cov={res_m['coverage']*100:.1f}% (worst={res_m['worst_group_coverage']*100:.1f}%, gap={res_m['coverage_gap']*100:.1f}%, sz={res_g['mondrian_avg_set_size']:.2f})",
            flush=True,
        )

    out = {
        "n_samples_total": int(len(y)),
        "n_train": int(len(tr)),
        "n_cal": int(len(cal)),
        "n_test": int(len(te)),
        "n_classes": int(n_classes),
        "alpha": float(alpha),
        "k_rna": int(k_rna),
        "k_snv": int(k_snv),
        "elapsed_sec": round(time.time() - t0, 1),
        "conformal_comparison_complete": conformal_compare,
        "missing_modality_stress_test": stress_results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== Complete-Data Conformal Comparison (90% target) ===", flush=True)
    for k_name, d_c in conformal_compare.items():
        print(
            f"{k_name:15s} | cov={d_c['marginal_coverage']*100:.1f}% | "
            f"worst={d_c['worst_group_coverage']*100:.1f}% | "
            f"gap={d_c['coverage_gap']*100:.1f}% | "
            f"avg_set={d_c['avg_set_size']:.2f}",
            flush=True,
        )
    print(f"Saved: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
