"""Genovaire v3.1 Ablation — Drop Assay-Depth Proxies + Add Hotspots, hg19 p/q Arms, CatBoost & Prior Tuning.

5-fold patient-level CV (exact same splits as v3) comparing:
  1. LGBM_v31_clean_base      (v3 features minus clin_sample_coverage & log_mean_depth)
  2. LGBM_v31_hotspots_arms   (+ recurrent HGVSp_Short/TERT hotspots + hg19 p/q arm CNA)
  3. XGB_v31_hotspots_arms    (GPU hist on clean hotspots + arms)
  4. CatBoost_v31_hotspots_arms (GPU CatBoost on clean hotspots + arms)
  5. Ensemble_v31_clean       (val-tuned blend of LGBM + XGB + CatBoost)
  6. Ensemble_v31_prior_tuned (val-tuned logit prior adjustment for Macro-F1)

Saves JSON summary to outputs/v3_results/v31_ablation_summary.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from ml.data.harmonizer import load_msk_impact_multimodal
from ml.data.rich_features import build_msk_v3_tabular_features
from ml.data.splits import make_patient_splits
from ml.evaluation.metrics import compute_classification_metrics, summarize_cv_folds

ROOT = Path(__file__).resolve().parents[1]
MSK_DIR = str(ROOT / "data" / "raw" / "msk_impact_2017")
OUT_PATH = ROOT / "outputs" / "v3_results" / "v31_ablation_summary.json"


def _build_lgbm(n_classes: int, seed: int) -> LGBMClassifier:
    return LGBMClassifier(
        objective="multiclass",
        num_class=n_classes,
        n_estimators=600,
        learning_rate=0.04,
        num_leaves=31,
        subsample_for_bin=50000,
        subsample=0.8,
        colsample_bytree=0.45,
        min_child_samples=20,
        reg_alpha=0.5,
        reg_lambda=1.5,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def _build_xgb(n_classes: int, seed: int) -> XGBClassifier:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        n_estimators=550,
        learning_rate=0.045,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.4,
        reg_alpha=0.5,
        reg_lambda=2.0,
        tree_method="hist",
        device=device,
        random_state=seed,
        eval_metric="mlogloss",
        verbosity=0,
    )


def _build_catboost(seed: int) -> CatBoostClassifier:
    task_type = "GPU" if torch.cuda.is_available() else "CPU"
    return CatBoostClassifier(
        loss_function="MultiClass",
        iterations=1200,
        learning_rate=0.06,
        depth=6,
        l2_leaf_reg=5.0,
        random_seed=seed,
        task_type=task_type,
        verbose=0,
        early_stopping_rounds=80,
    )


def _best_3way_blend(
    y_va: np.ndarray,
    p_lgb: np.ndarray,
    p_xgb: np.ndarray,
    p_cat: np.ndarray,
) -> Tuple[float, float, float]:
    best = (0.34, 0.33, 0.33)
    best_acc = -1.0
    for w_l in np.linspace(0.15, 0.65, 11):
        rem = 1.0 - w_l
        for frac in np.linspace(0.1, 0.9, 9):
            w_x = rem * frac
            w_c = rem * (1.0 - frac)
            p = w_l * p_lgb + w_x * p_xgb + w_c * p_cat
            acc = float((p.argmax(axis=1) == y_va).mean())
            if acc > best_acc:
                best_acc = acc
                best = (float(w_l), float(w_x), float(w_c))
    return best


def _apply_prior_adjust(probs: np.ndarray, prior: np.ndarray, tau: float) -> np.ndarray:
    eps = 1e-12
    logits = np.log(np.clip(probs, eps, 1.0)) - tau * np.log(np.clip(prior, eps, 1.0))[None, :]
    logits -= logits.max(axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / ex.sum(axis=1, keepdims=True)


def _tune_prior_tau(y_va: np.ndarray, probs_va: np.ndarray, prior: np.ndarray) -> float:
    best_tau = 0.0
    best_f1 = -1.0
    for tau in np.linspace(0.0, 0.8, 17):
        adj = _apply_prior_adjust(probs_va, prior, float(tau))
        m = compute_classification_metrics(y_va, adj, rare_threshold=100)
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_tau = float(tau)
    return best_tau


def main(n_folds: int = 5) -> None:
    t0 = time.time()
    print("Loading MSK-IMPACT 2017 multimodal cohort...", flush=True)
    data = load_msk_impact_multimodal(MSK_DIR, min_class_samples=50, exclude_cup=True)
    genes = data["genes"]
    sample_ids = data["sample_ids"]
    patient_ids_list = data["patient_ids"].astype(str).tolist()
    le = LabelEncoder()
    y = le.fit_transform(data["y_raw"])
    n_classes = len(le.classes_)
    print(f"Samples: {len(y)}, Classes: {n_classes}, Genes: {len(genes)}, CUDA: {torch.cuda.is_available()}", flush=True)

    print("Building clean base features (drop depth proxies)...", flush=True)
    X_base, names_base = build_msk_v3_tabular_features(
        MSK_DIR, sample_ids, patient_ids_list, genes,
        data["X_mut"], data["M_mut"], data["X_cna"], data["M_cna"], data["X_sv"],
        include_sex=True, drop_depth_proxies=True, include_hotspots=False, include_arm_cna=False,
    )
    print(f"Clean base shape: {X_base.shape}", flush=True)

    print("Building clean hotspots + hg19 p/q arm features...", flush=True)
    X_plus, names_plus = build_msk_v3_tabular_features(
        MSK_DIR, sample_ids, patient_ids_list, genes,
        data["X_mut"], data["M_mut"], data["X_cna"], data["M_cna"], data["X_sv"],
        include_sex=True, drop_depth_proxies=True,
        include_hotspots=True, hotspot_min_count=15, include_arm_cna=True,
    )
    print(f"Clean + hotspots + p/q arms shape: {X_plus.shape}", flush=True)

    splits = make_patient_splits(y, data["patient_ids"], n_splits=n_folds, test_size=0.15, seed=42)
    tv_idx, te_idx = splits["train_val_idx"], splits["test_idx"]

    model_names = [
        "LGBM_v31_clean_base",
        "LGBM_v31_hotspots_arms",
        "XGB_v31_hotspots_arms",
        "CatBoost_v31_hotspots_arms",
        "Ensemble_v31_clean",
        "Ensemble_v31_prior_tuned",
    ]
    fold_metrics: Dict[str, List[Dict[str, float]]] = {m: [] for m in model_names}
    fold_weights = []
    fold_taus = []
    top_imp: List[Tuple[str, float]] = []

    for fold, (tr_rel, va_rel) in enumerate(splits["folds"]):
        ft0 = time.time()
        seed = 42 + fold * 13
        tr, va, te = tv_idx[tr_rel], tv_idx[va_rel], te_idx
        y_tr, y_va, y_te = y[tr], y[va], y[te]
        prior = np.bincount(y_tr, minlength=n_classes).astype(np.float64)
        prior = prior / prior.sum()

        # 1. Clean base LightGBM
        lgb_base = _build_lgbm(n_classes, seed)
        lgb_base.fit(X_base[tr], y_tr)
        p_base_te = lgb_base.predict_proba(X_base[te])
        fold_metrics["LGBM_v31_clean_base"].append(compute_classification_metrics(y_te, p_base_te, rare_threshold=100))

        # 2. Hotspots + arms LightGBM
        lgb_p = _build_lgbm(n_classes, seed)
        lgb_p.fit(X_plus[tr], y_tr)
        p_lgb_va = lgb_p.predict_proba(X_plus[va])
        p_lgb_te = lgb_p.predict_proba(X_plus[te])
        fold_metrics["LGBM_v31_hotspots_arms"].append(compute_classification_metrics(y_te, p_lgb_te, rare_threshold=100))

        if fold == 0:
            imp = lgb_p.feature_importances_
            top_idx = np.argsort(-imp)[:15]
            top_imp = [(names_plus[i], float(imp[i])) for i in top_idx]

        # 3. Hotspots + arms XGBoost (GPU)
        xgb_p = _build_xgb(n_classes, seed)
        xgb_p.fit(X_plus[tr], y_tr)
        p_xgb_va = xgb_p.predict_proba(X_plus[va])
        p_xgb_te = xgb_p.predict_proba(X_plus[te])
        fold_metrics["XGB_v31_hotspots_arms"].append(compute_classification_metrics(y_te, p_xgb_te, rare_threshold=100))

        # 4. Hotspots + arms CatBoost (GPU)
        cb_p = _build_catboost(seed)
        cb_p.fit(X_plus[tr], y_tr, eval_set=(X_plus[va], y_va), use_best_model=True)
        p_cb_va = cb_p.predict_proba(X_plus[va])
        p_cb_te = cb_p.predict_proba(X_plus[te])
        fold_metrics["CatBoost_v31_hotspots_arms"].append(compute_classification_metrics(y_te, p_cb_te, rare_threshold=100))

        # 5. Val-tuned 3-way ensemble
        w_l, w_x, w_c = _best_3way_blend(y_va, p_lgb_va, p_xgb_va, p_cb_va)
        fold_weights.append([w_l, w_x, w_c])
        p_ens_va = w_l * p_lgb_va + w_x * p_xgb_va + w_c * p_cb_va
        p_ens_te = w_l * p_lgb_te + w_x * p_xgb_te + w_c * p_cb_te
        fold_metrics["Ensemble_v31_clean"].append(compute_classification_metrics(y_te, p_ens_te, rare_threshold=100))

        # 6. Val-tuned post-hoc prior adjustment (Macro-F1 boost)
        tau = _tune_prior_tau(y_va, p_ens_va, prior)
        fold_taus.append(tau)
        p_adj_te = _apply_prior_adjust(p_ens_te, prior, tau)
        fold_metrics["Ensemble_v31_prior_tuned"].append(compute_classification_metrics(y_te, p_adj_te, rare_threshold=100))

        print(
            f"Fold {fold} ({time.time()-ft0:.1f}s) | "
            f"Base LGBM={fold_metrics['LGBM_v31_clean_base'][-1]['top1_acc']:.3f}/{fold_metrics['LGBM_v31_clean_base'][-1]['macro_f1']:.3f} | "
            f"+HS/Arm LGBM={fold_metrics['LGBM_v31_hotspots_arms'][-1]['top1_acc']:.3f}/{fold_metrics['LGBM_v31_hotspots_arms'][-1]['macro_f1']:.3f} | "
            f"XGB={fold_metrics['XGB_v31_hotspots_arms'][-1]['top1_acc']:.3f}/{fold_metrics['XGB_v31_hotspots_arms'][-1]['macro_f1']:.3f} | "
            f"CB={fold_metrics['CatBoost_v31_hotspots_arms'][-1]['top1_acc']:.3f}/{fold_metrics['CatBoost_v31_hotspots_arms'][-1]['macro_f1']:.3f} | "
            f"Ens={fold_metrics['Ensemble_v31_clean'][-1]['top1_acc']:.3f}/{fold_metrics['Ensemble_v31_clean'][-1]['macro_f1']:.3f} | "
            f"PriorTuned(tau={tau:.2f})={fold_metrics['Ensemble_v31_prior_tuned'][-1]['top1_acc']:.3f}/{fold_metrics['Ensemble_v31_prior_tuned'][-1]['macro_f1']:.3f}",
            flush=True,
        )

    summary = {
        "n_features_clean_base": int(X_base.shape[1]),
        "n_features_hotspots_arms": int(X_plus.shape[1]),
        "elapsed_sec": round(time.time() - t0, 1),
        "fold_weights_lgb_xgb_cb": fold_weights,
        "fold_prior_taus": fold_taus,
        "top15_features_fold0": top_imp,
        "cv_5fold_mean_std": {m: summarize_cv_folds(fold_metrics[m]) for m in model_names},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== 5-Fold Summary (mean ± std) ===", flush=True)
    for m in model_names:
        d = summary["cv_5fold_mean_std"][m]
        print(
            f"{m:28s} | Top-1={d['top1_acc']['mean']*100:.2f}%±{d['top1_acc']['std']*100:.2f}% | "
            f"Top-3={d['top3_acc']['mean']*100:.2f}% | "
            f"Macro-F1={d['macro_f1']['mean']*100:.2f}%±{d['macro_f1']['std']*100:.2f}% | "
            f"AUROC={d['macro_auroc']['mean']*100:.2f}%",
            flush=True,
        )
    print(f"Saved: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
