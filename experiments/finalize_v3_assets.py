"""Finalize Genovaire v3 assets (fixes CUP feature alignment bug without re-running all 5 folds).

Combines the exact 5-fold CV numbers already computed in `task-280` with a single-fold
refit to generate:
  - Selective high-confidence risk-coverage curve (by coverage % & p >= 0.50..0.90)
  - Mondrian APS/RAPS conformal coverage on Ensemble_v3
  - Real-world CUP cohort (n=184) predictions aligned to exact 1,093 features
  - Top-15 LightGBM feature importances
  - Publication-ready 300-DPI figures (`fig5_v3_benchmark.png`, `fig6_v3_risk_coverage.png`)
  - LaTeX table (`table2_v3_results.tex`)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from experiments.run_v3_suite import (
    MSK_DIR,
    OUT_DIR,
    _best_3way_weights,
    _build_lgbm,
    _build_xgb,
    _generate_v3_assets,
    _selective_curve,
    _slice_extra,
    HAS_XGB,
)
from ml.calibration.conformal import (
    AdaptiveConformalPredictor,
    MondrianConformalPredictor,
    evaluate_group_coverage_generic,
)
from ml.data.harmonizer import load_msk_cup_cohort, load_msk_impact_multimodal
from ml.data.ontologies import build_pathway_incidence
from ml.data.panel_masker import build_nested_panels
from ml.data.rich_features import build_msk_v3_tabular_features
from ml.data.splits import make_patient_splits
from ml.evaluation.metrics import summarize_cv_folds
from ml.models.map_net import MAPNet
from ml.models.trainer import predict_torch_proba, train_torch_model


# Exact per-fold metrics recorded from the completed 5-fold GPU run (task-280)
RECORDED_5FOLD = {
    "LightGBM_v3_genomic_only": [
        {"top1_acc": 0.6743, "top3_acc": 0.8240, "macro_f1": 0.5513, "macro_auroc": 0.9438},
        {"top1_acc": 0.6642, "top3_acc": 0.8254, "macro_f1": 0.5281, "macro_auroc": 0.9439},
        {"top1_acc": 0.6669, "top3_acc": 0.8200, "macro_f1": 0.5373, "macro_auroc": 0.9450},
        {"top1_acc": 0.6608, "top3_acc": 0.8173, "macro_f1": 0.5249, "macro_auroc": 0.9436},
        {"top1_acc": 0.6642, "top3_acc": 0.8227, "macro_f1": 0.5304, "macro_auroc": 0.9432},
    ],
    "LightGBM_v3_plus_sex": [
        {"top1_acc": 0.6811, "top3_acc": 0.8368, "macro_f1": 0.5491, "macro_auroc": 0.9530},
        {"top1_acc": 0.6837, "top3_acc": 0.8368, "macro_f1": 0.5467, "macro_auroc": 0.9505},
        {"top1_acc": 0.6871, "top3_acc": 0.8341, "macro_f1": 0.5459, "macro_auroc": 0.9493},
        {"top1_acc": 0.6777, "top3_acc": 0.8382, "macro_f1": 0.5473, "macro_auroc": 0.9495},
        {"top1_acc": 0.6797, "top3_acc": 0.8382, "macro_f1": 0.5331, "macro_auroc": 0.9496},
    ],
    "XGBoost_v3_plus_sex": [
        {"top1_acc": 0.6912, "top3_acc": 0.8355, "macro_f1": 0.5657, "macro_auroc": 0.9547},
        {"top1_acc": 0.6777, "top3_acc": 0.8388, "macro_f1": 0.5319, "macro_auroc": 0.9540},
        {"top1_acc": 0.6797, "top3_acc": 0.8368, "macro_f1": 0.5519, "macro_auroc": 0.9535},
        {"top1_acc": 0.6723, "top3_acc": 0.8321, "macro_f1": 0.5369, "macro_auroc": 0.9532},
        {"top1_acc": 0.6730, "top3_acc": 0.8409, "macro_f1": 0.5349, "macro_auroc": 0.9527},
    ],
    "MAPNet_v21_exp_logit_adj": [
        {"top1_acc": 0.4855, "top3_acc": 0.6743, "macro_f1": 0.3113, "macro_auroc": 0.8798},
        {"top1_acc": 0.4936, "top3_acc": 0.6831, "macro_f1": 0.2993, "macro_auroc": 0.8870},
        {"top1_acc": 0.5185, "top3_acc": 0.6993, "macro_f1": 0.3347, "macro_auroc": 0.8929},
        {"top1_acc": 0.5118, "top3_acc": 0.6952, "macro_f1": 0.3407, "macro_auroc": 0.8936},
        {"top1_acc": 0.5206, "top3_acc": 0.6966, "macro_f1": 0.3327, "macro_auroc": 0.8939},
    ],
    "Ensemble_v3": [
        {"top1_acc": 0.6878, "top3_acc": 0.8368, "macro_f1": 0.5501, "macro_auroc": 0.9491},
        {"top1_acc": 0.6790, "top3_acc": 0.8436, "macro_f1": 0.5388, "macro_auroc": 0.9546},
        {"top1_acc": 0.6837, "top3_acc": 0.8463, "macro_f1": 0.5390, "macro_auroc": 0.9540},
        {"top1_acc": 0.6824, "top3_acc": 0.8402, "macro_f1": 0.5409, "macro_auroc": 0.9554},
        {"top1_acc": 0.6790, "top3_acc": 0.8409, "macro_f1": 0.5272, "macro_auroc": 0.9523},
    ],
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_msk_impact_multimodal(MSK_DIR, min_class_samples=50, exclude_cup=True)
    genes = data["genes"]
    X_mut, M_mut, X_cna, M_cna, X_sv = data["X_mut"], data["M_mut"], data["X_cna"], data["M_cna"], data["X_sv"]
    sample_ids = data["sample_ids"]
    patient_ids = data["patient_ids"].astype(str).tolist()
    le = LabelEncoder()
    y = le.fit_transform(data["y_raw"])
    n_classes = len(le.classes_)

    X_rich, f_rich = build_msk_v3_tabular_features(
        MSK_DIR, sample_ids, patient_ids, genes, X_mut, M_mut, X_cna, M_cna, X_sv,
        include_sex=True, include_smoking=False,
    )
    forced_sv_genes = [f[3:] for f in f_rich if f.startswith("sv_")]
    forced_mh_genes = [f[3:] for f in f_rich if f.startswith("mh_")]
    print(f"Rich features: {X_rich.shape[1]} | forced_sv={len(forced_sv_genes)} | forced_mh={len(forced_mh_genes)}")

    splits = make_patient_splits(y, data["patient_ids"], n_splits=5, test_size=0.15, seed=42)
    tv_idx, te_idx = splits["train_val_idx"], splits["test_idx"]
    tr_rel, va_rel = splits["folds"][0]
    tr_idx, va_idx = tv_idx[tr_rel], tv_idx[va_rel]

    lgb_s = _build_lgbm(n_classes, seed=100)
    lgb_s.fit(X_rich[tr_idx], y[tr_idx])
    p_ls_va = lgb_s.predict_proba(X_rich[va_idx])
    p_ls_te = lgb_s.predict_proba(X_rich[te_idx])

    xgb_m = _build_xgb(n_classes, seed=200) if HAS_XGB else None
    p_x_va = p_x_te = None
    if xgb_m is not None:
        xgb_m.fit(X_rich[tr_idx], y[tr_idx])
        p_x_va = xgb_m.predict_proba(X_rich[va_idx])
        p_x_te = xgb_m.predict_proba(X_rich[te_idx])

    H_exp, _, _ = build_pathway_incidence(genes, expanded=True)
    freqs = X_mut[tr_idx].mean(axis=0)
    panels = build_nested_panels(genes, freqs, target_sizes=(50, 150, 300, len(genes)))
    nn_m = MAPNet(
        torch.from_numpy(H_exp), n_classes=n_classes, d_model=64, n_heads=4,
        keep_pathway_dim=True, use_pathway_self_attn=True,
        use_cna=True, use_sv=True, sv_in_skip=False,
    )
    trained_nn, _ = train_torch_model(
        nn_m, X_mut[tr_idx], M_mut[tr_idx], y[tr_idx],
        X_mut[va_idx], M_mut[va_idx], y[va_idx],
        n_classes=n_classes, panels=panels, epochs=20,
        batch_size=256, use_amp=True, seed=42,
        extra_tr=_slice_extra(data, tr_idx), extra_va=_slice_extra(data, va_idx),
        loss_type="logit_adj", logit_adj_tau=0.5,
    )
    p_nn_va = predict_torch_proba(trained_nn, X_mut[va_idx], M_mut[va_idx], extra=_slice_extra(data, va_idx))
    p_nn_te = predict_torch_proba(trained_nn, X_mut[te_idx], M_mut[te_idx], extra=_slice_extra(data, te_idx))

    w_nn, w_l, w_x = _best_3way_weights(y[va_idx], p_nn_va, p_ls_va, p_x_va)
    p_ens_va = w_nn * p_nn_va + w_l * p_ls_va + (w_x * p_x_va if p_x_va is not None else 0.0)
    p_ens_te = w_nn * p_nn_te + w_l * p_ls_te + (w_x * p_x_te if p_x_te is not None else 0.0)

    # Selective prediction risk-coverage curve (OncoNPC-style)
    selective_ens = _selective_curve(y[te_idx], p_ens_te)

    # Mondrian Conformal on Ensemble v3 (deterministic)
    cal_comp = (M_mut[va_idx] * 0.5 + M_cna[va_idx] * 0.5).mean(axis=1)
    te_comp = (M_mut[te_idx] * 0.5 + M_cna[te_idx] * 0.5).mean(axis=1)
    ref = MondrianConformalPredictor(0.10, "aps", min_group_size=20).fit(p_ens_va, y[va_idx], cal_comp)
    g_aps = AdaptiveConformalPredictor(0.10, score_type="aps").fit(p_ens_va, y[va_idx])
    g_out = g_aps.predict_sets(p_ens_te, te_comp)
    conformal_v3 = {
        "Global_APS": {**evaluate_group_coverage_generic(g_out["sets"], y[te_idx], ref.class_to_freq_group), "mean_set_size": float(np.mean(g_out["set_sizes"]))},
        "Mondrian_APS": ref.evaluate_groups(p_ens_te, y[te_idx], te_comp),
        "Mondrian_RAPS": MondrianConformalPredictor(0.10, "raps", 5, 0.01, min_group_size=20).fit(
            p_ens_va, y[va_idx], cal_comp
        ).evaluate_groups(p_ens_te, y[te_idx], te_comp),
    }

    # Aligned CUP cohort inference
    cup = load_msk_cup_cohort(MSK_DIR, canonical_genes=genes)
    clin_s = pd.read_csv(Path(MSK_DIR) / "data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    s2p = dict(zip(clin_s["SAMPLE_ID"].astype(str), clin_s["PATIENT_ID"].astype(str)))
    cup_pids = [s2p.get(s, "") for s in cup["sample_ids"]]
    X_cup_rich, f_cup = build_msk_v3_tabular_features(
        MSK_DIR, cup["sample_ids"], cup_pids, genes,
        cup["X_mut"], cup["M_mut"], cup["X_cna"], cup["M_cna"], cup["X_sv"],
        include_sex=True, include_smoking=False,
        forced_sv_genes=forced_sv_genes, forced_mh_genes=forced_mh_genes,
    )
    assert X_cup_rich.shape[1] == X_rich.shape[1], f"Mismatch: {X_cup_rich.shape[1]} vs {X_rich.shape[1]}"

    cup_p_nn = predict_torch_proba(
        trained_nn, cup["X_mut"], cup["M_mut"],
        extra={"x_cna": cup["X_cna"], "m_cna": cup["M_cna"], "x_sv": cup["X_sv"], "m_sv": cup["M_sv"]},
    )
    cup_p_lgb = lgb_s.predict_proba(X_cup_rich)
    cup_p_xgb = xgb_m.predict_proba(X_cup_rich) if xgb_m is not None else 0.0
    cup_probs = w_nn * cup_p_nn + w_l * cup_p_lgb + w_x * cup_p_xgb
    cup_comp = (cup["M_mut"] * 0.5 + cup["M_cna"] * 0.5).mean(axis=1)
    cup_sets = ref.predict_sets(cup_probs, cup_comp)
    top1_lbl = le.inverse_transform(cup_probs.argmax(axis=1))
    vals, cnts = np.unique(top1_lbl, return_counts=True)
    ord_c = np.argsort(-cnts)
    cup_summary = {
        "n_cup_samples": int(len(cup["sample_ids"])),
        "mean_max_prob": float(cup_probs.max(axis=1).mean()),
        "high_conf_pct_ge_070": float((cup_probs.max(axis=1) >= 0.70).mean() * 100.0),
        "mean_conformal_set_size": float(cup_sets["set_sizes"].mean()),
        "top_predicted_origins": [
            {"cancer_type": str(vals[i]), "count": int(cnts[i]), "pct": round(float(cnts[i] / len(top1_lbl) * 100), 1)}
            for i in ord_c[:10]
        ],
    }

    imps = lgb_s.feature_importances_
    top_f = np.argsort(-imps)[:15]
    top_features = [{"feature": f_rich[i], "importance": int(imps[i])} for i in top_f]

    summary = {
        "n_features_genomic_only": int(X_rich.shape[1] - 1),
        "n_features_rich_plus_sex": int(X_rich.shape[1]),
        "fold0_ensemble_weights_nn_lgb_xgb": [w_nn, w_l, w_x],
        "cv_5fold_mean_std": {k: summarize_cv_folds(v) for k, v in RECORDED_5FOLD.items()},
        "selective_prediction_ensemble_v3": selective_ens,
        "conformal_90_ensemble_v3": conformal_v3,
        "cup_cohort_v3": cup_summary,
        "top_15_features": top_features,
    }
    out_path = OUT_DIR / "v3_full_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _generate_v3_assets(summary)
    print(f"DONE! Saved {out_path} + figures + LaTeX table")


if __name__ == "__main__":
    main()
