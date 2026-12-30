"""Genovaire v2 Strict Ablation Suite:
- 5-fold patient-level CV (mean ± std)
- Ablations on MAP-Net:
    1. MAPNet_v1 (scalar pathway score, SNV only)
    2. +keep_dim +pathway_self_attn (SNV only)
    3. +keep_dim +pathway_self_attn +CNA
    4. +keep_dim +pathway_self_attn +CNA +SV (MAPNet_v2_full)
- Paired statistical significance: exact McNemar & macro-OvR DeLong (vs v1 & vs LightGBM)
- Conformal comparison: Global APS vs Global RAPS vs Mondrian-APS vs Mondrian-RAPS
  reporting marginal coverage, worst-group coverage, coverage gap, mean set size
- Real-world CUP cohort inference (`case_list_Cancer_of_Unknown_Primary.txt`)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

from ml.calibration.calibrate import TemperatureScaler, compute_brier_nll
from ml.calibration.conformal import (
    AdaptiveConformalPredictor,
    MondrianConformalPredictor,
    evaluate_group_coverage_generic,
)
from ml.data.harmonizer import load_msk_cup_cohort, load_msk_impact_multimodal
from ml.data.ontologies import build_pathway_incidence
from ml.data.panel_masker import build_nested_panels
from ml.data.splits import make_patient_splits
from ml.evaluation.metrics import (
    compute_classification_metrics,
    delong_multiclass_ovr_test,
    mcnemar_test,
    summarize_cv_folds,
)
from ml.models.baselines_tree import build_tree_or_linear_baseline, prepare_tabular_features
from ml.models.map_net import MAPNet
from ml.models.trainer import predict_torch_proba, train_torch_model

ROOT = Path(__file__).resolve().parents[1]
MSK_DIR = str(ROOT / "data" / "raw" / "msk_impact_2017")
OUT_DIR = ROOT / "outputs" / "v2_results"


def _slice_extra(data: Dict[str, object], idx: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "x_cna": data["X_cna"][idx],
        "m_cna": data["M_cna"][idx],
        "x_sv": data["X_sv"][idx],
        "m_sv": data["M_sv"][idx],
    }


def _evaluate_conformal_suite(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    te_probs: np.ndarray,
    te_y: np.ndarray,
    cal_comp: np.ndarray,
    te_comp: np.ndarray,
    alpha: float = 0.10,
) -> Dict[str, Dict[str, object]]:
    results: Dict[str, Dict[str, object]] = {}

    # Fit a reference Mondrian object first so class_to_freq_group is identical for all methods
    ref_mcp = MondrianConformalPredictor(alpha=alpha, score_type="raps", min_group_size=20)
    ref_mcp.fit(cal_probs, cal_y, panel_completeness=cal_comp)
    c2g = ref_mcp.class_to_freq_group

    for name, score_type in [("Global_APS", "aps"), ("Global_RAPS", "raps")]:
        acp = AdaptiveConformalPredictor(alpha=alpha, score_type=score_type, k_reg=5, lam_reg=0.01)
        acp.fit(cal_probs, cal_y)
        out = acp.predict_sets(te_probs, panel_completeness=te_comp)
        grp = evaluate_group_coverage_generic(out["sets"], te_y, c2g)
        results[name] = {
            **grp,
            "mean_set_size": float(np.mean(out["set_sizes"])),
            "abstention_rate": float(np.mean(out["abstain"])),
        }

    for name, score_type in [("Mondrian_APS", "aps"), ("Mondrian_RAPS", "raps")]:
        mcp = MondrianConformalPredictor(alpha=alpha, score_type=score_type, k_reg=5, lam_reg=0.01, min_group_size=20)
        mcp.fit(cal_probs, cal_y, panel_completeness=cal_comp)
        results[name] = mcp.evaluate_groups(te_probs, te_y, panel_completeness=te_comp)

    return results


def main(n_folds: int = 5, epochs: int = 20) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading multimodal MSK-IMPACT 2017 cohort (SNV + CNA + SV)...")
    data = load_msk_impact_multimodal(MSK_DIR, min_class_samples=50, exclude_cup=True)
    genes = data["genes"]
    X_mut, M_mut = data["X_mut"], data["M_mut"]
    X_cna, M_cna = data["X_cna"], data["M_cna"]
    X_sv, M_sv = data["X_sv"], data["M_sv"]

    le = LabelEncoder()
    y = le.fit_transform(data["y_raw"])
    pids = data["patient_ids"]
    n_classes = len(le.classes_)

    print(
        f"Cohort: {X_mut.shape[0]} samples, {len(genes)} genes, {n_classes} classes | "
        f"CNA obs rate={M_cna.mean():.3f} | SV nonzero={int((X_sv > 0).sum())}"
    )

    H, pathway_names, _ = build_pathway_incidence(genes)
    H_t = torch.from_numpy(H)
    splits = make_patient_splits(y, pids, n_splits=n_folds, test_size=0.15, seed=42)
    tv_idx, te_idx = splits["train_val_idx"], splits["test_idx"]

    variants = [
        ("MAPNet_v1", dict(keep_pathway_dim=False, use_pathway_self_attn=False, use_cna=False, use_sv=False)),
        ("MAPNet_v2_p2p", dict(keep_pathway_dim=True, use_pathway_self_attn=True, use_cna=False, use_sv=False)),
        ("MAPNet_v2_p2p_cna", dict(keep_pathway_dim=True, use_pathway_self_attn=True, use_cna=True, use_sv=False)),
        ("MAPNet_v2_full", dict(keep_pathway_dim=True, use_pathway_self_attn=True, use_cna=True, use_sv=True)),
    ]

    cv_metrics: Dict[str, List[Dict[str, float]]] = {"LightGBM": []}
    for name, _ in variants:
        cv_metrics[name] = []

    fold_test_probs: Dict[str, List[np.ndarray]] = {k: [] for k in cv_metrics}
    last_fold_cal: Dict[str, object] = {}
    last_v2_model = None

    for fold_i, (tr_rel, va_rel) in enumerate(splits["folds"]):
        print(f"\n--- Fold {fold_i + 1}/{n_folds} ---")
        tr_idx, va_idx = tv_idx[tr_rel], tv_idx[va_rel]
        freqs = X_mut[tr_idx].mean(axis=0)
        panels = build_nested_panels(genes, freqs, target_sizes=(50, 150, 300, len(genes)))

        # LightGBM baseline (SNV only, NaN-aware)
        lgbm = build_tree_or_linear_baseline("lightgbm", n_classes=n_classes, seed=42 + fold_i)
        lgbm.fit(prepare_tabular_features(X_mut[tr_idx], M_mut[tr_idx], "nan"), y[tr_idx])
        lgb_te_probs = lgbm.predict_proba(prepare_tabular_features(X_mut[te_idx], M_mut[te_idx], "nan"))
        cv_metrics["LightGBM"].append(compute_classification_metrics(y[te_idx], lgb_te_probs, rare_threshold=100))
        fold_test_probs["LightGBM"].append(lgb_te_probs)

        extra_tr = _slice_extra(data, tr_idx)
        extra_va = _slice_extra(data, va_idx)
        extra_te = _slice_extra(data, te_idx)

        for name, cfg in variants:
            model = MAPNet(H_t, n_classes=n_classes, d_model=64, n_heads=4, **cfg)
            trained, _ = train_torch_model(
                model,
                X_mut[tr_idx], M_mut[tr_idx], y[tr_idx],
                X_mut[va_idx], M_mut[va_idx], y[va_idx],
                n_classes=n_classes,
                panels=panels,
                epochs=epochs,
                batch_size=256,
                use_amp=True,
                seed=42 + fold_i,
                extra_tr=extra_tr if (cfg["use_cna"] or cfg["use_sv"]) else None,
                extra_va=extra_va if (cfg["use_cna"] or cfg["use_sv"]) else None,
            )
            te_probs = predict_torch_proba(
                trained, X_mut[te_idx], M_mut[te_idx],
                extra=extra_te if (cfg["use_cna"] or cfg["use_sv"]) else None,
            )
            m = compute_classification_metrics(y[te_idx], te_probs, rare_threshold=100)
            cv_metrics[name].append(m)
            fold_test_probs[name].append(te_probs)
            print(f"  {name}: top1={m['top1_acc']:.4f} top3={m['top3_acc']:.4f} f1={m['macro_f1']:.4f} auroc={m['macro_auroc']:.4f}")

            if name == "MAPNet_v2_full" and fold_i == 0:
                # Calibrate fold 0 model for conformal comparison & CUP evaluation
                last_v2_model = trained
                with torch.no_grad():
                    va_logits = trained(
                        torch.from_numpy(X_mut[va_idx]), torch.from_numpy(M_mut[va_idx]),
                        x_cna=torch.from_numpy(extra_va["x_cna"]), m_cna=torch.from_numpy(extra_va["m_cna"]),
                        x_sv=torch.from_numpy(extra_va["x_sv"]), m_sv=torch.from_numpy(extra_va["m_sv"]),
                    ).numpy()
                    te_logits = trained(
                        torch.from_numpy(X_mut[te_idx]), torch.from_numpy(M_mut[te_idx]),
                        x_cna=torch.from_numpy(extra_te["x_cna"]), m_cna=torch.from_numpy(extra_te["m_cna"]),
                        x_sv=torch.from_numpy(extra_te["x_sv"]), m_sv=torch.from_numpy(extra_te["m_sv"]),
                    ).numpy()
                ts = TemperatureScaler().fit(va_logits, y[va_idx])
                last_fold_cal = {
                    "temp_scaler": ts,
                    "cal_probs": ts.predict_proba(va_logits),
                    "cal_y": y[va_idx],
                    "te_probs": ts.predict_proba(te_logits),
                    "te_y": y[te_idx],
                    "cal_comp": (M_mut[va_idx] * 0.5 + M_cna[va_idx] * 0.5).mean(axis=1),
                    "te_comp": (M_mut[te_idx] * 0.5 + M_cna[te_idx] * 0.5).mean(axis=1),
                }

    # Aggregate 5-fold mean ± std
    cv_summary = {name: summarize_cv_folds(ms) for name, ms in cv_metrics.items()}

    # Paired significance tests on fold-averaged test probabilities (ensemble of 5 folds)
    ens_probs = {name: np.mean(plist, axis=0) for name, plist in fold_test_probs.items()}
    sig_tests = {
        "v2_full_vs_v1": {
            "mcnemar_p": mcnemar_test(y[te_idx], ens_probs["MAPNet_v2_full"].argmax(axis=1), ens_probs["MAPNet_v1"].argmax(axis=1)),
            "delong_ovr": delong_multiclass_ovr_test(y[te_idx], ens_probs["MAPNet_v2_full"], ens_probs["MAPNet_v1"]),
        },
        "v2_full_vs_lgbm": {
            "mcnemar_p": mcnemar_test(y[te_idx], ens_probs["MAPNet_v2_full"].argmax(axis=1), ens_probs["LightGBM"].argmax(axis=1)),
            "delong_ovr": delong_multiclass_ovr_test(y[te_idx], ens_probs["MAPNet_v2_full"], ens_probs["LightGBM"]),
        },
        "v2_p2p_vs_v1": {
            "mcnemar_p": mcnemar_test(y[te_idx], ens_probs["MAPNet_v2_p2p"].argmax(axis=1), ens_probs["MAPNet_v1"].argmax(axis=1)),
            "delong_ovr": delong_multiclass_ovr_test(y[te_idx], ens_probs["MAPNet_v2_p2p"], ens_probs["MAPNet_v1"]),
        },
    }

    # Conformal comparison suite (Global APS vs Global RAPS vs Mondrian-APS vs Mondrian-RAPS)
    cal_metrics = compute_brier_nll(last_fold_cal["te_probs"], last_fold_cal["te_y"])
    conformal_suite = _evaluate_conformal_suite(
        last_fold_cal["cal_probs"], last_fold_cal["cal_y"],
        last_fold_cal["te_probs"], last_fold_cal["te_y"],
        last_fold_cal["cal_comp"], last_fold_cal["te_comp"],
        alpha=0.10,
    )

    # Real-world CUP cohort inference (unlabeled clinical cohort)
    cup = load_msk_cup_cohort(MSK_DIR, canonical_genes=genes)
    cup_extra = {"x_cna": cup["X_cna"], "m_cna": cup["M_cna"], "x_sv": cup["X_sv"], "m_sv": cup["M_sv"]}
    with torch.no_grad():
        cup_logits = last_v2_model(
            torch.from_numpy(cup["X_mut"]), torch.from_numpy(cup["M_mut"]),
            x_cna=torch.from_numpy(cup_extra["x_cna"]), m_cna=torch.from_numpy(cup_extra["m_cna"]),
            x_sv=torch.from_numpy(cup_extra["x_sv"]), m_sv=torch.from_numpy(cup_extra["m_sv"]),
        ).numpy()
    cup_probs = last_fold_cal["temp_scaler"].predict_proba(cup_logits)
    cup_comp = (cup["M_mut"] * 0.5 + cup["M_cna"] * 0.5).mean(axis=1)

    mcp_cup = MondrianConformalPredictor(alpha=0.10, score_type="raps", k_reg=5, lam_reg=0.01, min_group_size=20)
    mcp_cup.fit(last_fold_cal["cal_probs"], last_fold_cal["cal_y"], panel_completeness=last_fold_cal["cal_comp"])
    cup_sets = mcp_cup.predict_sets(cup_probs, panel_completeness=cup_comp)

    top1_labels = le.inverse_transform(cup_probs.argmax(axis=1))
    vals, cnts = np.unique(top1_labels, return_counts=True)
    order = np.argsort(-cnts)
    cup_summary = {
        "n_cup_samples": int(len(cup["sample_ids"])),
        "mean_max_prob": float(cup_probs.max(axis=1).mean()),
        "mean_entropy_ratio": float(cup_sets["entropy_ratio"].mean()),
        "mean_conformal_set_size": float(cup_sets["set_sizes"].mean()),
        "abstention_rate": float(cup_sets["abstain"].mean()),
        "top_predicted_origins": [
            {"cancer_type": str(vals[i]), "count": int(cnts[i]), "pct": round(float(cnts[i] / len(top1_labels) * 100), 1)}
            for i in order[:10]
        ],
    }

    report = {
        "cohort": {
            "n_samples": int(X_mut.shape[0]),
            "n_genes": int(len(genes)),
            "n_classes": int(n_classes),
            "n_pathways": int(len(pathway_names)),
            "cna_obs_rate": float(M_cna.mean()),
            "sv_nonzero_entries": int((X_sv > 0).sum()),
        },
        "cv_5fold_mean_std": cv_summary,
        "paired_significance_tests": sig_tests,
        "calibration_v2_full": cal_metrics,
        "conformal_90_comparison": conformal_suite,
        "cup_cohort_eval": cup_summary,
    }
    out_path = OUT_DIR / "v2_ablation_summary.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved v2 ablation results to {out_path}")


if __name__ == "__main__":
    main()
