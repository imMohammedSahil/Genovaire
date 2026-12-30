"""Final v2 Champion Evaluation (GPU, ~6-8 min):
- 5-fold patient-level CV comparing:
    1. LightGBM (SNV, NaN-aware)
    2. MAPNet_v1 (SNV, scalar pathway)
    3. MAPNet_v2_p2p_cna (full d_model + P2P self-attn + CNA)
    4. MAPNet_v2_p2p_cna_sv_attn (same + sparse SV attention-only, NOT in dense skip)
- Exact paired McNemar & macro-OvR DeLong tests on champion vs v1 & LightGBM
- Temperature calibration + Mondrian_RAPS vs Global_APS/RAPS directly on champion
- Real-world CUP cohort (n=184) evaluated directly on champion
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
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"Device: {device_name}")

    data = load_msk_impact_multimodal(MSK_DIR, min_class_samples=50, exclude_cup=True)
    genes = data["genes"]
    X_mut, M_mut = data["X_mut"], data["M_mut"]
    X_cna, M_cna = data["X_cna"], data["M_cna"]
    X_sv, M_sv = data["X_sv"], data["M_sv"]

    le = LabelEncoder()
    y = le.fit_transform(data["y_raw"])
    pids = data["patient_ids"]
    n_classes = len(le.classes_)

    H, pathway_names, _ = build_pathway_incidence(genes)
    H_t = torch.from_numpy(H)
    splits = make_patient_splits(y, pids, n_splits=n_folds, test_size=0.15, seed=42)
    tv_idx, te_idx = splits["train_val_idx"], splits["test_idx"]

    variants = [
        ("MAPNet_v1", dict(keep_pathway_dim=False, use_pathway_self_attn=False, use_cna=False, use_sv=False, sv_in_skip=False)),
        ("MAPNet_v2_p2p_cna", dict(keep_pathway_dim=True, use_pathway_self_attn=True, use_cna=True, use_sv=False, sv_in_skip=False)),
        ("MAPNet_v2_p2p_cna_sv_attn", dict(keep_pathway_dim=True, use_pathway_self_attn=True, use_cna=True, use_sv=True, sv_in_skip=False)),
    ]

    cv_metrics: Dict[str, List[Dict[str, float]]] = {"LightGBM": [], **{k: [] for k, _ in variants}}
    fold_test_probs: Dict[str, List[np.ndarray]] = {k: [] for k in cv_metrics}
    fold0_models: Dict[str, torch.nn.Module] = {}

    for fold_i, (tr_rel, va_rel) in enumerate(splits["folds"]):
        print(f"\n--- Fold {fold_i + 1}/{n_folds} ---")
        tr_idx, va_idx = tv_idx[tr_rel], tv_idx[va_rel]
        freqs = X_mut[tr_idx].mean(axis=0)
        panels = build_nested_panels(genes, freqs, target_sizes=(50, 150, 300, len(genes)))

        lgbm = build_tree_or_linear_baseline("lightgbm", n_classes=n_classes, seed=42 + fold_i)
        lgbm.fit(prepare_tabular_features(X_mut[tr_idx], M_mut[tr_idx], "nan"), y[tr_idx])
        lgb_te = lgbm.predict_proba(prepare_tabular_features(X_mut[te_idx], M_mut[te_idx], "nan"))
        cv_metrics["LightGBM"].append(compute_classification_metrics(y[te_idx], lgb_te, rare_threshold=100))
        fold_test_probs["LightGBM"].append(lgb_te)

        extra_tr = _slice_extra(data, tr_idx)
        extra_va = _slice_extra(data, va_idx)
        extra_te = _slice_extra(data, te_idx)

        for name, cfg in variants:
            use_extra = cfg["use_cna"] or cfg["use_sv"]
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
                extra_tr=extra_tr if use_extra else None,
                extra_va=extra_va if use_extra else None,
            )
            te_probs = predict_torch_proba(
                trained, X_mut[te_idx], M_mut[te_idx],
                extra=extra_te if use_extra else None,
            )
            m = compute_classification_metrics(y[te_idx], te_probs, rare_threshold=100)
            cv_metrics[name].append(m)
            fold_test_probs[name].append(te_probs)
            print(f"  {name}: top1={m['top1_acc']:.4f} top3={m['top3_acc']:.4f} f1={m['macro_f1']:.4f} auroc={m['macro_auroc']:.4f}")
            if fold_i == 0 and name != "MAPNet_v1":
                fold0_models[name] = trained

    cv_summary = {name: summarize_cv_folds(ms) for name, ms in cv_metrics.items()}

    # Pick champion by 5-fold mean Top-1 accuracy among v2 candidates
    v2_names = ["MAPNet_v2_p2p_cna", "MAPNet_v2_p2p_cna_sv_attn"]
    champion_name = max(v2_names, key=lambda n: cv_summary[n]["top1_acc"]["mean"])
    champion_model = fold0_models[champion_name]
    print(f"\nChampion: {champion_name} (Top-1={cv_summary[champion_name]['top1_acc']['mean']:.4f})")

    # Paired significance tests on 5-fold ensemble probabilities
    ens = {k: np.mean(v, axis=0) for k, v in fold_test_probs.items()}
    sig_tests = {
        f"{champion_name}_vs_MAPNet_v1": {
            "mcnemar_p": mcnemar_test(y[te_idx], ens[champion_name].argmax(axis=1), ens["MAPNet_v1"].argmax(axis=1)),
            "delong_ovr": delong_multiclass_ovr_test(y[te_idx], ens[champion_name], ens["MAPNet_v1"]),
        },
        f"{champion_name}_vs_LightGBM": {
            "mcnemar_p": mcnemar_test(y[te_idx], ens[champion_name].argmax(axis=1), ens["LightGBM"].argmax(axis=1)),
            "delong_ovr": delong_multiclass_ovr_test(y[te_idx], ens[champion_name], ens["LightGBM"]),
        },
        "sv_attn_vs_no_sv": {
            "mcnemar_p": mcnemar_test(
                y[te_idx], ens["MAPNet_v2_p2p_cna_sv_attn"].argmax(axis=1), ens["MAPNet_v2_p2p_cna"].argmax(axis=1)
            ),
            "delong_ovr": delong_multiclass_ovr_test(
                y[te_idx], ens["MAPNet_v2_p2p_cna_sv_attn"], ens["MAPNet_v2_p2p_cna"]
            ),
        },
    }

    # Calibration, Conformal & CUP directly on champion (fold 0)
    tr_rel0, va_rel0 = splits["folds"][0]
    va_idx0 = tv_idx[va_rel0]
    extra_va0 = _slice_extra(data, va_idx0)
    extra_te = _slice_extra(data, te_idx)

    with torch.no_grad():
        va_logits = champion_model(
            torch.from_numpy(X_mut[va_idx0]), torch.from_numpy(M_mut[va_idx0]),
            x_cna=torch.from_numpy(extra_va0["x_cna"]), m_cna=torch.from_numpy(extra_va0["m_cna"]),
            x_sv=torch.from_numpy(extra_va0["x_sv"]), m_sv=torch.from_numpy(extra_va0["m_sv"]),
        ).numpy()
        te_logits = champion_model(
            torch.from_numpy(X_mut[te_idx]), torch.from_numpy(M_mut[te_idx]),
            x_cna=torch.from_numpy(extra_te["x_cna"]), m_cna=torch.from_numpy(extra_te["m_cna"]),
            x_sv=torch.from_numpy(extra_te["x_sv"]), m_sv=torch.from_numpy(extra_te["m_sv"]),
        ).numpy()

    ts = TemperatureScaler().fit(va_logits, y[va_idx0])
    cal_probs = ts.predict_proba(va_logits)
    te_probs = ts.predict_proba(te_logits)
    cal_comp = (M_mut[va_idx0] * 0.5 + M_cna[va_idx0] * 0.5).mean(axis=1)
    te_comp = (M_mut[te_idx] * 0.5 + M_cna[te_idx] * 0.5).mean(axis=1)

    cal_metrics = compute_brier_nll(te_probs, y[te_idx])
    conformal_suite = _evaluate_conformal_suite(
        cal_probs, y[va_idx0], te_probs, y[te_idx], cal_comp, te_comp, alpha=0.10
    )

    # CUP cohort inference on champion
    cup = load_msk_cup_cohort(MSK_DIR, canonical_genes=genes)
    with torch.no_grad():
        cup_logits = champion_model(
            torch.from_numpy(cup["X_mut"]), torch.from_numpy(cup["M_mut"]),
            x_cna=torch.from_numpy(cup["X_cna"]), m_cna=torch.from_numpy(cup["M_cna"]),
            x_sv=torch.from_numpy(cup["X_sv"]), m_sv=torch.from_numpy(cup["M_sv"]),
        ).numpy()
    cup_probs = ts.predict_proba(cup_logits)
    cup_comp = (cup["M_mut"] * 0.5 + cup["M_cna"] * 0.5).mean(axis=1)
    mcp_cup = MondrianConformalPredictor(alpha=0.10, score_type="raps", k_reg=5, lam_reg=0.01, min_group_size=20)
    mcp_cup.fit(cal_probs, y[va_idx0], panel_completeness=cal_comp)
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
        "champion_model": champion_name,
        "cv_5fold_mean_std": cv_summary,
        "paired_significance_tests": sig_tests,
        "calibration_champion": cal_metrics,
        "conformal_90_champion": conformal_suite,
        "cup_cohort_champion": cup_summary,
    }
    out_path = OUT_DIR / "v2_champion_summary.json"
    out_path.write_text(json.dumps(report, indent=2))
    torch.save(champion_model.state_dict(), OUT_DIR / "champion_mapnet_v2.pt")
    print(f"\nSaved champion summary to {out_path}")


if __name__ == "__main__":
    main()
