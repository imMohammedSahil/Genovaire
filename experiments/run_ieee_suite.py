"""Reproducible IEEE Master Experiment Suite (Exp 1-6) & Artifact Export."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

from ml.calibration.calibrate import TemperatureScaler, compute_brier_nll
from ml.calibration.conformal import AdaptiveConformalPredictor
from ml.data.harmonizer import load_tcga_dataset
from ml.data.ontologies import build_pathway_incidence
from ml.data.panel_masker import apply_panel_mask, build_nested_panels
from ml.data.splits import make_patient_splits
from ml.evaluation.metrics import bootstrap_ci, compute_classification_metrics, mcnemar_test
from ml.evolution.synthetic_bench import evaluate_synthetic_benchmark
from ml.models.baselines_deep import GeneGraphGCNBaseline, MLPBaseline, PathDNNBaseline
from ml.models.baselines_tree import build_tree_or_linear_baseline, prepare_tabular_features
from ml.models.map_net import MAPNet
from ml.models.trainer import predict_torch_proba, train_torch_model
from ml.xai.pathway_xai import compute_mapnet_attributions, explanation_stability_score

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "ieee_results"
ART_DIR = ROOT / "data" / "processed" / "artifacts"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    X_df, y_raw, pids, genes = load_tcga_dataset(str(ROOT / "database/raw/tcga-mutations-part1.txt"))
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    n_classes = len(le.classes_)
    X_all = X_df.to_numpy(dtype=np.float32)
    M_all = np.ones_like(X_all, dtype=np.float32)

    H, pathway_names, _ = build_pathway_incidence(genes)
    H_t = torch.from_numpy(H)
    splits = make_patient_splits(y, pids, n_splits=5, test_size=0.15, seed=42)
    tv_idx, te_idx = splits["train_val_idx"], splits["test_idx"]
    tr_rel, va_rel = splits["folds"][0]
    tr_idx, va_idx = tv_idx[tr_rel], tv_idx[va_rel]

    freqs = X_all[tr_idx].mean(axis=0)
    panels = build_nested_panels(genes, freqs, target_sizes=(25, 50, 75, len(genes)))

    # 1. Train baselines + MAP-Net
    results = {}
    lgbm = build_tree_or_linear_baseline("lightgbm", n_classes=n_classes)
    lgbm.fit(prepare_tabular_features(X_all[tr_idx], M_all[tr_idx], "nan"), y[tr_idx])
    lgbm_probs = lgbm.predict_proba(prepare_tabular_features(X_all[te_idx], M_all[te_idx], "nan"))
    results["LightGBM"] = compute_classification_metrics(y[te_idx], lgbm_probs)

    for name, model in [
        ("MLP", MLPBaseline(len(genes), n_classes, use_mask_input=True)),
        ("PathDNN", PathDNNBaseline(H_t, n_classes)),
        ("GeneGCN", GeneGraphGCNBaseline(H_t, n_classes)),
        ("MAP-Net", MAPNet(H_t, n_classes, d_model=64, n_heads=4)),
    ]:
        trained, _ = train_torch_model(
            model, X_all[tr_idx], M_all[tr_idx], y[tr_idx],
            X_all[va_idx], M_all[va_idx], y[va_idx],
            n_classes=n_classes, panels=panels if name == "MAP-Net" else None,
            epochs=35, batch_size=128, use_amp=True,
        )
        probs = predict_torch_proba(trained, X_all[te_idx], M_all[te_idx])
        results[name] = compute_classification_metrics(y[te_idx], probs)

        if name == "MAP-Net":
            mapnet = trained
            mapnet_probs = probs

    # 2. Cross-panel missingness curves (Gap 1)
    panel_curves = {}
    for psize, pmask in panels.items():
        Xp, Mp = apply_panel_mask(X_all[te_idx], M_all[te_idx], pmask)
        p_map = predict_torch_proba(mapnet, Xp, Mp)
        p_lgb_zero = lgbm.predict_proba(prepare_tabular_features(Xp, Mp, "zero"))
        p_lgb_nan = lgbm.predict_proba(prepare_tabular_features(Xp, Mp, "nan"))
        panel_curves[str(psize)] = {
            "MAP-Net": compute_classification_metrics(y[te_idx], p_map)["top1_acc"],
            "LightGBM_nan": compute_classification_metrics(y[te_idx], p_lgb_nan)["top1_acc"],
            "LightGBM_zero": compute_classification_metrics(y[te_idx], p_lgb_zero)["top1_acc"],
        }

    # 3. Calibration & Conformal (Gap 2)
    with torch.no_grad():
        va_logits = mapnet(torch.from_numpy(X_all[va_idx]), torch.from_numpy(M_all[va_idx])).numpy()
        te_logits = mapnet(torch.from_numpy(X_all[te_idx]), torch.from_numpy(M_all[te_idx])).numpy()
    temp_scaler = TemperatureScaler().fit(va_logits, y[va_idx])
    cal_va_probs = temp_scaler.predict_proba(va_logits)
    cal_te_probs = temp_scaler.predict_proba(te_logits)

    acp = AdaptiveConformalPredictor(alpha=0.10).fit(cal_va_probs, y[va_idx])
    cal_metrics = compute_brier_nll(cal_te_probs, y[te_idx])
    conf_metrics = acp.evaluate(cal_te_probs, y[te_idx], panel_completeness=M_all[te_idx].mean(axis=1))

    # 4. Pathway XAI stability (Gap 3)
    sub_n = min(100, len(te_idx))
    Xp50, Mp50 = apply_panel_mask(X_all[te_idx[:sub_n]], M_all[te_idx[:sub_n]], panels[50])
    attr_full = compute_mapnet_attributions(mapnet, X_all[te_idx[:sub_n]], M_all[te_idx[:sub_n]], H, genes, pathway_names)
    attr_50 = compute_mapnet_attributions(mapnet, Xp50, Mp50, H, genes, pathway_names)
    xai_stab = {
        "pathway_stability_50gene": explanation_stability_score(attr_full["pathway_attr"], attr_50["pathway_attr"], k=3),
        "gene_stability_50gene": explanation_stability_score(attr_full["gene_attr"], attr_50["gene_attr"], k=5),
    }

    # 5. Synthetic Evolution Benchmark & Stats (Gap 4)
    evo_bench = evaluate_synthetic_benchmark(n_trials=30)
    ci_mean, ci_lo, ci_hi = bootstrap_ci(y[te_idx], mapnet_probs.argmax(axis=1))
    mcnemar_p = mcnemar_test(y[te_idx], mapnet_probs.argmax(axis=1), lgbm_probs.argmax(axis=1))

    summary = {
        "internal_benchmark": results,
        "panel_missingness_curves": panel_curves,
        "calibration": cal_metrics,
        "conformal_90": conf_metrics,
        "xai_stability": xai_stab,
        "synthetic_evolution": evo_bench,
        "stats": {"mapnet_acc_ci95": [ci_mean, ci_lo, ci_hi], "mcnemar_vs_lgbm_p": mcnemar_p},
    }
    (OUT_DIR / "ieee_summary.json").write_text(json.dumps(summary, indent=2))

    # Export artifacts for FastAPI backend
    torch.save(mapnet.state_dict(), ART_DIR / "mapnet.pt")
    joblib.dump(
        {"label_encoder": le, "genes": genes, "pathway_names": pathway_names, "H": H, "temp_scaler": temp_scaler, "acp": acp},
        ART_DIR / "metadata.joblib",
    )
    print(f"Saved IEEE results to {OUT_DIR / 'ieee_summary.json'} and artifacts to {ART_DIR}")


if __name__ == "__main__":
    main()
