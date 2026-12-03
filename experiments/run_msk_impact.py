"""Exp 1b & Exp 3: 410-gene MSK-IMPACT Benchmark & Cross-Cohort Transfer (MSK -> TCGA)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

from ml.calibration.calibrate import TemperatureScaler, compute_brier_nll
from ml.calibration.conformal import AdaptiveConformalPredictor
from ml.data.harmonizer import load_msk_impact_dataset, load_tcga_dataset
from ml.data.ontologies import build_pathway_incidence
from ml.data.panel_masker import apply_panel_mask, build_nested_panels
from ml.data.splits import make_patient_splits
from ml.evaluation.metrics import bootstrap_ci, compute_classification_metrics, mcnemar_test
from ml.models.baselines_deep import GeneGraphGCNBaseline, MLPBaseline, PathDNNBaseline
from ml.models.baselines_tree import build_tree_or_linear_baseline, prepare_tabular_features
from ml.models.map_net import MAPNet
from ml.models.trainer import predict_torch_proba, train_torch_model

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "ieee_results"
ART_DIR = ROOT / "data" / "processed" / "artifacts_msk"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading MSK-IMPACT 2017 cohort...")
    X_df, y_raw, pids, sample_types, genes = load_msk_impact_dataset(
        str(ROOT / "data/raw/msk_impact_2017"), min_class_samples=50
    )
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    n_classes = len(le.classes_)
    X_all = X_df.to_numpy(dtype=np.float32)
    M_all = np.ones_like(X_all, dtype=np.float32)
    print(f"MSK-IMPACT: {X_all.shape[0]} samples, {len(genes)} genes, {n_classes} cancer types")

    H, pathway_names, _ = build_pathway_incidence(genes)
    H_t = torch.from_numpy(H)
    splits = make_patient_splits(y, pids, n_splits=5, test_size=0.15, seed=42)
    tv_idx, te_idx = splits["train_val_idx"], splits["test_idx"]
    tr_rel, va_rel = splits["folds"][0]
    tr_idx, va_idx = tv_idx[tr_rel], tv_idx[va_rel]

    freqs = X_all[tr_idx].mean(axis=0)
    panels = build_nested_panels(genes, freqs, target_sizes=(50, 150, 300, len(genes)))

    results = {}
    lgbm = build_tree_or_linear_baseline("lightgbm", n_classes=n_classes)
    lgbm.fit(prepare_tabular_features(X_all[tr_idx], M_all[tr_idx], "nan"), y[tr_idx])
    lgbm_probs = lgbm.predict_proba(prepare_tabular_features(X_all[te_idx], M_all[te_idx], "nan"))
    results["LightGBM"] = compute_classification_metrics(y[te_idx], lgbm_probs, rare_threshold=100)

    for name, model in [
        ("MLP", MLPBaseline(len(genes), n_classes, hidden_dim=256, use_mask_input=True)),
        ("PathDNN", PathDNNBaseline(H_t, n_classes)),
        ("GeneGCN", GeneGraphGCNBaseline(H_t, n_classes)),
        ("MAP-Net", MAPNet(H_t, n_classes, d_model=64, n_heads=4)),
    ]:
        print(f"Training {name}...")
        trained, _ = train_torch_model(
            model, X_all[tr_idx], M_all[tr_idx], y[tr_idx],
            X_all[va_idx], M_all[va_idx], y[va_idx],
            n_classes=n_classes, panels=panels if name == "MAP-Net" else None,
            epochs=20, batch_size=256, use_amp=True,
        )
        probs = predict_torch_proba(trained, X_all[te_idx], M_all[te_idx])
        results[name] = compute_classification_metrics(y[te_idx], probs, rare_threshold=100)
        if name == "MAP-Net":
            mapnet, mapnet_probs = trained, probs

    # Cross-panel missingness curves (50, 150, 300, full)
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

    # Calibration & Conformal
    with torch.no_grad():
        va_logits = mapnet(torch.from_numpy(X_all[va_idx]), torch.from_numpy(M_all[va_idx])).numpy()
        te_logits = mapnet(torch.from_numpy(X_all[te_idx]), torch.from_numpy(M_all[te_idx])).numpy()
    temp_scaler = TemperatureScaler().fit(va_logits, y[va_idx])
    cal_va_probs = temp_scaler.predict_proba(va_logits)
    cal_te_probs = temp_scaler.predict_proba(te_logits)

    acp = AdaptiveConformalPredictor(alpha=0.10).fit(cal_va_probs, y[va_idx])
    cal_metrics = compute_brier_nll(cal_te_probs, y[te_idx])
    conf_metrics = acp.evaluate(cal_te_probs, y[te_idx], panel_completeness=M_all[te_idx].mean(axis=1))

    # Exp 3: Zero-shot Cross-Cohort Transfer (MSK-IMPACT -> TCGA on shared genes)
    tcga_df, tcga_y, _, tcga_genes = load_tcga_dataset(str(ROOT / "database/raw/tcga-mutations-part1.txt"))
    # Map TCGA abbreviations to MSK Cancer Types for shared classes
    tcga_to_msk = {
        "BRCA": "Breast Cancer", "COADREAD": "Colorectal Cancer", "LUAD": "Non-Small Cell Lung Cancer",
        "LUSC": "Non-Small Cell Lung Cancer", "GBM": "Glioma", "LGG": "Glioma",
        "PRAD": "Prostate Cancer", "PAAD": "Pancreatic Cancer", "SKCM": "Melanoma",
        "BLCA": "Bladder Cancer", "OV": "Ovarian Cancer", "UCEC": "Endometrial Cancer",
        "KIRC": "Renal Cell Carcinoma", "KIRP": "Renal Cell Carcinoma", "THCA": "Thyroid Cancer",
        "HNSC": "Head and Neck Cancer", "STAD": "Esophagogastric Cancer", "ESCA": "Esophagogastric Cancer",
        "LIHC": "Hepatobiliary Cancer", "CHOL": "Hepatobiliary Cancer", "SARC": "Soft Tissue Sarcoma",
    }
    mapped_y = tcga_y.map(tcga_to_msk)
    valid_mask = mapped_y.isin(le.classes_).to_numpy()
    tcga_sub = tcga_df.loc[valid_mask].reset_index(drop=True)
    y_tcga_enc = le.transform(mapped_y.loc[valid_mask])

    msk_gene_idx = {g: i for i, g in enumerate(genes)}
    X_xfer = np.zeros((len(tcga_sub), len(genes)), dtype=np.float32)
    M_xfer = np.zeros((len(tcga_sub), len(genes)), dtype=np.float32)
    for g in tcga_genes:
        if g in msk_gene_idx:
            j = msk_gene_idx[g]
            X_xfer[:, j] = tcga_sub[g].to_numpy(dtype=np.float32)
            M_xfer[:, j] = 1.0

    xfer_map_probs = predict_torch_proba(mapnet, X_xfer, M_xfer)
    xfer_lgb_zero = lgbm.predict_proba(prepare_tabular_features(X_xfer, M_xfer, "zero"))
    xfer_lgb_nan = lgbm.predict_proba(prepare_tabular_features(X_xfer, M_xfer, "nan"))
    transfer_res = {
        "n_tcga_samples": int(len(y_tcga_enc)),
        "shared_genes": int(M_xfer[0].sum()),
        "MAP-Net": compute_classification_metrics(y_tcga_enc, xfer_map_probs),
        "LightGBM_nan": compute_classification_metrics(y_tcga_enc, xfer_lgb_nan),
        "LightGBM_zero": compute_classification_metrics(y_tcga_enc, xfer_lgb_zero),
    }

    ci_mean, ci_lo, ci_hi = bootstrap_ci(y[te_idx], mapnet_probs.argmax(axis=1))
    mcnemar_p = mcnemar_test(y[te_idx], mapnet_probs.argmax(axis=1), lgbm_probs.argmax(axis=1))

    summary = {
        "cohort": {"n_samples": int(X_all.shape[0]), "n_genes": len(genes), "n_classes": n_classes},
        "internal_benchmark": results,
        "panel_missingness_curves": panel_curves,
        "calibration": cal_metrics,
        "conformal_90": conf_metrics,
        "cross_cohort_transfer_msk_to_tcga": transfer_res,
        "stats": {"mapnet_acc_ci95": [ci_mean, ci_lo, ci_hi], "mcnemar_vs_lgbm_p": mcnemar_p},
    }
    (OUT_DIR / "msk_impact_summary.json").write_text(json.dumps(summary, indent=2))
    torch.save(mapnet.state_dict(), ART_DIR / "mapnet.pt")
    joblib.dump(
        {"label_encoder": le, "genes": genes, "pathway_names": pathway_names, "H": H, "temp_scaler": temp_scaler, "acp": acp},
        ART_DIR / "metadata.joblib",
    )
    print(f"Saved MSK-IMPACT results to {OUT_DIR / 'msk_impact_summary.json'}")


if __name__ == "__main__":
    main()
