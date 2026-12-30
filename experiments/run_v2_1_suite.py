"""Genovaire v2.1 Full IEEE Suite (GPU):
1. Expanded 36-pathway Reactome/KEGG/Hallmark ontology vs 10-pathway baseline
2. Rare-class losses: weighted CE vs Focal Loss vs Logit Adjustment (Menon ICLR 2021)
3. Hybrid MAP-Net v2.1 + LightGBM ensemble (val-tuned blend weight)
4. Zero-shot Cross-Cohort Transfer: MSK-IMPACT -> TCGA (n=9,591)
5. Bootstrap Clonal Tree benchmark (synthetic calibration + real multi-site MSK patients)
6. Publication-ready IEEE figures (300 DPI PNG) + LaTeX tables
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

from ml.data.harmonizer import load_msk_impact_multimodal, load_tcga_dataset
from ml.data.ontologies import build_pathway_incidence
from ml.data.panel_masker import build_nested_panels
from ml.data.splits import make_patient_splits
from ml.evaluation.metrics import (
    compute_classification_metrics,
    delong_multiclass_ovr_test,
    mcnemar_test,
    summarize_cv_folds,
)
from ml.evolution.clonal_tree import reconstruct_clonal_tree
from ml.evolution.synthetic_bench import evaluate_bootstrap_calibration
from ml.models.baselines_tree import build_tree_or_linear_baseline, prepare_tabular_features
from ml.models.map_net import MAPNet
from ml.models.trainer import predict_torch_proba, train_torch_model

ROOT = Path(__file__).resolve().parents[1]
MSK_DIR = str(ROOT / "data" / "raw" / "msk_impact_2017")
TCGA_PATH = str(ROOT / "database" / "raw" / "tcga-mutations-part1.txt")
OUT_DIR = ROOT / "outputs" / "v2_results"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"


def _slice_extra(data: Dict[str, object], idx: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "x_cna": data["X_cna"][idx],
        "m_cna": data["M_cna"][idx],
        "x_sv": data["X_sv"][idx],
        "m_sv": data["M_sv"][idx],
    }


def _best_blend_weight(y_va: np.ndarray, p_nn: np.ndarray, p_lgb: np.ndarray) -> float:
    best_w, best_score = 0.5, -1.0
    for w in np.linspace(0.2, 0.8, 13):
        blend = w * p_nn + (1.0 - w) * p_lgb
        score = compute_classification_metrics(y_va, blend, rare_threshold=100)["macro_f1"]
        if score > best_score:
            best_score, best_w = score, float(w)
    return best_w


def _eval_real_multisite_bootstrap(data: Dict[str, object], n_patients: int = 25, n_bootstrap: int = 100) -> Dict[str, float]:
    pids = data["patient_ids"].to_numpy()
    sids = np.array(data["sample_ids"])
    X_mut, M_mut = data["X_mut"], data["M_mut"]
    genes = data["genes"]

    uniq, cnts = np.unique(pids, return_counts=True)
    multi = uniq[cnts >= 3][:n_patients]
    if len(multi) == 0:
        multi = uniq[cnts >= 2][:n_patients]

    all_confs: List[float] = []
    n_used = 0
    for pid in multi:
        idx = np.where(pids == pid)[0]
        if len(idx) < 2:
            continue
        res = reconstruct_clonal_tree(
            sids[idx].tolist(), X_mut[idx], M_mut[idx], genes, n_bootstrap=n_bootstrap, seed=42
        )
        all_confs.extend([float(e["bootstrap_confidence"]) for e in res["edges"]])
        n_used += 1
    return {
        "n_multisite_patients": int(n_used),
        "n_edges_evaluated": int(len(all_confs)),
        "mean_edge_confidence": float(np.mean(all_confs)) if all_confs else float("nan"),
        "pct_edges_ge_70": float(np.mean(np.array(all_confs) >= 0.70) * 100.0) if all_confs else float("nan"),
        "n_bootstrap": int(n_bootstrap),
    }


def _generate_figures_and_tables(summary: Dict[str, object], champ_prev_path: Path) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    cv = summary["cv_5fold_mean_std"]
    names = list(cv.keys())
    labels = [n.replace("MAPNet_", "").replace("_", "\n") for n in names]

    # Figure 1: 5-Fold CV Comparison (Top-1, Top-3, Macro-F1, AUROC)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), dpi=300)
    metrics_info = [
        ("top1_acc", "Top-1 Accuracy"),
        ("top3_acc", "Top-3 Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("macro_auroc", "Macro AUROC"),
    ]
    colors = ["#64748b", "#0ea5e9", "#6366f1", "#8b5cf6", "#10b981", "#f59e0b"]
    for ax, (mk, title) in zip(axes, metrics_info):
        means = [cv[n][mk]["mean"] for n in names]
        stds = [cv[n][mk]["std"] for n in names]
        bars = ax.bar(range(len(names)), means, yerr=stds, capsize=3, color=colors[: len(names)], edgecolor="black", linewidth=0.5)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(labels, fontsize=6.5)
        ymin = max(0.0, min(means) - 0.08)
        ymax = min(1.0, max(means) + 0.06)
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m + 0.004, f"{m:.3f}", ha="center", va="bottom", fontsize=6)
    fig.suptitle("Genovaire v2.1 — 5-Fold Patient-Level CV on MSK-IMPACT 2017 (n=10,376)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_v21_cv_benchmark.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Mondrian Conformal Coverage Gap (from v2_champion_summary.json)
    if champ_prev_path.exists():
        champ_j = json.loads(champ_prev_path.read_text())
        conf = champ_j["conformal_90_champion"]
        methods = ["Global_APS", "Global_RAPS", "Mondrian_APS", "Mondrian_RAPS"]
        x = np.arange(len(methods))
        w = 0.25
        fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=300)
        rare = [conf[m]["per_freq_group_coverage"]["rare"] for m in methods]
        med = [conf[m]["per_freq_group_coverage"]["medium"] for m in methods]
        com = [conf[m]["per_freq_group_coverage"]["common"] for m in methods]
        ax.bar(x - w, rare, w, label="Rare Classes", color="#ef4444")
        ax.bar(x, med, w, label="Medium Classes", color="#f59e0b")
        ax.bar(x + w, com, w, label="Common Classes", color="#10b981")
        ax.axhline(0.90, color="#111827", linestyle="--", linewidth=1.2, label="Target Coverage (90%)")
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_", " ") for m in methods], fontsize=9)
        ax.set_ylim(0.70, 1.0)
        ax.set_ylabel("Empirical Coverage")
        ax.set_title("Group-Conditional Coverage: Global vs. Mondrian Conformal (α = 0.10)", fontweight="bold")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig2_mondrian_coverage.png", bbox_inches="tight")
        plt.close(fig)

        # Figure 3: Real-World CUP Cohort Predicted Primary Distribution
        cup = champ_j["cup_cohort_champion"]
        top_o = cup["top_predicted_origins"]
        fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=300)
        ctypes = [r["cancer_type"] for r in reversed(top_o)]
        pcts = [r["pct"] for r in reversed(top_o)]
        ax.barh(ctypes, pcts, color="#3b82f6", edgecolor="black", linewidth=0.4)
        ax.set_xlabel("Predicted Share (%)")
        ax.set_title(f"Real-World MSK-IMPACT CUP Cohort (n = {cup['n_cup_samples']}) Top-1 Predictions", fontweight="bold")
        for i, v in enumerate(pcts):
            ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8)
        ax.grid(axis="x", alpha=0.25, linestyle="--")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig3_cup_predictions.png", bbox_inches="tight")
        plt.close(fig)

    # Figure 4: Cross-Cohort Zero-Shot Transfer (MSK -> TCGA)
    xfer = summary["cross_cohort_msk_to_tcga"]
    x_names = list(xfer["models"].keys())
    x_top1 = [xfer["models"][k]["top1_acc"] for k in x_names]
    x_top3 = [xfer["models"][k]["top3_acc"] for k in x_names]
    fig, ax = plt.subplots(figsize=(7.0, 3.8), dpi=300)
    idx = np.arange(len(x_names))
    ax.bar(idx - 0.18, x_top1, 0.35, label="Top-1 Accuracy", color="#6366f1")
    ax.bar(idx + 0.18, x_top3, 0.35, label="Top-3 Accuracy", color="#10b981")
    ax.set_xticks(idx)
    ax.set_xticklabels([n.replace("MAPNet_", "") for n in x_names], fontsize=8, rotation=12)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Zero-Shot Cross-Cohort Transfer: MSK-IMPACT → TCGA (n={xfer['n_tcga_samples']}, {xfer['shared_genes']} shared genes)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_msk_to_tcga_transfer.png", bbox_inches="tight")
    plt.close(fig)

    # LaTeX Table: 5-Fold CV Summary
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{5-Fold Patient-Level Cross-Validation on MSK-IMPACT 2017 ($n=10{,}376$, 411 genes, 28 classes). Mean $\pm$ std.}",
        r"\label{tab:v21_cv}",
        r"\begin{tabular}{lcccc}",
        r"\hline",
        r"\textbf{Model} & \textbf{Top-1} & \textbf{Top-3} & \textbf{Macro-F1} & \textbf{Macro AUROC} \\",
        r"\hline",
    ]
    for n in names:
        d = cv[n]
        clean_n = n.replace("_", r"\_")
        lines.append(
            f"{clean_n} & "
            f"${d['top1_acc']['mean']:.4f} \\pm {d['top1_acc']['std']:.4f}$ & "
            f"${d['top3_acc']['mean']:.4f} \\pm {d['top3_acc']['std']:.4f}$ & "
            f"${d['macro_f1']['mean']:.4f} \\pm {d['macro_f1']['std']:.4f}$ & "
            f"${d['macro_auroc']['mean']:.4f} \\pm {d['macro_auroc']['std']:.4f}$ \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}"])
    (TAB_DIR / "table1_v21_cv.tex").write_text("\n".join(lines), encoding="utf-8")


def main(n_folds: int = 5, epochs: int = 20) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}")

    data = load_msk_impact_multimodal(MSK_DIR, min_class_samples=50, exclude_cup=True)
    genes = data["genes"]
    X_mut, M_mut = data["X_mut"], data["M_mut"]
    le = LabelEncoder()
    y = le.fit_transform(data["y_raw"])
    pids = data["patient_ids"]
    n_classes = len(le.classes_)

    H_10, p_10, _ = build_pathway_incidence(genes, expanded=False)
    H_exp, p_exp, _ = build_pathway_incidence(genes, expanded=True)
    H_10_t, H_exp_t = torch.from_numpy(H_10), torch.from_numpy(H_exp)
    print(f"Pathways: v1/v2 curated={len(p_10)} | v2.1 expanded={len(p_exp)}")

    splits = make_patient_splits(y, pids, n_splits=n_folds, test_size=0.15, seed=42)
    tv_idx, te_idx = splits["train_val_idx"], splits["test_idx"]

    # Variants to benchmark across 5 folds
    nn_specs = [
        ("MAPNet_v2_10p_ce", H_10_t, "ce"),
        ("MAPNet_v21_exp_ce", H_exp_t, "ce"),
        ("MAPNet_v21_exp_focal", H_exp_t, "focal"),
        ("MAPNet_v21_exp_logit_adj", H_exp_t, "logit_adj"),
    ]
    cv_metrics: Dict[str, List[Dict[str, float]]] = {
        "LightGBM": [],
        **{k: [] for k, _, _ in nn_specs},
        "Ensemble_v21_LGBM": [],
    }
    fold_test_probs: Dict[str, List[np.ndarray]] = {k: [] for k in cv_metrics}
    fold0_models: Dict[str, torch.nn.Module] = {}
    fold0_lgbm = None
    blend_weights: List[float] = []

    for fold_i, (tr_rel, va_rel) in enumerate(splits["folds"]):
        print(f"\n--- Fold {fold_i + 1}/{n_folds} ---")
        tr_idx, va_idx = tv_idx[tr_rel], tv_idx[va_rel]
        freqs = X_mut[tr_idx].mean(axis=0)
        panels = build_nested_panels(genes, freqs, target_sizes=(50, 150, 300, len(genes)))

        lgbm = build_tree_or_linear_baseline("lightgbm", n_classes=n_classes, seed=42 + fold_i)
        lgbm.fit(prepare_tabular_features(X_mut[tr_idx], M_mut[tr_idx], "nan"), y[tr_idx])
        lgb_va = lgbm.predict_proba(prepare_tabular_features(X_mut[va_idx], M_mut[va_idx], "nan"))
        lgb_te = lgbm.predict_proba(prepare_tabular_features(X_mut[te_idx], M_mut[te_idx], "nan"))
        cv_metrics["LightGBM"].append(compute_classification_metrics(y[te_idx], lgb_te, rare_threshold=100))
        fold_test_probs["LightGBM"].append(lgb_te)
        if fold_i == 0:
            fold0_lgbm = lgbm

        extra_tr = _slice_extra(data, tr_idx)
        extra_va = _slice_extra(data, va_idx)
        extra_te = _slice_extra(data, te_idx)

        va_probs_map: Dict[str, np.ndarray] = {}
        te_probs_map: Dict[str, np.ndarray] = {}
        for name, H_mat, loss_t in nn_specs:
            model = MAPNet(
                H_mat, n_classes=n_classes, d_model=64, n_heads=4,
                keep_pathway_dim=True, use_pathway_self_attn=True,
                use_cna=True, use_sv=True, sv_in_skip=False,
            )
            trained, _ = train_torch_model(
                model,
                X_mut[tr_idx], M_mut[tr_idx], y[tr_idx],
                X_mut[va_idx], M_mut[va_idx], y[va_idx],
                n_classes=n_classes, panels=panels, epochs=epochs,
                batch_size=256, use_amp=True, seed=42 + fold_i,
                extra_tr=extra_tr, extra_va=extra_va,
                loss_type=loss_t, focal_gamma=1.5, logit_adj_tau=0.5,
            )
            vp = predict_torch_proba(trained, X_mut[va_idx], M_mut[va_idx], extra=extra_va)
            tp = predict_torch_proba(trained, X_mut[te_idx], M_mut[te_idx], extra=extra_te)
            va_probs_map[name] = vp
            te_probs_map[name] = tp
            m = compute_classification_metrics(y[te_idx], tp, rare_threshold=100)
            cv_metrics[name].append(m)
            fold_test_probs[name].append(tp)
            print(f"  {name}: top1={m['top1_acc']:.4f} top3={m['top3_acc']:.4f} f1={m['macro_f1']:.4f} auroc={m['macro_auroc']:.4f}")
            if fold_i == 0:
                fold0_models[name] = trained

        # Ensemble blend of best-F1 expanded NN (logit_adj) + LightGBM tuned on val
        w_best = _best_blend_weight(y[va_idx], va_probs_map["MAPNet_v21_exp_logit_adj"], lgb_va)
        blend_weights.append(w_best)
        ens_te = w_best * te_probs_map["MAPNet_v21_exp_logit_adj"] + (1.0 - w_best) * lgb_te
        me = compute_classification_metrics(y[te_idx], ens_te, rare_threshold=100)
        cv_metrics["Ensemble_v21_LGBM"].append(me)
        fold_test_probs["Ensemble_v21_LGBM"].append(ens_te)
        print(f"  Ensemble_v21_LGBM (w={w_best:.2f}): top1={me['top1_acc']:.4f} top3={me['top3_acc']:.4f} f1={me['macro_f1']:.4f} auroc={me['macro_auroc']:.4f}")

    cv_summary = {k: summarize_cv_folds(v) for k, v in cv_metrics.items()}
    ens_all = {k: np.mean(v, axis=0) for k, v in fold_test_probs.items()}

    sig_tests = {
        "ensemble_vs_lgbm": {
            "mcnemar_p": mcnemar_test(y[te_idx], ens_all["Ensemble_v21_LGBM"].argmax(axis=1), ens_all["LightGBM"].argmax(axis=1)),
            "delong_ovr": delong_multiclass_ovr_test(y[te_idx], ens_all["Ensemble_v21_LGBM"], ens_all["LightGBM"]),
        },
        "ensemble_vs_v2_10p": {
            "mcnemar_p": mcnemar_test(y[te_idx], ens_all["Ensemble_v21_LGBM"].argmax(axis=1), ens_all["MAPNet_v2_10p_ce"].argmax(axis=1)),
            "delong_ovr": delong_multiclass_ovr_test(y[te_idx], ens_all["Ensemble_v21_LGBM"], ens_all["MAPNet_v2_10p_ce"]),
        },
        "exp_ce_vs_10p_ce": {
            "mcnemar_p": mcnemar_test(y[te_idx], ens_all["MAPNet_v21_exp_ce"].argmax(axis=1), ens_all["MAPNet_v2_10p_ce"].argmax(axis=1)),
            "delong_ovr": delong_multiclass_ovr_test(y[te_idx], ens_all["MAPNet_v21_exp_ce"], ens_all["MAPNet_v2_10p_ce"]),
        },
    }

    # Zero-shot Cross-Cohort Transfer: MSK-IMPACT -> TCGA
    print("\nRunning zero-shot MSK-IMPACT -> TCGA cross-cohort transfer...")
    tcga_df, tcga_y, _, tcga_genes = load_tcga_dataset(TCGA_PATH)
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
    y_tcga = le.transform(mapped_y.loc[valid_mask])

    g_idx_map = {g: i for i, g in enumerate(genes)}
    X_x = np.zeros((len(tcga_sub), len(genes)), dtype=np.float32)
    M_x = np.zeros((len(tcga_sub), len(genes)), dtype=np.float32)
    for g in tcga_genes:
        if g in g_idx_map:
            j = g_idx_map[g]
            X_x[:, j] = tcga_sub[g].to_numpy(dtype=np.float32)
            M_x[:, j] = 1.0
    # Unobserved CNA/SV masks are strictly 0 (missingness-aware!)
    extra_x = {
        "x_cna": np.zeros_like(X_x), "m_cna": np.zeros_like(M_x),
        "x_sv": np.zeros_like(X_x), "m_sv": np.zeros_like(M_x),
    }

    p_lgb_x = fold0_lgbm.predict_proba(prepare_tabular_features(X_x, M_x, "nan"))
    xfer_models = {
        "LightGBM_nan": compute_classification_metrics(y_tcga, p_lgb_x),
    }
    p_nn_x_map = {}
    for name in ("MAPNet_v2_10p_ce", "MAPNet_v21_exp_ce", "MAPNet_v21_exp_logit_adj"):
        px = predict_torch_proba(fold0_models[name], X_x, M_x, extra=extra_x)
        p_nn_x_map[name] = px
        xfer_models[name] = compute_classification_metrics(y_tcga, px)
    w0 = blend_weights[0]
    xfer_models["Ensemble_v21_LGBM"] = compute_classification_metrics(
        y_tcga, w0 * p_nn_x_map["MAPNet_v21_exp_logit_adj"] + (1.0 - w0) * p_lgb_x
    )

    # Bootstrap Clonal Tree Benchmark (synthetic + real multi-site MSK)
    print("Running bootstrap clonal tree benchmarks...")
    synth_boot = evaluate_bootstrap_calibration(n_trials=40, n_bootstrap=100, noise_rate=0.04, dropout_rate=0.15)
    real_boot = _eval_real_multisite_bootstrap(data, n_patients=25, n_bootstrap=100)

    summary = {
        "pathways": {"curated_count": len(p_10), "expanded_count": len(p_exp)},
        "mean_ensemble_weight_nn": float(np.mean(blend_weights)),
        "cv_5fold_mean_std": cv_summary,
        "paired_significance_tests": sig_tests,
        "cross_cohort_msk_to_tcga": {
            "n_tcga_samples": int(len(y_tcga)),
            "shared_genes": int(M_x[0].sum()),
            "models": xfer_models,
        },
        "clonal_tree_bootstrap": {
            "synthetic": synth_boot,
            "real_msk_multisite": real_boot,
        },
    }
    out_path = OUT_DIR / "v21_full_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Generating IEEE figures & LaTeX table...")
    _generate_figures_and_tables(summary, OUT_DIR / "v2_champion_summary.json")
    print(f"Done! Saved summary to {out_path}")


if __name__ == "__main__":
    main()
