"""TCGA PanCanAtlas XAI Deletion Faithfulness Test & Biomarker Audit (v4.1).

Directly addresses 2025-2026 IEEE XAI reliability gaps (I7: IEEE JBHI 2026 PROTEAN,
I9: IEEE Access 2025 XAI Strengths & Biases):
  - Tests whether the model's top-ranked genes are genuinely causal for its predictions
    (not spurious noise) via a Deletion Faithfulness curve:
      * Replace Top-K most important genes (by gain) with train median -> accuracy drops sharply.
      * Replace Random-K genes (mean of 3 seeds) with train median -> accuracy barely moves.
  - Reports AUC of deletion curves, faithfulness gap (Random - TopK), and Top-20 biomarker genes.

Strictly zero leakage: patient-level split, in-fold variance selection, train-only medians.
Saves JSON to outputs/tcga_results/tcga_xai_faithfulness.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from ml.evaluation.metrics import compute_classification_metrics

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "data" / "raw" / "tcga_pancan" / "tcga_rna_mc3_primary.npz"
OUT_PATH = ROOT / "outputs" / "tcga_results" / "tcga_xai_faithfulness.json"


def main(k_rna: int = 800, k_snv: int = 250, seed: int = 42) -> None:
    t0 = time.time()
    d = np.load(CACHE_PATH, allow_pickle=True)
    X_rna_pool = d["X_rna"].astype(np.float32)
    rna_genes_pool = d["rna_genes"].astype(str)
    X_snv_pool = d["X_snv"].astype(np.float32)
    snv_genes_pool = d["snv_genes"].astype(str)
    has_snv = d["has_snv"].astype(bool)

    le = LabelEncoder()
    y = le.fit_transform(d["labels"])
    n_classes = len(le.classes_)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tr, te = next(sss.split(X_rna_pool, y))
    y_tr, y_te = y[tr], y[te]

    # Strictly in-fold feature selection (train only)
    r_idx = np.argsort(-X_rna_pool[tr].var(axis=0))[:k_rna]
    s_idx = np.argsort(-X_snv_pool[tr].sum(axis=0))[:k_snv]
    feat_names = (
        [f"RNA:{rna_genes_pool[i]}" for i in r_idx]
        + [f"SNV:{snv_genes_pool[i]}" for i in s_idx]
        + ["HAS_SNV"]
    )

    X_tr = np.hstack([X_rna_pool[tr][:, r_idx], X_snv_pool[tr][:, s_idx], has_snv[tr, None].astype(np.float32)])
    X_te = np.hstack([X_rna_pool[te][:, r_idx], X_snv_pool[te][:, s_idx], has_snv[te, None].astype(np.float32)])
    train_med = np.median(X_tr, axis=0).astype(np.float32)

    print(f"Training GPU XGBoost ({X_tr.shape[0]} train, {X_te.shape[0]} test, {X_tr.shape[1]} feats)...", flush=True)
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
    model.fit(X_tr, y_tr)

    # Gain-based importance ranking (covers all features, zero leakage — computed on train trees!)
    booster = model.get_booster()
    score_dict = booster.get_score(importance_type="total_gain")
    gains = np.zeros(X_tr.shape[1], dtype=np.float64)
    for fk, val in score_dict.items():
        if fk.startswith("f"):
            fi = int(fk[1:])
            if fi < len(gains):
                gains[fi] = float(val)
    rank = np.argsort(-gains)
    top20 = [
        {"rank": i + 1, "feature": feat_names[idx], "total_gain": round(float(gains[idx]), 2)}
        for i, idx in enumerate(rank[:20])
    ]

    # Deletion Faithfulness curve
    ks = [0, 10, 25, 50, 100, 200]
    rng = np.random.default_rng(seed + 7)
    curve: List[Dict[str, float]] = []

    for k in ks:
        # Top-K deletion
        X_top = X_te.copy()
        if k > 0:
            cols_top = rank[:k]
            X_top[:, cols_top] = train_med[cols_top]
        p_top = model.predict_proba(X_top)
        m_top = compute_classification_metrics(y_te, p_top, rare_threshold=150)

        # Random-K deletion (average across 3 random draws)
        if k == 0:
            rand_t1, rand_f1 = m_top["top1_acc"], m_top["macro_f1"]
        else:
            r_t1s, r_f1s = [], []
            for _ in range(3):
                cols_r = rng.choice(X_tr.shape[1], size=k, replace=False)
                X_r = X_te.copy()
                X_r[:, cols_r] = train_med[cols_r]
                pr = model.predict_proba(X_r)
                mr = compute_classification_metrics(y_te, pr, rare_threshold=150)
                r_t1s.append(mr["top1_acc"])
                r_f1s.append(mr["macro_f1"])
            rand_t1 = float(np.mean(r_t1s))
            rand_f1 = float(np.mean(r_f1s))

        gap_t1 = rand_t1 - m_top["top1_acc"]
        gap_f1 = rand_f1 - m_top["macro_f1"]
        curve.append({
            "k_deleted": int(k),
            "topk_top1": m_top["top1_acc"],
            "topk_macro_f1": m_top["macro_f1"],
            "random_top1": float(rand_t1),
            "random_macro_f1": float(rand_f1),
            "faithfulness_gap_top1": float(gap_t1),
            "faithfulness_gap_f1": float(gap_f1),
        })
        print(
            f"Delete K={k:3d} | TopK Top-1={m_top['top1_acc']*100:.2f}% / F1={m_top['macro_f1']*100:.2f}% | "
            f"Random Top-1={rand_t1*100:.2f}% / F1={rand_f1*100:.2f}% | "
            f"Gap={gap_t1*100:+.2f}% / {gap_f1*100:+.2f}%",
            flush=True,
        )

    # Normalized Deletion AUCs (lower Top-K AUC = more faithful!)
    x_norm = np.array(ks, dtype=np.float64) / max(ks)
    auc_topk_t1 = float(np.trapezoid([c["topk_top1"] for c in curve], x_norm))
    auc_rand_t1 = float(np.trapezoid([c["random_top1"] for c in curve], x_norm))
    auc_topk_f1 = float(np.trapezoid([c["topk_macro_f1"] for c in curve], x_norm))
    auc_rand_f1 = float(np.trapezoid([c["random_macro_f1"] for c in curve], x_norm))

    out = {
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "n_classes": int(n_classes),
        "k_rna": int(k_rna),
        "k_snv": int(k_snv),
        "elapsed_sec": round(time.time() - t0, 1),
        "deletion_auc_top1_topk": auc_topk_t1,
        "deletion_auc_top1_random": auc_rand_t1,
        "deletion_auc_f1_topk": auc_topk_f1,
        "deletion_auc_f1_random": auc_rand_f1,
        "faithfulness_auc_gap_top1": float(auc_rand_t1 - auc_topk_t1),
        "faithfulness_auc_gap_f1": float(auc_rand_f1 - auc_topk_f1),
        "deletion_curve": curve,
        "top20_biomarkers": top20,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== XAI Deletion Faithfulness Summary ===", flush=True)
    print(f"Top-1 Deletion AUC: Top-K={auc_topk_t1:.4f} vs Random={auc_rand_t1:.4f} (gap={(auc_rand_t1-auc_topk_t1)*100:+.2f}%)", flush=True)
    print(f"Macro-F1 Deletion AUC: Top-K={auc_topk_f1:.4f} vs Random={auc_rand_f1:.4f} (gap={(auc_rand_f1-auc_topk_f1)*100:+.2f}%)", flush=True)
    print("Top 10 Biomarkers:", ", ".join(b["feature"] for b in top20[:10]), flush=True)
    print(f"Saved: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
