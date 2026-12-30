"""TCGA Pan-Cancer Atlas Multi-Omics Benchmark (RNA-seq + MC3 Somatic Mutations).

Zero-leakage 5-fold patient-level Stratified CV across all 33 TCGA primary tumor types.
- Strictly excludes normal tissue (keeps primary solid/blood tumor sample codes 01/03).
- Strictly 1 sample per patient (TCGA-XX-YYYY barcode).
- Strictly in-fold feature selection (top-variance RNA genes + top-freq SNV genes fit on train only).
- Compares:
    1. LGBM_RNA_only
    2. LGBM_RNA_plus_SNV
    3. XGB_RNA_plus_SNV (GPU hist)
    4. MLP_RNA_plus_SNV (PyTorch GPU)
    5. Ensemble_TCGA_multiomics (val-tuned blend)

Saves JSON summary to outputs/tcga_results/tcga_summary.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from ml.evaluation.metrics import compute_classification_metrics, summarize_cv_folds

ROOT = Path(__file__).resolve().parents[1]
TCGA_DIR = ROOT / "data" / "raw" / "tcga_pancan"
RNA_PATH = TCGA_DIR / "EBPlusPlus_RNASeqV2.tsv"
PHENO_PATH = TCGA_DIR / "TCGA_phenotype.tsv.gz"
MC3_PATH = TCGA_DIR / "mc3_nonsilent.xena.gz"
CACHE_PATH = TCGA_DIR / "tcga_rna_mc3_primary.npz"
OUT_PATH = ROOT / "outputs" / "tcga_results" / "tcga_summary.json"


class ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 512, drop: float = 0.35):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.block = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.GELU()
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.act(h + self.block(h))
        return self.head(h)


def _train_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    n_classes: int,
    seed: int,
    epochs: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Standardize strictly using train statistics
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd[sd < 1e-6] = 1.0
    Xtr_s = np.clip((X_tr - mu) / sd, -10.0, 10.0).astype(np.float32)
    Xva_s = np.clip((X_va - mu) / sd, -10.0, 10.0).astype(np.float32)
    Xte_s = np.clip((X_te - mu) / sd, -10.0, 10.0).astype(np.float32)

    ds = TensorDataset(torch.from_numpy(Xtr_s), torch.from_numpy(y_tr.astype(np.int64)))
    loader = DataLoader(ds, batch_size=256, shuffle=True, drop_last=False)

    model = ResidualMLP(Xtr_s.shape[1], n_classes, hidden=512, drop=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_loss = 1e9
    best_state = None
    Xva_t = torch.from_numpy(Xva_s).to(device)
    yva_t = torch.from_numpy(y_va.astype(np.int64)).to(device)

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(nn.functional.cross_entropy(model(Xva_t), yva_t).item())
        if va_loss < best_loss:
            best_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_va = torch.softmax(model(Xva_t), dim=1).cpu().numpy()
        p_te = torch.softmax(model(torch.from_numpy(Xte_s).to(device)), dim=1).cpu().numpy()
    return p_va, p_te


def _load_or_build_cache(top_pool_rna: int = 4000, top_pool_snv: int = 800) -> Dict[str, np.ndarray]:
    if CACHE_PATH.exists():
        print(f"Loading cached TCGA matrix from {CACHE_PATH}...", flush=True)
        d = np.load(CACHE_PATH, allow_pickle=True)
        return {k: d[k] for k in d.files}

    print("Parsing TCGA phenotype & filtering primary tumor samples...", flush=True)
    pheno = pd.read_csv(PHENO_PATH, sep="\t")
    pheno = pheno.dropna(subset=["sample", "_primary_disease"]).copy()
    pheno["sample15"] = pheno["sample"].astype(str).str[:15]
    pheno["patient12"] = pheno["sample"].astype(str).str[:12]
    # Keep primary solid (01) and primary blood (03) tumors only
    pheno["code"] = pheno["sample"].astype(str).str[13:15]
    pheno = pheno[pheno["code"].isin(["01", "03"])].copy()
    pheno = pheno.drop_duplicates(subset=["patient12"], keep="first").set_index("sample15")
    valid_samples15 = set(pheno.index)
    print(f"Unique primary tumor patients in phenotype: {len(valid_samples15)} ({pheno['_primary_disease'].nunique()} types)", flush=True)

    print("Reading TCGA PanCanAtlas RNA-seq header...", flush=True)
    with open(RNA_PATH, "r", encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
    rna_cols = header[1:]
    keep_col_idx = []
    keep_s15 = []
    seen_pat = set()
    for ci, cname in enumerate(rna_cols):
        s15 = cname.strip().strip('"')[:15]
        if s15 in valid_samples15:
            p12 = s15[:12]
            if p12 not in seen_pat:
                seen_pat.add(p12)
                keep_col_idx.append(ci + 1)
                keep_s15.append(s15)
    print(f"Matched RNA-seq primary tumor patients: {len(keep_s15)}", flush=True)

    # Read only matched columns to keep RAM low & fast
    rna_names = []
    rna_rows = []
    n_s = len(keep_s15)
    with open(RNA_PATH, "r", encoding="utf-8") as f:
        _ = f.readline()
        for line_i, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            g = parts[0].strip().strip('"').split("|")[0]
            if g in ("?", ""):
                continue
            vals = np.fromiter(
                (float(parts[j]) if parts[j] not in ("", "NA", "NaN", "nan") else np.nan for j in keep_col_idx),
                dtype=np.float32,
                count=n_s,
            )
            if np.isnan(vals).mean() > 0.15:
                continue
            if np.isnan(vals).any():
                med = np.nanmedian(vals)
                vals = np.where(np.isnan(vals), med, vals)
            vals = np.log2(np.maximum(vals, 0.0) + 1.0).astype(np.float32)
            rna_names.append(g)
            rna_rows.append(vals)
            if (line_i + 1) % 5000 == 0:
                print(f"  parsed {line_i + 1} genes...", flush=True)

    X_rna_all = np.vstack(rna_rows).T  # (N, G)
    # Keep top_pool_rna by overall variance just to shrink cache size (in-fold selection picks final K=1500)
    # Note: unsupervised variance pre-pool uses zero label info; in-fold top-K picks final features.
    g_var = X_rna_all.var(axis=0)
    top_idx = np.argsort(-g_var)[: min(top_pool_rna, X_rna_all.shape[1])]
    X_rna = X_rna_all[:, top_idx].astype(np.float32)
    rna_genes = np.array([rna_names[i] for i in top_idx], dtype=object)
    print(f"RNA-seq matrix ready: {X_rna.shape}", flush=True)

    labels = pheno.loc[keep_s15, "_primary_disease"].astype(str).to_numpy()
    patients = np.array([s[:12] for s in keep_s15], dtype=object)
    s15_arr = np.array(keep_s15, dtype=object)

    # Load MC3 somatic mutations aligned to keep_s15
    print("Loading MC3 nonsilent somatic mutations...", flush=True)
    mc3 = pd.read_csv(MC3_PATH, sep="\t", index_col=0, low_memory=False)
    mc3.columns = [c.strip().strip('"')[:15] for c in mc3.columns]
    mc3 = mc3.loc[:, ~mc3.columns.duplicated()]
    shared_cols = [s for s in keep_s15 if s in mc3.columns]
    has_snv = np.array([s in mc3.columns for s in keep_s15], dtype=bool)
    mc3_sub = mc3.reindex(columns=keep_s15).fillna(0.0).to_numpy(dtype=np.float32).T  # (N, G_mut)
    snv_freq = mc3_sub.sum(axis=0)
    top_snv_idx = np.argsort(-snv_freq)[: min(top_pool_snv, mc3_sub.shape[1])]
    X_snv = (mc3_sub[:, top_snv_idx] > 0).astype(np.float32)
    snv_genes = np.array(mc3.index[top_snv_idx].astype(str).tolist(), dtype=object)
    print(f"MC3 SNV matrix ready: {X_snv.shape} | samples with SNV={has_snv.sum()}/{len(has_snv)}", flush=True)

    np.savez_compressed(
        CACHE_PATH,
        X_rna=X_rna,
        rna_genes=rna_genes,
        X_snv=X_snv,
        snv_genes=snv_genes,
        has_snv=has_snv,
        labels=labels,
        patients=patients,
        sample_ids=s15_arr,
    )
    print(f"Cached to {CACHE_PATH}", flush=True)
    return {
        "X_rna": X_rna, "rna_genes": rna_genes,
        "X_snv": X_snv, "snv_genes": snv_genes, "has_snv": has_snv,
        "labels": labels, "patients": patients, "sample_ids": s15_arr,
    }


def _best_3way_blend(y_va: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray):
    best = (0.34, 0.33, 0.33)
    best_acc = -1.0
    for w1 in np.linspace(0.05, 0.75, 15):
        rem = 1.0 - w1
        for frac in np.linspace(0.0, 1.0, 11):
            w2 = rem * frac
            w3 = rem * (1.0 - frac)
            p = w1 * p1 + w2 * p2 + w3 * p3
            acc = float((p.argmax(axis=1) == y_va).mean())
            if acc > best_acc:
                best_acc = acc
                best = (float(w1), float(w2), float(w3))
    return best


def main(n_folds: int = 5, k_rna: int = 1200, k_snv: int = 300) -> None:
    t0 = time.time()
    d = _load_or_build_cache()
    X_rna_pool = d["X_rna"].astype(np.float32)
    X_snv_pool = d["X_snv"].astype(np.float32)
    has_snv = d["has_snv"].astype(bool)

    le = LabelEncoder()
    y = le.fit_transform(d["labels"])
    n_classes = len(le.classes_)
    print(f"TCGA PanCanAtlas: n={len(y)} unique patients, {n_classes} cancer types, CUDA={torch.cuda.is_available()}", flush=True)

    # 5-fold Stratified CV (1 sample per patient -> strictly patient-level!)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    model_names = [
        "LGBM_RNA_only",
        "LGBM_RNA_plus_SNV",
        "XGB_RNA_plus_SNV",
        "MLP_RNA_plus_SNV",
        "Ensemble_TCGA_multiomics",
    ]
    fold_metrics: Dict[str, List[Dict[str, float]]] = {m: [] for m in model_names}
    weights_used = []

    for fold, (tr_val, te) in enumerate(skf.split(X_rna_pool, y)):
        ft0 = time.time()
        seed = 42 + fold * 17
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        tr_rel, va_rel = next(sss.split(tr_val, y[tr_val]))
        tr, va = tr_val[tr_rel], tr_val[va_rel]
        y_tr, y_va, y_te = y[tr], y[va], y[te]

        # Strictly in-fold feature selection (train only!)
        r_var = X_rna_pool[tr].var(axis=0)
        r_idx = np.argsort(-r_var)[: min(k_rna, X_rna_pool.shape[1])]
        s_freq = X_snv_pool[tr].sum(axis=0)
        s_idx = np.argsort(-s_freq)[: min(k_snv, X_snv_pool.shape[1])]

        Xr_tr, Xr_va, Xr_te = X_rna_pool[tr][:, r_idx], X_rna_pool[va][:, r_idx], X_rna_pool[te][:, r_idx]
        Xm_tr = np.hstack([Xr_tr, X_snv_pool[tr][:, s_idx], has_snv[tr, None].astype(np.float32)])
        Xm_va = np.hstack([Xr_va, X_snv_pool[va][:, s_idx], has_snv[va, None].astype(np.float32)])
        Xm_te = np.hstack([Xr_te, X_snv_pool[te][:, s_idx], has_snv[te, None].astype(np.float32)])

        # 1. LightGBM RNA-only
        lgb_r = LGBMClassifier(
            objective="multiclass", num_class=n_classes, n_estimators=400,
            learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.35,
            reg_alpha=0.5, reg_lambda=1.5, random_state=seed, n_jobs=-1, verbose=-1,
        )
        lgb_r.fit(Xr_tr, y_tr)
        p_lr_te = lgb_r.predict_proba(Xr_te)
        fold_metrics["LGBM_RNA_only"].append(compute_classification_metrics(y_te, p_lr_te, rare_threshold=100))

        # 2. LightGBM RNA+SNV
        lgb_m = LGBMClassifier(
            objective="multiclass", num_class=n_classes, n_estimators=400,
            learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.35,
            reg_alpha=0.5, reg_lambda=1.5, random_state=seed + 1, n_jobs=-1, verbose=-1,
        )
        lgb_m.fit(Xm_tr, y_tr)
        p_lm_va = lgb_m.predict_proba(Xm_va)
        p_lm_te = lgb_m.predict_proba(Xm_te)
        fold_metrics["LGBM_RNA_plus_SNV"].append(compute_classification_metrics(y_te, p_lm_te, rare_threshold=100))

        # 3. XGBoost RNA+SNV (GPU)
        xgb_m = XGBClassifier(
            objective="multi:softprob", num_class=n_classes, n_estimators=400,
            learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.3,
            reg_alpha=0.5, reg_lambda=2.0, tree_method="hist",
            device="cuda" if torch.cuda.is_available() else "cpu",
            random_state=seed + 2, eval_metric="mlogloss", verbosity=0,
        )
        xgb_m.fit(Xm_tr, y_tr)
        p_xm_va = xgb_m.predict_proba(Xm_va)
        p_xm_te = xgb_m.predict_proba(Xm_te)
        fold_metrics["XGB_RNA_plus_SNV"].append(compute_classification_metrics(y_te, p_xm_te, rare_threshold=100))

        # 4. PyTorch Residual MLP RNA+SNV (GPU)
        p_nn_va, p_nn_te = _train_mlp(Xm_tr, y_tr, Xm_va, y_va, Xm_te, n_classes, seed=seed + 3, epochs=30)
        fold_metrics["MLP_RNA_plus_SNV"].append(compute_classification_metrics(y_te, p_nn_te, rare_threshold=100))

        # 5. Val-tuned ensemble (MLP + LGBM + XGB)
        w_nn, w_l, w_x = _best_3way_blend(y_va, p_nn_va, p_lm_va, p_xm_va)
        weights_used.append([w_nn, w_l, w_x])
        p_ens_te = w_nn * p_nn_te + w_l * p_lm_te + w_x * p_xm_te
        fold_metrics["Ensemble_TCGA_multiomics"].append(compute_classification_metrics(y_te, p_ens_te, rare_threshold=100))

        print(
            f"Fold {fold} ({time.time()-ft0:.1f}s) | "
            f"LGBM_RNA={fold_metrics['LGBM_RNA_only'][-1]['top1_acc']:.4f}/{fold_metrics['LGBM_RNA_only'][-1]['macro_f1']:.4f} | "
            f"LGBM+SNV={fold_metrics['LGBM_RNA_plus_SNV'][-1]['top1_acc']:.4f}/{fold_metrics['LGBM_RNA_plus_SNV'][-1]['macro_f1']:.4f} | "
            f"XGB+SNV={fold_metrics['XGB_RNA_plus_SNV'][-1]['top1_acc']:.4f}/{fold_metrics['XGB_RNA_plus_SNV'][-1]['macro_f1']:.4f} | "
            f"MLP+SNV={fold_metrics['MLP_RNA_plus_SNV'][-1]['top1_acc']:.4f}/{fold_metrics['MLP_RNA_plus_SNV'][-1]['macro_f1']:.4f} | "
            f"Ens={fold_metrics['Ensemble_TCGA_multiomics'][-1]['top1_acc']:.4f}/{fold_metrics['Ensemble_TCGA_multiomics'][-1]['macro_f1']:.4f}",
            flush=True,
        )

    summary = {
        "n_samples": int(len(y)),
        "n_classes": int(n_classes),
        "classes": le.classes_.tolist(),
        "k_rna": int(k_rna),
        "k_snv": int(k_snv),
        "elapsed_sec": round(time.time() - t0, 1),
        "fold_weights_mlp_lgb_xgb": weights_used,
        "cv_5fold_mean_std": {m: summarize_cv_folds(fold_metrics[m]) for m in model_names},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== TCGA PanCanAtlas 5-Fold Summary (mean ± std) ===", flush=True)
    for m in model_names:
        dd = summary["cv_5fold_mean_std"][m]
        print(
            f"{m:26s} | Top-1={dd['top1_acc']['mean']*100:.2f}%±{dd['top1_acc']['std']*100:.2f}% | "
            f"Top-3={dd['top3_acc']['mean']*100:.2f}% | "
            f"Macro-F1={dd['macro_f1']['mean']*100:.2f}%±{dd['macro_f1']['std']*100:.2f}% | "
            f"AUROC={dd['macro_auroc']['mean']*100:.2f}%",
            flush=True,
        )
    print(f"Saved: {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
