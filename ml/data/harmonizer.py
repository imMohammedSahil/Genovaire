"""HGNC gene symbol normalization and somatic variant parsing."""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Canonical HGNC alias map covering common legacy symbols in TCGA / OncoNPC / MSK-IMPACT
HGNC_ALIASES: Dict[str, str] = {
    "MLL2": "KMT2D",
    "MLL": "KMT2A",
    "MLL3": "KMT2C",
    "PARK2": "PRKN",
    "WHSC1": "NSD2",
    "WHSC1L1": "NSD3",
    "TCEB1": "ELOC",
    "FAM46C": "TENT5C",
    "FAM175A": "ABRAXAS1",
    "HIST1H3B": "H3C2",
    "HIST1H3C": "H3C3",
    "H3F3A": "H3-3A",
    "H3F3B": "H3-3B",
    "MRE11A": "MRE11",
    "PAK7": "PAK5",
    "PVRL4": "NECTIN4",
    "RFWD2": "COP1",
    "GNB2L1": "RACK1",
    "C10ORF54": "VSIR",
    "GPR124": "ADGRA2",
    "KIAA1804": "MAP3K21",
    "MINA": "RIOX2",
}


def normalize_gene_symbol(symbol: str) -> str:
    """Normalize a gene symbol to its canonical HGNC uppercase symbol."""
    clean = symbol.strip().upper()
    return HGNC_ALIASES.get(clean, clean)


def normalize_gene_list(genes: List[str]) -> Tuple[List[str], float]:
    """Normalize a list of gene symbols and return (normalized_list, mapping_rate)."""
    if not genes:
        return [], 0.0
    normalized = [normalize_gene_symbol(g) for g in genes]
    valid = sum(1 for g in normalized if bool(re.match(r"^[A-Z0-9-]+$", g)))
    return normalized, valid / len(genes)


def parse_tcga_cell(val: object, mode: str = "binary") -> float:
    """Convert a TCGA mutation cell ('WT', 'Q678*', 'E542K E1012Q') to numeric."""
    if pd.isna(val):
        return 0.0
    s = str(val).strip()
    if s == "" or s.upper() == "WT":
        return 0.0
    if mode == "count":
        return float(len(s.split()))
    return 1.0


def load_tcga_dataset(
    tcga_path: str,
    mode: str = "binary",
    min_class_samples: int = 10,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """Load TCGA mutation table into (X_df, y_series, patient_ids, canonical_genes).

    Returns:
        X_df: DataFrame (N x G) of numeric mutation values.
        y_series: Series of cancer type abbreviations.
        patient_ids: Series of 12-char TCGA patient barcodes.
        canonical_genes: List of HGNC-normalized gene names.
    """
    df = pd.read_csv(tcga_path, sep="\t", low_memory=False)
    raw_genes = [c for c in df.columns if c not in ("STUDY_ID", "SAMPLE_ID")]
    canonical_genes, _ = normalize_gene_list(raw_genes)

    y = df["STUDY_ID"].str.split("_").str[0].str.upper()
    patient_id = df["SAMPLE_ID"].str.slice(0, 12)

    # Filter rare classes below threshold if configured
    counts = y.value_counts()
    keep_classes = counts[counts >= min_class_samples].index
    mask = y.isin(keep_classes)
    df = df.loc[mask].reset_index(drop=True)
    y = y.loc[mask].reset_index(drop=True)
    patient_id = patient_id.loc[mask].reset_index(drop=True)

    # Vectorized conversion: non-WT and non-null -> 1 (or token count)
    gene_block = df[raw_genes].copy()
    if mode == "count":
        X_arr = np.column_stack([
            gene_block[c].map(lambda v: parse_tcga_cell(v, mode="count")).to_numpy(dtype=np.float32)
            for c in raw_genes
        ])
    else:
        X_arr = (
            gene_block.notna() & (gene_block.astype(str).apply(lambda s: s.str.strip().str.upper()) != "WT")
        ).to_numpy(dtype=np.float32)

    X_df = pd.DataFrame(X_arr, columns=canonical_genes)
    # Deduplicate any merged HGNC aliases by taking max
    if X_df.columns.duplicated().any():
        X_df = X_df.T.groupby(level=0).max().T
        canonical_genes = list(X_df.columns)

    return X_df, y, patient_id, canonical_genes


def load_msk_impact_dataset(
    msk_dir: str,
    min_class_samples: int = 50,
    exclude_cup: bool = True,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series, List[str]]:
    """Load MSK-IMPACT 2017 MAF + clinical sample metadata.

    Returns:
        X_df: Binary mutation matrix (N x G) over all canonical HGNC genes in MAF.
        y_series: Primary cancer type (`CANCER_TYPE`).
        patient_ids: Patient IDs (`PATIENT_ID`) for strict group splitting.
        sample_types: `SAMPLE_TYPE` (Primary vs Metastasis).
        canonical_genes: List of HGNC-normalized gene names.
    """
    from pathlib import Path

    base = Path(msk_dir)
    clin = pd.read_csv(base / "data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    clin = clin.dropna(subset=["SAMPLE_ID", "PATIENT_ID", "CANCER_TYPE"]).copy()
    if exclude_cup:
        clin = clin[~clin["CANCER_TYPE"].str.contains("Unknown Primary|Cancer of Unknown", case=False, na=False)]

    counts = clin["CANCER_TYPE"].value_counts()
    keep = counts[counts >= min_class_samples].index
    clin = clin[clin["CANCER_TYPE"].isin(keep)].reset_index(drop=True)

    maf = pd.read_csv(
        base / "data_mutations.txt",
        sep="\t",
        comment="#",
        usecols=["Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification"],
        low_memory=False,
    )
    maf = maf[maf["Variant_Classification"] != "Silent"].copy()
    maf["Hugo_Symbol"] = maf["Hugo_Symbol"].astype(str).map(normalize_gene_symbol)

    # Filter to clinical samples
    sample_set = set(clin["SAMPLE_ID"])
    maf = maf[maf["Tumor_Sample_Barcode"].isin(sample_set)]

    # Build binary sample x gene matrix
    maf["val"] = 1.0
    mat = maf.pivot_table(
        index="Tumor_Sample_Barcode",
        columns="Hugo_Symbol",
        values="val",
        aggfunc="max",
        fill_value=0.0,
    )
    mat = mat.reindex(clin["SAMPLE_ID"]).fillna(0.0).astype(np.float32)
    canonical_genes = list(mat.columns)

    return (
        mat.reset_index(drop=True),
        clin["CANCER_TYPE"].reset_index(drop=True),
        clin["PATIENT_ID"].reset_index(drop=True),
        clin["SAMPLE_TYPE"].fillna("Unknown").reset_index(drop=True),
        canonical_genes,
    )


def _parse_cup_sample_ids(msk_dir: str) -> List[str]:
    """Parse sample IDs from case_lists/case_list_Cancer_of_Unknown_Primary.txt."""
    from pathlib import Path

    cup_file = Path(msk_dir) / "case_lists" / "case_list_Cancer_of_Unknown_Primary.txt"
    if not cup_file.exists():
        return []
    for line in cup_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("case_list_ids:"):
            raw = line.split(":", 1)[1].strip()
            return [tok.strip() for tok in raw.split("\t") if tok.strip()]
    return []


def _build_modalities_for_samples(
    base_dir: str,
    sample_ids: List[str],
    canonical_genes: List[str],
) -> Dict[str, np.ndarray]:
    """Build aligned (X_mut, M_mut, X_cna, M_cna, X_sv, M_sv) arrays for sample_ids."""
    from pathlib import Path

    base = Path(base_dir)
    n_samples = len(sample_ids)
    n_genes = len(canonical_genes)
    sample_set = set(sample_ids)
    sample_to_idx = {s: i for i, s in enumerate(sample_ids)}
    gene_to_idx = {g: j for j, g in enumerate(canonical_genes)}

    # 1. Mutations (SNV/Indel)
    X_mut = np.zeros((n_samples, n_genes), dtype=np.float32)
    M_mut = np.ones((n_samples, n_genes), dtype=np.float32)
    maf = pd.read_csv(
        base / "data_mutations.txt",
        sep="\t",
        comment="#",
        usecols=["Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification"],
        low_memory=False,
    )
    maf = maf[maf["Variant_Classification"] != "Silent"]
    maf = maf[maf["Tumor_Sample_Barcode"].isin(sample_set)].copy()
    if not maf.empty:
        maf["Hugo_Symbol"] = maf["Hugo_Symbol"].astype(str).map(normalize_gene_symbol)
        maf = maf[maf["Hugo_Symbol"].isin(gene_to_idx)]
        si = maf["Tumor_Sample_Barcode"].map(sample_to_idx).to_numpy(dtype=np.int64)
        gi = maf["Hugo_Symbol"].map(gene_to_idx).to_numpy(dtype=np.int64)
        X_mut[si, gi] = 1.0

    # 2. Copy Number Alterations (CNA): discrete GISTIC {-2..+2} scaled to [-1, 1]
    X_cna = np.zeros((n_samples, n_genes), dtype=np.float32)
    M_cna = np.zeros((n_samples, n_genes), dtype=np.float32)
    cna_path = base / "data_cna.txt"
    if cna_path.exists():
        cna_df = pd.read_csv(cna_path, sep="\t", comment="#", low_memory=False)
        if "Hugo_Symbol" in cna_df.columns:
            cna_df["Hugo_Symbol"] = cna_df["Hugo_Symbol"].astype(str).map(normalize_gene_symbol)
            cna_df = cna_df.drop(columns=["Entrez_Gene_Id"], errors="ignore")
            cna_df = cna_df.groupby("Hugo_Symbol", as_index=True).max()
            present_samples = [s for s in sample_ids if s in cna_df.columns]
            present_genes = [g for g in canonical_genes if g in cna_df.index]
            if present_samples and present_genes:
                sub = cna_df.loc[present_genes, present_samples].to_numpy(dtype=np.float32)
                s_idx = np.array([sample_to_idx[s] for s in present_samples], dtype=np.int64)
                g_idx = np.array([gene_to_idx[g] for g in present_genes], dtype=np.int64)
                obs = ~np.isnan(sub)
                clean = np.clip(np.where(obs, sub, 0.0) / 2.0, -1.0, 1.0).astype(np.float32)
                # Transpose to (len(present_samples), len(present_genes))
                X_cna[np.ix_(s_idx, g_idx)] = clean.T
                M_cna[np.ix_(s_idx, g_idx)] = obs.T.astype(np.float32)

    # 3. Structural Variants (SV / Fusions)
    X_sv = np.zeros((n_samples, n_genes), dtype=np.float32)
    M_sv = np.zeros((n_samples, n_genes), dtype=np.float32)
    sv_path = base / "data_sv.txt"
    if sv_path.exists():
        sv_cols = ["Sample_Id", "Site1_Hugo_Symbol", "Site2_Hugo_Symbol"]
        sv_df = pd.read_csv(sv_path, sep="\t", comment="#", usecols=lambda c: c in sv_cols, low_memory=False)
        if "Sample_Id" in sv_df.columns:
            # Mark all cohort samples as assayed for SV (MSK-IMPACT reports somatic SVs)
            M_sv[:] = 1.0
            sv_df = sv_df[sv_df["Sample_Id"].isin(sample_set)].copy()
            for col in ("Site1_Hugo_Symbol", "Site2_Hugo_Symbol"):
                if col in sv_df.columns:
                    sub = sv_df[["Sample_Id", col]].dropna()
                    if not sub.empty:
                        genes_norm = sub[col].astype(str).map(normalize_gene_symbol)
                        keep = genes_norm.isin(gene_to_idx)
                        if keep.any():
                            si = sub.loc[keep, "Sample_Id"].map(sample_to_idx).to_numpy(dtype=np.int64)
                            gi = genes_norm.loc[keep].map(gene_to_idx).to_numpy(dtype=np.int64)
                            X_sv[si, gi] = 1.0

    return {
        "X_mut": X_mut,
        "M_mut": M_mut,
        "X_cna": X_cna,
        "M_cna": M_cna,
        "X_sv": X_sv,
        "M_sv": M_sv,
    }


def load_msk_impact_multimodal(
    msk_dir: str,
    min_class_samples: int = 50,
    exclude_cup: bool = True,
) -> Dict[str, object]:
    """Load MSK-IMPACT 2017 with Mutation, CNA, and SV channels + separate masks."""
    from pathlib import Path

    base = Path(msk_dir)
    clin = pd.read_csv(base / "data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    clin = clin.dropna(subset=["SAMPLE_ID", "PATIENT_ID", "CANCER_TYPE"]).copy()
    if exclude_cup:
        clin = clin[~clin["CANCER_TYPE"].str.contains("Unknown Primary|Cancer of Unknown", case=False, na=False)]

    counts = clin["CANCER_TYPE"].value_counts()
    keep = counts[counts >= min_class_samples].index
    clin = clin[clin["CANCER_TYPE"].isin(keep)].reset_index(drop=True)

    # Canonical gene universe from non-silent MAF mutations (same ordering as v1)
    maf_genes = pd.read_csv(
        base / "data_mutations.txt",
        sep="\t",
        comment="#",
        usecols=["Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification"],
        low_memory=False,
    )
    maf_genes = maf_genes[
        (maf_genes["Variant_Classification"] != "Silent")
        & (maf_genes["Tumor_Sample_Barcode"].isin(set(clin["SAMPLE_ID"])))
    ]
    canonical_genes = sorted(set(maf_genes["Hugo_Symbol"].astype(str).map(normalize_gene_symbol)))

    sample_ids = clin["SAMPLE_ID"].astype(str).tolist()
    mods = _build_modalities_for_samples(msk_dir, sample_ids, canonical_genes)

    return {
        **mods,
        "sample_ids": sample_ids,
        "y_raw": clin["CANCER_TYPE"].reset_index(drop=True),
        "patient_ids": clin["PATIENT_ID"].reset_index(drop=True),
        "sample_types": clin["SAMPLE_TYPE"].fillna("Unknown").reset_index(drop=True),
        "genes": canonical_genes,
    }


def load_msk_cup_cohort(
    msk_dir: str,
    canonical_genes: List[str],
) -> Dict[str, object]:
    """Load real-world MSK-IMPACT CUP cohort aligned to canonical_genes."""
    sample_ids = _parse_cup_sample_ids(msk_dir)
    if not sample_ids:
        raise FileNotFoundError(f"No CUP sample IDs found in {msk_dir}/case_lists/")
    mods = _build_modalities_for_samples(msk_dir, sample_ids, canonical_genes)
    return {
        **mods,
        "sample_ids": sample_ids,
        "genes": canonical_genes,
    }
