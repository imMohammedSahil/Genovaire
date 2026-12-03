"""Phase 0 audit of raw TCGA and OncoNPC datasets."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
tcga_path = ROOT / "database/raw/tcga-mutations-part1.txt"
types_path = ROOT / "database/raw/tcga-tumor-types.csv"
cup_path = ROOT / "database/raw/onconpc_processed_cups_data.csv"

print("=== 1. TCGA Mutations ===")
tcga = pd.read_csv(tcga_path, sep="\t", low_memory=False)
gene_cols = [c for c in tcga.columns if c not in ("STUDY_ID", "SAMPLE_ID")]
tcga["cancer_type"] = tcga["STUDY_ID"].str.split("_").str[0].str.upper()
tcga["patient_id"] = tcga["SAMPLE_ID"].str.slice(0, 12)
print(f"Shape: {tcga.shape} | Genes: {len(gene_cols)}")
print(f"Unique samples: {tcga['SAMPLE_ID'].nunique()} | Unique patients: {tcga['patient_id'].nunique()}")
print(f"Cancer types ({tcga['cancer_type'].nunique()}):")
print(tcga["cancer_type"].value_counts().to_string())

mut_rate = (tcga[gene_cols] != "WT").mean().mean()
print(f"Overall non-WT rate: {mut_rate:.4f}")

print("\n=== 2. OncoNPC CUP ===")
cup = pd.read_csv(cup_path, low_memory=False)
cup_genes = [c for c in cup.columns if not c.endswith(" CNA") and not c.startswith("SBS") and c not in ("RANDID", "Sex", "Age")]
overlap = sorted(set(gene_cols) & set(cup_genes))
print(f"Shape: {cup.shape} | Candidate gene cols: {len(cup_genes)} | Overlap with TCGA: {len(overlap)}")
print(f"Sample overlap genes: {overlap[:15]}")
