"""Gene-to-Pathway ontology loader (GMT files or curated cancer hallmark fallback)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Curated Reactome / Hallmark cancer pathways mapped to canonical HGNC symbols
CURATED_PATHWAYS: Dict[str, List[str]] = {
    "TP53_CELL_CYCLE": ["TP53", "CDKN2A", "RB1", "ATM", "CHEK2", "MDM2", "CCND1", "CDK4", "FBXW7"],
    "PI3K_AKT_MTOR": ["PIK3CA", "PIK3R1", "PTEN", "AKT1", "AKT2", "MTOR", "TSC1", "TSC2", "STK11", "PPP2R1A"],
    "RTK_RAS_MAPK": ["EGFR", "ERBB2", "ERBB3", "FGFR2", "FGFR3", "MET", "ALK", "RET", "KIT", "PDGFRA", "FLT3", "KRAS", "NRAS", "HRAS", "BRAF", "MAP2K1", "MAP3K1", "NF1", "PTPN11", "SOS1"],
    "WNT_BETA_CATENIN": ["APC", "CTNNB1", "AXIN1", "AMER1", "RNF43", "ZNRF3"],
    "TGFB_SMAD": ["SMAD2", "SMAD4", "ACVR1", "TGFBR2"],
    "CHROMATIN_REMODELING": ["ARID1A", "ARID1B", "ARID2", "SMARCA4", "SMARCB1", "PBRM1", "KMT2D", "KMT2A", "KMT2C", "SETD2", "KDM5C", "KDM6A", "CREBBP", "EP300", "EZH2", "ATRX", "DAXX", "BAP1", "ASXL1", "DNMT3A", "TET2", "IDH1", "IDH2"],
    "DNA_DAMAGE_REPAIR": ["BRCA1", "BRCA2", "MLH1", "MSH2", "MSH6", "PMS2", "POLE", "POLD1", "PALB2", "ATM", "ATR", "BAP1"],
    "NOTCH_HEDGEHOG": ["NOTCH1", "NOTCH2", "PTCH1", "SMO", "SUFU"],
    "JAK_STAT_IMMUNE": ["JAK1", "JAK2", "JAK3", "MPL", "SOCS1", "TNFAIP3", "MYD88", "CARD11", "BCL2", "PRDM1"],
    "TRANSCRIPTION_HORMONE": ["AR", "ESR1", "FOXA1", "FOXL2", "GATA3", "SPOP", "MEN1", "PAX5", "CEBPA", "RUNX1", "NPM1", "MED12", "CIC", "NFE2L2", "KEAP1"],
}


def load_gmt(gmt_path: Path) -> Dict[str, List[str]]:
    """Parse a standard MSigDB/Reactome GMT file into {pathway_name: [genes]}."""
    pathways: Dict[str, List[str]] = {}
    with gmt_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                pathways[parts[0].strip()] = [g.strip().upper() for g in parts[2:] if g.strip()]
    return pathways


def build_pathway_incidence(
    genes: Sequence[str],
    gmt_path: Path | None = None,
    min_genes_per_pathway: int = 2,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Build bipartite Gene-to-Pathway incidence matrix H (G x P).

    Returns:
        H: float32 array of shape (G, P) with 1.0 where gene g belongs to pathway p.
        pathway_names: list of P pathway names.
        annotated_mask: float32 array of shape (G,) indicating genes in >=1 pathway.
    """
    raw_pathways = load_gmt(gmt_path) if (gmt_path is not None and gmt_path.exists()) else CURATED_PATHWAYS
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}

    kept_names: List[str] = []
    cols: List[np.ndarray] = []
    for pname, pgenes in raw_pathways.items():
        col = np.zeros(len(genes), dtype=np.float32)
        for g in pgenes:
            idx = gene_to_idx.get(g.upper())
            if idx is not None:
                col[idx] = 1.0
        if col.sum() >= min_genes_per_pathway:
            kept_names.append(pname)
            cols.append(col)

    H = np.stack(cols, axis=1).astype(np.float32) if cols else np.zeros((len(genes), 1), dtype=np.float32)
    annotated_mask = (H.sum(axis=1) > 0).astype(np.float32)
    return H, kept_names, annotated_mask
