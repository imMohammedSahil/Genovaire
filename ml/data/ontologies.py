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

# Expanded fine-grained Reactome/KEGG/Hallmark cancer sub-pathways (32 pathways)
# for richer Pathway-to-Pathway Self-Attention crosstalk across 411-gene MSK-IMPACT.
EXPANDED_PATHWAYS: Dict[str, List[str]] = {
    "P53_SIGNALING": ["TP53", "MDM2", "MDM4", "ATM", "ATR", "CHEK1", "CHEK2", "CDKN1A", "BBC3", "PMAIP1", "TP63", "TP73"],
    "G1_S_CELL_CYCLE": ["CDKN2A", "CDKN2B", "CDKN2C", "CDKN1B", "CDK4", "CDK6", "CCND1", "CCND2", "CCND3", "CCNE1", "RB1", "E2F3", "FBXW7", "SKP2"],
    "PI3K_AKT": ["PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG", "PIK3R1", "PIK3R2", "PIK3R3", "PIK3C2G", "PTEN", "AKT1", "AKT2", "AKT3", "PDK1", "INPP4B", "FOXO1"],
    "MTOR_METABOLISM": ["MTOR", "RPTOR", "RICTOR", "TSC1", "TSC2", "STK11", "RHEB", "PPP2R1A", "FLCN", "VHL", "FH", "SDHA", "SDHB", "SDHC", "SDHD", "IDH1", "IDH2"],
    "ERBB_EGFR_RTK": ["EGFR", "ERBB2", "ERBB3", "ERBB4", "NRG1", "ERRFI1", "CBL", "GRB2"],
    "FGFR_PDGFR_RTK": ["FGFR1", "FGFR2", "FGFR3", "FGFR4", "PDGFRA", "PDGFRB", "KIT", "FLT1", "FLT3", "FLT4", "KDR", "CSF1R", "CSF3R"],
    "ALK_ROS1_RET_MET": ["ALK", "ROS1", "RET", "MET", "HGF", "NTRK1", "NTRK2", "NTRK3", "IGF1R", "EPHA3", "EPHA5", "EPHA7", "EPHB1", "AXL", "DDR2"],
    "RAS_RAF_MAPK": ["KRAS", "NRAS", "HRAS", "BRAF", "ARAF", "RAF1", "MAP2K1", "MAP2K2", "MAP2K4", "MAP3K1", "MAP3K13", "MAP3K14", "MAPK1", "MAPK3", "NF1", "RASA1", "PTPN11", "SOS1", "SPRED1", "RIT1", "RAC1"],
    "WNT_CANONICAL": ["APC", "CTNNB1", "AXIN1", "AXIN2", "GSK3B", "AMER1", "RNF43", "ZNRF3", "TCF7L2", "LEF1", "RSPO2", "FAT1", "FAT4", "LATS1", "LATS2"],
    "HIPPO_YAP": ["NF2", "LATS1", "LATS2", "SAV1", "STK3", "STK4", "YAP1", "WWTR1", "FAT1", "FAT4"],
    "TGFB_SMAD": ["SMAD2", "SMAD3", "SMAD4", "TGFBR1", "TGFBR2", "ACVR1", "ACVR1B", "ACVR2A", "BMPR1A"],
    "SWI_SNF_CHROMATIN": ["ARID1A", "ARID1B", "ARID2", "ARID5B", "SMARCA4", "SMARCA2", "SMARCB1", "SMARCD1", "PBRM1", "BCL7A"],
    "HISTONE_METHYLATION": ["KMT2A", "KMT2B", "KMT2C", "KMT2D", "SETD2", "NSD1", "NSD2", "NSD3", "EZH2", "EED", "SUZ12", "KDM5A", "KDM5C", "KDM6A", "DOT1L"],
    "HISTONE_ACETYLATION": ["CREBBP", "EP300", "KAT6A", "BRD4", "NCOR1", "BCOR", "BCORL1", "HDAC4"],
    "DNA_METHYLATION": ["DNMT1", "DNMT3A", "DNMT3B", "TET1", "TET2", "IDH1", "IDH2", "WT1", "ATRX", "DAXX", "ASXL1", "ASXL2"],
    "HR_REPAIR": ["BRCA1", "BRCA2", "PALB2", "RAD51", "RAD51B", "RAD51C", "RAD51D", "RAD50", "RAD52", "RAD54L", "BRIP1", "BARD1", "NBN", "MRE11", "BAP1", "CHEK2", "ATM", "ATR", "CDK12"],
    "MMR_HYPERMUT": ["MLH1", "MSH2", "MSH3", "MSH6", "PMS1", "PMS2", "POLE", "POLD1", "ERCC2", "ERCC3", "ERCC4", "ERCC5"],
    "FANCONI_REPAIR": ["FANCA", "FANCC", "FANCE", "FANCF", "FANCG", "FANCL", "MUTYH", "XPC", "RECQL4", "BLM"],
    "NOTCH_SIGNALING": ["NOTCH1", "NOTCH2", "NOTCH3", "NOTCH4", "FBXW7", "MAML1", "SPEN", "NCSTN"],
    "HEDGEHOG_SIGNALING": ["PTCH1", "SMO", "SUFU", "GLI1", "GLI2", "GLI3", "SHH"],
    "JAK_STAT": ["JAK1", "JAK2", "JAK3", "TYK2", "MPL", "STAT3", "STAT5B", "SOCS1", "CALR", "IL7R", "PTPRD", "PTPRT"],
    "NFKB_IMMUNE": ["MYD88", "CARD11", "TNFAIP3", "CD79A", "CD79B", "BTK", "SYK", "TRAF3", "TRAF7", "CYLD", "NFKBIA", "REL", "B2M", "HLA-A", "HLA-B", "CD274", "PDCD1LG2"],
    "APOPTOSIS_SURVIVAL": ["BCL2", "BCL2L1", "BCL2L11", "MCL1", "BAX", "CASP8", "FAS", "XIAP", "BIRC3", "PARP1", "MDM2", "TP53"],
    "ANDROGEN_PROSTATE": ["AR", "FOXA1", "SPOP", "NKX3-1", "TMPRSS2", "ERG", "ETV1", "ETV4", "ZFHX3", "NCOR1", "NCOR2"],
    "ESTROGEN_BREAST": ["ESR1", "GATA3", "FOXA1", "CDH1", "TBX3", "CBFB", "MAP3K1", "PIK3CA", "ERBB2", "CCND1", "ZNF703", "FGFR1"],
    "HEMATOPOIETIC_TF": ["RUNX1", "CEBPA", "PAX5", "IKZF1", "GATA1", "GATA2", "SPI1", "NPM1", "FLT3", "BCL6", "PRDM1", "IRF4", "MEF2B", "ETV6", "MYB", "PHF6", "TAL1"],
    "MYC_PLURIPOTENCY": ["MYC", "MYCN", "MYCL", "MAX", "MGA", "SOX2", "SOX9", "SOX17", "OCT4", "KLF4", "TERT", "RPL5"],
    "OXIDATIVE_STRESS": ["NFE2L2", "KEAP1", "CUL3", "TXNIP", "HIF1A", "EPAS1", "VHL"],
    "SPLICING_RNA": ["SF3B1", "SRSF2", "U2AF1", "ZRSR2", "RBM10", "DICER1", "DROSHA", "DIS3", "XPO1"],
    "CELL_ADHESION_EMT": ["CDH1", "CTNNA1", "CTNNB1", "PTEN", "RHOB", "RHOA", "GNAQ", "GNA11", "GNAS", "ZEB1", "TWIST1", "SNAI1", "KRT"],
    "TELOMERE_CHROMOSOME": ["TERT", "ATRX", "DAXX", "STAG2", "SMC1A", "SMC3", "RAD21", "PDS5B", "CTCF", "POT1"],
    "ANGIOGENESIS_TUMOR": ["VEGFA", "KDR", "FLT1", "FLT4", "VHL", "HIF1A", "EPAS1", "TEK", "PDGFRB", "FGFR1", "FGFR2"],
    "UBIQUITIN_PROTEASOME": ["FBXW7", "SPOP", "VHL", "KEAP1", "CUL3", "BAP1", "USP9X", "CYLD", "RNF43", "ZNRF3", "MDM2", "CBL", "ITCH"],
    "GPCR_GPROTEIN": ["GNAS", "GNAQ", "GNA11", "GNA13", "CXCR4", "TSHR", "SMO", "LPHN3", "GRM3"],
    "METABOLIC_MISC": ["IDH1", "IDH2", "FH", "SDHA", "SDHB", "SDHC", "SDHD", "MDH2", "PKM", "MTOR", "TSC1", "TSC2", "STK11"],
    "GLIO_NEURO_DEV": ["CIC", "FUBP1", "IDH1", "IDH2", "ATRX", "H3-3A", "H3C2", "H3C3", "BCOR", "NF1", "NF2", "TSC1", "TSC2", "PTCH1", "SUFU", "BRAF"],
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
    expanded: bool = False,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Build bipartite Gene-to-Pathway incidence matrix H (G x P).

    Returns:
        H: float32 array of shape (G, P) with 1.0 where gene g belongs to pathway p.
        pathway_names: list of P pathway names.
        annotated_mask: float32 array of shape (G,) indicating genes in >=1 pathway.
    """
    if gmt_path is not None and gmt_path.exists():
        raw_pathways = load_gmt(gmt_path)
    elif expanded:
        raw_pathways = EXPANDED_PATHWAYS
    else:
        raw_pathways = CURATED_PATHWAYS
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
