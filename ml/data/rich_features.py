"""Rich zero-leakage multimodal feature extractor for MSK-IMPACT 2017 (Genovaire v3).

Extracts strictly legitimate genomic + pre-diagnosis clinical features:
- Gene-level SNV binary & mutation counts (411 genes)
- Gene-level discrete CNA (411 genes, NaN-aware) + total amp/del/gain/loss counts
- Global TMB (nonsynonymous + silent), variant classification counts, variant type counts
- 6-class pyrimidine-normalized SBS mutation spectrum (C>A, C>G, C>T, T>A, T>C, T>G)
- Tumor VAF summary stats (mean, std, max, median, q25, q75)
- Copy-number segment features from `data_cna_hg19.seg`:
    FGA (Fraction Genome Altered), segment counts, |seg.mean| stats,
    and per-chromosome (1..22, X) gain/loss burden (46 features)
- SV burden + SV class counts (DELETION, DUPLICATION, INVERSION, TRANSLOCATION)
- Safe pre-diagnosis clinical covariates: SEX (optional), TUMOR_PURITY,
  TMB_NONSYNONYMOUS (explicitly NO ONCOTREE_CODE, PRIMARY_SITE, METASTATIC_SITE, OS_*)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ml.data.harmonizer import normalize_gene_symbol

# Pyrimidine-normalized 6-class SBS mapping (classic smoking/UV/MMR/APOBEC signatures)
_COMPLEMENT = str.maketrans("ACGT", "TGCA")
SBS_CLASSES = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
SBS_TO_IDX = {k: i for i, k in enumerate(SBS_CLASSES)}


def _normalize_sbs(ref: str, alt: str) -> int:
    if len(ref) != 1 or len(alt) != 1 or ref == alt:
        return -1
    if ref not in "ACGT" or alt not in "ACGT":
        return -1
    if ref in ("A", "G"):
        ref = ref.translate(_COMPLEMENT)
        alt = alt.translate(_COMPLEMENT)
    return SBS_TO_IDX.get(f"{ref}>{alt}", -1)


# Standard GRCh37/hg19 centromere midpoint positions (bp) for p/q arm CNA
_HG19_CENTROMERE = {
    "1": 123_400_000, "2": 93_900_000, "3": 90_900_000, "4": 50_000_000,
    "5": 48_800_000, "6": 59_800_000, "7": 60_100_000, "8": 45_200_000,
    "9": 43_000_000, "10": 39_800_000, "11": 53_400_000, "12": 35_500_000,
    "13": 17_700_000, "14": 17_200_000, "15": 19_000_000, "16": 36_800_000,
    "17": 25_100_000, "18": 18_500_000, "19": 26_200_000, "20": 28_100_000,
    "21": 12_000_000, "22": 15_000_000, "X": 61_000_000,
}


def build_msk_v3_tabular_features(
    msk_dir: str,
    sample_ids: List[str],
    patient_ids: List[str],
    canonical_genes: List[str],
    X_mut_bin: np.ndarray,
    M_mut: np.ndarray,
    X_cna: np.ndarray,
    M_cna: np.ndarray,
    X_sv: np.ndarray,
    include_sex: bool = True,
    include_smoking: bool = False,
    forced_sv_genes: List[str] | None = None,
    forced_mh_genes: List[str] | None = None,
    drop_depth_proxies: bool = False,
    include_hotspots: bool = False,
    hotspot_min_count: int = 15,
    forced_hotspots: List[str] | None = None,
    include_arm_cna: bool = False,
) -> Tuple[np.ndarray, List[str]]:
    """Build full rich tabular feature matrix (N x F) aligned strictly to `sample_ids`."""
    base = Path(msk_dir)
    n = len(sample_ids)
    sample_set = set(sample_ids)
    s2i = {s: i for i, s in enumerate(sample_ids)}
    g2i = {g: j for j, g in enumerate(canonical_genes)}

    blocks: List[np.ndarray] = []
    feat_names: List[str] = []

    # 1. Gene-level SNV (NaN where unobserved) & CNA (NaN where unobserved)
    snv_mat = X_mut_bin.astype(np.float32, copy=True)
    snv_mat[M_mut == 0] = np.nan
    blocks.append(snv_mat)
    feat_names.extend([f"snv_{g}" for g in canonical_genes])

    cna_mat = X_cna.astype(np.float32, copy=True)
    cna_mat[M_cna == 0] = np.nan
    blocks.append(cna_mat)
    feat_names.extend([f"cna_{g}" for g in canonical_genes])

    # 2. CNA summary counts per sample
    cna_valid = M_cna > 0
    cna_amp = ((X_cna >= 0.99) & cna_valid).sum(axis=1).astype(np.float32)
    cna_gain = ((X_cna > 0.25) & (X_cna < 0.99) & cna_valid).sum(axis=1).astype(np.float32)
    cna_del = ((X_cna <= -0.99) & cna_valid).sum(axis=1).astype(np.float32)
    cna_loss = ((X_cna < -0.25) & (X_cna > -0.99) & cna_valid).sum(axis=1).astype(np.float32)
    cna_abs_sum = (np.abs(X_cna) * cna_valid).sum(axis=1).astype(np.float32)
    cna_summary = np.column_stack([cna_amp, cna_gain, cna_del, cna_loss, cna_abs_sum])
    blocks.append(cna_summary)
    feat_names.extend(["cna_amp_cnt", "cna_gain_cnt", "cna_del_cnt", "cna_loss_cnt", "cna_abs_sum"])

    # 3. Gene-level SV (keep only top recurrent SV genes to avoid sparse noise bloat)
    if forced_sv_genes is not None:
        top_sv_idx = np.array([g2i[g] for g in forced_sv_genes if g in g2i], dtype=np.int64)
    else:
        sv_freq = (X_sv > 0).sum(axis=0)
        top_sv_idx = np.where(sv_freq >= 10)[0]
    if len(top_sv_idx) > 0:
        blocks.append(X_sv[:, top_sv_idx].astype(np.float32))
        feat_names.extend([f"sv_{canonical_genes[j]}" for j in top_sv_idx])

    # 4. Rich MAF features: per-gene mutation count, variant classes, types, SBS spectrum, VAF stats
    maf_cols = [
        "Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification",
        "Variant_Type", "Reference_Allele", "Tumor_Seq_Allele2",
        "t_ref_count", "t_alt_count", "HGVSp_Short", "cDNA_change",
    ]
    maf = pd.read_csv(
        base / "data_mutations.txt",
        sep="\t",
        comment="#",
        usecols=lambda c: c in maf_cols,
        low_memory=False,
    )
    maf = maf[maf["Tumor_Sample_Barcode"].isin(sample_set)].copy()
    si_all = maf["Tumor_Sample_Barcode"].map(s2i).to_numpy(dtype=np.int64)

    # Nonsynonymous vs silent counts + total TMB
    is_silent = (maf["Variant_Classification"] == "Silent").to_numpy()
    silent_cnt = np.bincount(si_all[is_silent], minlength=n).astype(np.float32)
    nonsil_cnt = np.bincount(si_all[~is_silent], minlength=n).astype(np.float32)
    total_cnt = silent_cnt + nonsil_cnt
    silent_ratio = silent_cnt / np.maximum(total_cnt, 1.0)
    blocks.append(np.column_stack([np.log1p(nonsil_cnt), np.log1p(silent_cnt), np.log1p(total_cnt), silent_ratio]))
    feat_names.extend(["log_nonsil_cnt", "log_silent_cnt", "log_total_mut", "silent_ratio"])

    # Gene mutation count matrix (log1p, only nonsilent)
    maf_ns = maf.loc[~is_silent].copy()
    maf_ns["Hugo_Symbol"] = maf_ns["Hugo_Symbol"].astype(str).map(normalize_gene_symbol)
    in_g = maf_ns["Hugo_Symbol"].isin(g2i)
    mut_cnt = np.zeros((n, len(canonical_genes)), dtype=np.float32)
    if in_g.any():
        si_g = maf_ns.loc[in_g, "Tumor_Sample_Barcode"].map(s2i).to_numpy(dtype=np.int64)
        gi_g = maf_ns.loc[in_g, "Hugo_Symbol"].map(g2i).to_numpy(dtype=np.int64)
        np.add.at(mut_cnt, (si_g, gi_g), 1.0)
    # Append multi-hit indicator (>=2 mutations in same gene — classic tumor suppressor signature!)
    multi_hit_cnt = (mut_cnt >= 2).sum(axis=1).astype(np.float32)
    # Only include genes with >=15 multi-hits to stay compact (or align to forced list)
    if forced_mh_genes is not None:
        mh_genes = np.array([g2i[g] for g in forced_mh_genes if g in g2i], dtype=np.int64)
    else:
        mh_genes = np.where((mut_cnt >= 2).sum(axis=0) >= 15)[0]
    if len(mh_genes) > 0:
        blocks.append((mut_cnt[:, mh_genes] >= 2).astype(np.float32))
        feat_names.extend([f"mh_{canonical_genes[j]}" for j in mh_genes])
    blocks.append(multi_hit_cnt[:, None])
    feat_names.append("total_multi_hit_genes")

    # Variant Classification counts + fractions
    vc_cats = [
        "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del",
        "Frame_Shift_Ins", "Splice_Site", "In_Frame_Del", "In_Frame_Ins",
        "5'Flank", "Silent", "Nonstop_Mutation",
    ]
    vc_mat = np.zeros((n, len(vc_cats)), dtype=np.float32)
    vc_series = maf["Variant_Classification"].astype(str)
    for k, vc in enumerate(vc_cats):
        m_vc = (vc_series == vc).to_numpy()
        if m_vc.any():
            vc_mat[:, k] = np.bincount(si_all[m_vc], minlength=n).astype(np.float32)
    vc_frac = vc_mat / np.maximum(vc_mat.sum(axis=1, keepdims=True), 1.0)
    blocks.append(np.hstack([np.log1p(vc_mat), vc_frac]))
    feat_names.extend([f"log_vc_{c}" for c in vc_cats] + [f"frac_vc_{c}" for c in vc_cats])

    # Variant Type counts (SNP, DEL, INS, DNP, etc.)
    vt_cats = ["SNP", "DEL", "INS", "DNP", "ONP"]
    vt_mat = np.zeros((n, len(vt_cats)), dtype=np.float32)
    vt_series = maf["Variant_Type"].astype(str)
    for k, vt in enumerate(vt_cats):
        m_vt = (vt_series == vt).to_numpy()
        if m_vt.any():
            vt_mat[:, k] = np.bincount(si_all[m_vt], minlength=n).astype(np.float32)
    vt_frac = vt_mat / np.maximum(vt_mat.sum(axis=1, keepdims=True), 1.0)
    blocks.append(np.hstack([np.log1p(vt_mat), vt_frac]))
    feat_names.extend([f"log_vt_{c}" for c in vt_cats] + [f"frac_vt_{c}" for c in vt_cats])

    # 6-class SBS pyrimidine-normalized spectrum (normalized + raw log1p)
    sbs_mat = np.zeros((n, 6), dtype=np.float32)
    if "Reference_Allele" in maf.columns and "Tumor_Seq_Allele2" in maf.columns:
        refs = maf["Reference_Allele"].astype(str).str.upper().to_numpy()
        alts = maf["Tumor_Seq_Allele2"].astype(str).str.upper().to_numpy()
        sbs_idx = np.fromiter(
            (_normalize_sbs(r, a) for r, a in zip(refs, alts)),
            dtype=np.int8,
            count=len(refs),
        )
        ok = sbs_idx >= 0
        if ok.any():
            np.add.at(sbs_mat, (si_all[ok], sbs_idx[ok]), 1.0)
    sbs_frac = sbs_mat / np.maximum(sbs_mat.sum(axis=1, keepdims=True), 1.0)
    # Key ratio features: Ts/Tv proxy (C>T+T>C)/(other)
    tstv = (sbs_mat[:, 2] + sbs_mat[:, 4]) / np.maximum(
        sbs_mat[:, 0] + sbs_mat[:, 1] + sbs_mat[:, 3] + sbs_mat[:, 5], 1.0
    )
    blocks.append(np.hstack([sbs_frac, np.log1p(sbs_mat), tstv[:, None]]))
    feat_names.extend([f"frac_sbs_{c}" for c in SBS_CLASSES] + [f"log_sbs_{c}" for c in SBS_CLASSES] + ["sbs_tstv"])

    # Optional: recurrent amino-acid hotspots (Hugo_Symbol:HGVSp_Short) & TERT promoter cDNA changes
    if include_hotspots:
        gene_norm = maf["Hugo_Symbol"].astype(str).map(normalize_gene_symbol)
        hgvsp = maf["HGVSp_Short"].fillna("").astype(str).str.strip() if "HGVSp_Short" in maf.columns else pd.Series("", index=maf.index)
        cdna = maf["cDNA_change"].fillna("").astype(str).str.strip() if "cDNA_change" in maf.columns else pd.Series("", index=maf.index)
        key_arr = np.where(
            (hgvsp != "") & (hgvsp != ".") & (hgvsp != "p.?"),
            gene_norm + ":" + hgvsp,
            np.where(
                (gene_norm == "TERT") & (cdna != "") & (cdna != "."),
                gene_norm + ":" + cdna,
                "",
            ),
        )
        key_series = pd.Series(key_arr, index=maf.index)
        valid_hs = key_series != ""
        if forced_hotspots is not None:
            hs_list = list(forced_hotspots)
        else:
            vc_hs = key_series[valid_hs].value_counts()
            hs_list = vc_hs[vc_hs >= hotspot_min_count].index.tolist()
        if hs_list:
            hs_map = {h: idx_h for idx_h, h in enumerate(hs_list)}
            hs_mat = np.zeros((n, len(hs_list)), dtype=np.float32)
            mapped = key_series.map(hs_map)
            ok_hs = mapped.notna().to_numpy()
            if ok_hs.any():
                hs_mat[si_all[ok_hs], mapped.to_numpy()[ok_hs].astype(np.int64)] = 1.0
            blocks.append(hs_mat)
            feat_names.extend([f"hs_{h}" for h in hs_list])

    # Tumor VAF summary statistics per sample
    vaf_n_cols = 4 if drop_depth_proxies else 5
    vaf_feats = np.full((n, vaf_n_cols), np.nan, dtype=np.float32)
    if "t_ref_count" in maf.columns and "t_alt_count" in maf.columns:
        t_ref = pd.to_numeric(maf["t_ref_count"], errors="coerce").to_numpy(dtype=np.float64)
        t_alt = pd.to_numeric(maf["t_alt_count"], errors="coerce").to_numpy(dtype=np.float64)
        depth = t_ref + t_alt
        valid_vaf = (depth > 0) & np.isfinite(depth) & np.isfinite(t_alt)
        if valid_vaf.any():
            vaf_df = pd.DataFrame({
                "si": si_all[valid_vaf],
                "vaf": t_alt[valid_vaf] / depth[valid_vaf],
                "depth": depth[valid_vaf],
            })
            grp = vaf_df.groupby("si")["vaf"]
            idx_v = grp.mean().index.to_numpy()
            vaf_feats[idx_v, 0] = grp.mean().to_numpy(dtype=np.float32)
            vaf_feats[idx_v, 1] = grp.std().fillna(0.0).to_numpy(dtype=np.float32)
            vaf_feats[idx_v, 2] = grp.max().to_numpy(dtype=np.float32)
            vaf_feats[idx_v, 3] = grp.median().to_numpy(dtype=np.float32)
            if not drop_depth_proxies:
                d_mean = vaf_df.groupby("si")["depth"].mean()
                vaf_feats[d_mean.index.to_numpy(), 4] = np.log1p(d_mean.to_numpy(dtype=np.float32))
    blocks.append(vaf_feats)
    vaf_names = ["vaf_mean", "vaf_std", "vaf_max", "vaf_median"]
    if not drop_depth_proxies:
        vaf_names.append("log_mean_depth")
    feat_names.extend(vaf_names)

    # 5. Copy-number segment features (FGA + per-chromosome gain/loss burden)
    chroms = [str(c) for c in range(1, 23)] + ["X"]
    c2i = {c: k for k, c in enumerate(chroms)}
    seg_feats = np.full((n, 4 + 2 * len(chroms)), np.nan, dtype=np.float32)
    seg_path = base / "data_cna_hg19.seg"
    if seg_path.exists():
        seg = pd.read_csv(seg_path, sep="\t", low_memory=False)
        seg = seg[seg["ID"].isin(sample_set)].copy()
        if not seg.empty:
            seg["len"] = np.maximum(
                pd.to_numeric(seg["loc.end"], errors="coerce") - pd.to_numeric(seg["loc.start"], errors="coerce"),
                0.0,
            )
            seg["seg.mean"] = pd.to_numeric(seg["seg.mean"], errors="coerce").fillna(0.0)
            seg["abs_seg"] = seg["seg.mean"].abs()
            seg["is_alt"] = (seg["abs_seg"] >= 0.2).astype(np.float64)
            seg["is_gain"] = (seg["seg.mean"] >= 0.2).astype(np.float64)
            seg["is_loss"] = (seg["seg.mean"] <= -0.2).astype(np.float64)
            seg["alt_len"] = seg["len"] * seg["is_alt"]
            seg["gain_len"] = seg["len"] * seg["is_gain"]
            seg["loss_len"] = seg["len"] * seg["is_loss"]
            seg["si"] = seg["ID"].map(s2i).to_numpy(dtype=np.int64)

            s_grp = seg.groupby("si")
            idx_s = s_grp["len"].sum().index.to_numpy()
            tot_len = np.maximum(s_grp["len"].sum().to_numpy(dtype=np.float64), 1.0)
            alt_len = s_grp["alt_len"].sum().to_numpy(dtype=np.float64)
            seg_feats[idx_s, 0] = (alt_len / tot_len).astype(np.float32)  # FGA
            seg_feats[idx_s, 1] = np.log1p(s_grp.size().to_numpy(dtype=np.float32))
            seg_feats[idx_s, 2] = s_grp["abs_seg"].mean().to_numpy(dtype=np.float32)
            seg_feats[idx_s, 3] = s_grp["abs_seg"].std().fillna(0.0).to_numpy(dtype=np.float32)

            # Initialize chromosome columns to 0 for samples present in seg file
            seg_feats[idx_s, 4:] = 0.0
            seg["chrom_clean"] = seg["chrom"].astype(str).str.replace("^chr", "", regex=True).str.upper()
            seg = seg[seg["chrom_clean"].isin(c2i)].copy()
            if not seg.empty:
                seg["ci"] = seg["chrom_clean"].map(c2i).to_numpy(dtype=np.int64)
                c_grp = seg.groupby(["si", "ci"])[["len", "gain_len", "loss_len"]].sum().reset_index()
                ci_arr = c_grp["ci"].to_numpy(dtype=np.int64)
                si_arr = c_grp["si"].to_numpy(dtype=np.int64)
                denom = np.maximum(c_grp["len"].to_numpy(dtype=np.float64), 1.0)
                seg_feats[si_arr, 4 + 2 * ci_arr] = (c_grp["gain_len"].to_numpy(dtype=np.float64) / denom).astype(np.float32)
                seg_feats[si_arr, 4 + 2 * ci_arr + 1] = (c_grp["loss_len"].to_numpy(dtype=np.float64) / denom).astype(np.float32)

    blocks.append(seg_feats)
    feat_names.extend(["seg_fga", "seg_log_cnt", "seg_abs_mean", "seg_abs_std"])
    for c in chroms:
        feat_names.extend([f"chr{c}_gain", f"chr{c}_loss"])

    # Optional: hg19 p/q chromosome-arm CNA gain/loss burden + extreme seg.mean fractions
    if include_arm_cna and seg_path.exists():
        arms = [f"{c}{a}" for c in chroms for a in ("p", "q")]
        a2i = {a: k for k, a in enumerate(arms)}
        arm_feats = np.full((n, 2 * len(arms) + 4), np.nan, dtype=np.float32)
        if not seg.empty:
            idx_s_all = np.unique(seg["si"].to_numpy(dtype=np.int64))
            arm_feats[idx_s_all, :] = 0.0
            mid_pos = 0.5 * (
                pd.to_numeric(seg["loc.start"], errors="coerce").fillna(0.0)
                + pd.to_numeric(seg["loc.end"], errors="coerce").fillna(0.0)
            )
            cent = seg["chrom_clean"].map(_HG19_CENTROMERE).fillna(0.0)
            arm_label = seg["chrom_clean"] + np.where(mid_pos < cent, "p", "q")
            seg_arm = seg.copy()
            seg_arm["arm"] = arm_label
            seg_arm = seg_arm[seg_arm["arm"].isin(a2i)]
            if not seg_arm.empty:
                seg_arm["ai"] = seg_arm["arm"].map(a2i).to_numpy(dtype=np.int64)
                ag = seg_arm.groupby(["si", "ai"])[["len", "gain_len", "loss_len"]].sum().reset_index()
                si_a = ag["si"].to_numpy(dtype=np.int64)
                ai_a = ag["ai"].to_numpy(dtype=np.int64)
                denom_a = np.maximum(ag["len"].to_numpy(dtype=np.float64), 1.0)
                arm_feats[si_a, 2 * ai_a] = (ag["gain_len"].to_numpy(dtype=np.float64) / denom_a).astype(np.float32)
                arm_feats[si_a, 2 * ai_a + 1] = (ag["loss_len"].to_numpy(dtype=np.float64) / denom_a).astype(np.float32)
            # Extreme amp/del length fractions + quantiles
            seg["hi_amp_len"] = seg["len"] * (seg["seg.mean"] >= 0.8).astype(np.float64)
            seg["hi_del_len"] = seg["len"] * (seg["seg.mean"] <= -0.8).astype(np.float64)
            sg2 = seg.groupby("si")
            idx_g2 = sg2["len"].sum().index.to_numpy()
            tl2 = np.maximum(sg2["len"].sum().to_numpy(dtype=np.float64), 1.0)
            base_off = 2 * len(arms)
            arm_feats[idx_g2, base_off] = (sg2["hi_amp_len"].sum().to_numpy(dtype=np.float64) / tl2).astype(np.float32)
            arm_feats[idx_g2, base_off + 1] = (sg2["hi_del_len"].sum().to_numpy(dtype=np.float64) / tl2).astype(np.float32)
            arm_feats[idx_g2, base_off + 2] = sg2["seg.mean"].quantile(0.90).to_numpy(dtype=np.float32)
            arm_feats[idx_g2, base_off + 3] = sg2["seg.mean"].quantile(0.10).to_numpy(dtype=np.float32)
        blocks.append(arm_feats)
        for a in arms:
            feat_names.extend([f"arm_{a}_gain", f"arm_{a}_loss"])
        feat_names.extend(["seg_hi_amp_fga", "seg_hi_del_fga", "seg_mean_q90", "seg_mean_q10"])

    # 6. SV summary counts & class breakdown
    sv_cats = ["DELETION", "DUPLICATION", "INVERSION", "TRANSLOCATION"]
    sv_sum = np.zeros((n, 1 + len(sv_cats)), dtype=np.float32)
    sv_path = base / "data_sv.txt"
    if sv_path.exists():
        sv_df = pd.read_csv(
            sv_path, sep="\t", comment="#", usecols=lambda c: c in ("Sample_Id", "Class"), low_memory=False
        )
        sv_df = sv_df[sv_df["Sample_Id"].isin(sample_set)].copy()
        if not sv_df.empty:
            si_sv = sv_df["Sample_Id"].map(s2i).to_numpy(dtype=np.int64)
            sv_sum[:, 0] = np.log1p(np.bincount(si_sv, minlength=n).astype(np.float32))
            if "Class" in sv_df.columns:
                cl = sv_df["Class"].astype(str).str.upper()
                for k, sc in enumerate(sv_cats):
                    m_sc = (cl == sc).to_numpy()
                    if m_sc.any():
                        sv_sum[:, 1 + k] = np.log1p(np.bincount(si_sv[m_sc], minlength=n).astype(np.float32))
    blocks.append(sv_sum)
    feat_names.extend(["log_sv_total"] + [f"log_sv_{c}" for c in sv_cats])

    # 7. Safe pre-diagnosis clinical covariates (strictly NO cancer-type proxy or OS_* leakage!)
    clin_s = pd.read_csv(base / "data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    clin_s = clin_s.set_index("SAMPLE_ID").reindex(sample_ids)
    safe_clin_cols: List[np.ndarray] = []
    safe_clin_names: List[str] = []
    clin_cols = ("TUMOR_PURITY", "TMB_NONSYNONYMOUS") if drop_depth_proxies else ("TUMOR_PURITY", "TMB_NONSYNONYMOUS", "SAMPLE_COVERAGE")
    for col in clin_cols:
        if col in clin_s.columns:
            vals = pd.to_numeric(clin_s[col], errors="coerce").to_numpy(dtype=np.float32)
            safe_clin_cols.append(vals)
            safe_clin_names.append(f"clin_{col.lower()}")

    if include_sex or include_smoking:
        clin_p = pd.read_csv(base / "data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
        clin_p = clin_p.set_index("PATIENT_ID").reindex(patient_ids)
        if include_sex and "SEX" in clin_p.columns:
            sex_s = clin_p["SEX"].astype(str).str.upper().str.strip()
            sex_num = np.full(n, np.nan, dtype=np.float32)
            sex_num[sex_s == "MALE"] = 1.0
            sex_num[sex_s == "FEMALE"] = 0.0
            safe_clin_cols.append(sex_num)
            safe_clin_names.append("clin_sex_male")
        if include_smoking and "SMOKING_HISTORY" in clin_p.columns:
            smk = clin_p["SMOKING_HISTORY"].astype(str).str.lower()
            smk_num = np.full(n, np.nan, dtype=np.float32)
            smk_num[smk.str.contains("never", na=False)] = 0.0
            smk_num[smk.str.contains("former", na=False)] = 0.5
            smk_num[smk.str.contains("current|ever|smoker", na=False) & ~smk.str.contains("never|former", na=False)] = 1.0
            safe_clin_cols.append(smk_num)
            safe_clin_names.append("clin_smoking_ord")

    if safe_clin_cols:
        blocks.append(np.column_stack(safe_clin_cols))
        feat_names.extend(safe_clin_names)

    # Leakage safety assertion
    forbidden = ("oncotree", "cancer_type", "primary_site", "metastatic_site", "os_months", "os_status", "vital_status")
    for fn in feat_names:
        low = fn.lower()
        assert not any(bad in low for bad in forbidden), f"Leakage detected in feature: {fn}"

    X_rich = np.hstack(blocks).astype(np.float32)
    return X_rich, feat_names
