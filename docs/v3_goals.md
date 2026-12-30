# Genovaire v3 — Goals, Targets & Honest Evaluation Plan

> **Branch:** `v2-research` (local v1 `c:\Holidays\Genovaire` and Vercel `main` untouched).  
> **Principle:** Zero data leakage, strict 5-fold patient-level CV, honest reporting of **both** 100%-coverage and selective high-confidence subsets (matching *OncoNPC, Nature Medicine 2023*).

---

## 1. Current Baseline vs. v3 Targets (28 classes, MSK-IMPACT 2017, n ≈ 10,376)

| Metric | v1 Baseline | v2.1 Champion (`Ensemble_v21_LGBM`) | v3 Target (100% of patients) | v3 High-Conf Target (e.g. `p ≥ 0.7 / 0.9`) |
|---|---|---|---|---|
| **Top-1 Accuracy** | 47.5% | **53.2%** | **65–72%** | **82–92%+** |
| **Top-3 Accuracy** | 66.4% | **71.0%** | **80–86%** | **93–97%+** |
| **Macro-F1** | 30.3% | **37.9%** | **48–56%** | Reported per coverage tier |
| **Rare-Class F1** | 25.9% | **33.2%** | **40–48%** | Reported per coverage tier |
| **Macro AUROC** | 87.6% | **89.5%** | **92–94%+** | — |
| **Conformal Rare Coverage (α=0.10)** | 80.5% (gap 13.6%) | **94.3% (gap 2.2%)** | **≥90% (gap ≤4%)** | — |
| **Clonal Tree Bootstrap AUROC** | — | **0.775** | **0.775+** | Real multi-site mean **87.6%** |

---

## 2. Exact v3 Feature Upgrades (All From Existing `data/raw/msk_impact_2017/`)

No new downloads required:

1. **Clinical Covariates** (`data_clinical_patient.txt`, `data_clinical_sample.txt`)
   - Patient **sex** (binary encoded — note: *do NOT include cancer-type-leaking columns like `ONCOTREE_CODE`, `CANCER_TYPE_DETAILED`, `SAMPLE_CLASS`, or `METASTATIC_SITE`!* Only legitimate pre-diagnosis covariates like `SEX`, `AGE_AT_SEQ_REPORT` if present, `TUMOR_PURITY`, `SAMPLE_TYPE` kept carefully audited).
   - **Pre-diagnosis safe clinical set** (strict leakage audit before training!).
2. **Rich Somatic Mutation Features** (`data_mutations.txt`)
   - Gene-level mutation **counts** (not just binary)
   - Global **TMB** (total non-silent mutations, silent mutation count)
   - **Variant classification profile** (missense, nonsense, frameshift del/ins, splice site, in-frame indel, promoter/TERT)
   - **Allele-frequency summary** (`t_alt_count / (t_alt_count + t_ref_count)` mean/max/std VAF)
   - **Single-base substitution (SBS) spectrum** (`C>A`, `C>G`, `C>T`, `T>A`, `T>C`, `T>G` normalized frequencies — classic *smoking vs. UV vs. MMR vs. APOBEC* signatures!)
3. **Copy-Number & Segment Burden** (`data_cna.txt`, `data_cna_hg19.seg`)
   - Full 411-gene discrete CNA matrix fed directly into **LightGBM** & **MAP-Net**
   - Total **amp count**, **deep-del count**, **shallow-gain/loss count**, and **Fraction Genome Altered (FGA)** computed from `data_cna_hg19.seg`
   - **Chromosome-arm alteration burden** (22 autosomes × gain/loss = 44 features!)
4. **Structural Variants** (`data_sv.txt`)
   - Per-sample **SV count** + SV type counts (deletion, duplication, inversion, translocation)
   - Keep gene-level SV **attention-only** in MAP-Net (`sv_in_skip=False`)
5. **Models & Evaluation**
   - 5-fold patient-level CV comparing:
     - `LightGBM_v3` (all tabular features: SNV + CNA + SV + SBS + variant-types + arm-CNA + safe clinical)
     - `XGBoost_v3` (all tabular features)
     - `MAPNet_v21_exp_logit_adj` (36 pathways, CNA + attention-only SV, Logit-Adj loss)
     - `Ensemble_v3` (val-tuned blend of `MAPNet_v21` + `LightGBM_v3` + `XGBoost_v3`)
   - **Selective / High-Confidence Risk-Coverage Table** (100%, 80%, 60%, 40% coverage + `p ≥ 0.7`, `p ≥ 0.9`, matching *OncoNPC, Nature Medicine 2023*).
   - **Strict Leakage Audit:** explicitly verify zero cancer-label proxy columns enter `X`.
   - **Optional ablations:** `with_sex` vs `genomic_only` so reviewers see pure genomic vs genomic+clinical gains!
