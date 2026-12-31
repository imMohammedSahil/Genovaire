# Genovaire v2 — Research Foundation, Enhancements & Verified Literature

> **Purpose:** Single source of truth for Genovaire v2 (`v2-research` branch) before implementing Step 2 upgrades. Every enhancement is tied to a documented research gap, an exact code module, a verified DOI/paper link, and a falsifiable ablation metric for target venues (**IEEE/ACM TCBB**, **IEEE JBHI**, or **IEEE Access**).

---

## 1. v2 Upgrade Roadmap (Enhancement → Gap → Code → Ablation)

| # | Module / File | v1 Baseline | v2 Enhancement | Research Gap Closed | Primary Metric / Ablation |
|---|---|---|---|---|---|
| **E1** | `ml/models/map_net.py` | Bipartite Gene→Pathway cross-attention, pathway tokens collapsed to scalar (`path_score_proj(d_model → 1)`), SNV/Indel only | Keep full `d_model` pathway tokens + add **Pathway-to-Pathway Self-Attention**; fuse **CNA** (`data_cna.txt`) & **SV** (`data_sv.txt`) channels with **separate observation masks** (`M_mut`, `M_cna`, `M_sv`) | **Gap 1 & Gap 3:** Collapsing pathway tokens discards cross-pathway crosstalk (e.g., MAPK↔PI3K↔TP53); SNV-only panels miss copy-number & structural drivers (e.g., *ERBB2* amp, *ALK* fusion) and modality-specific missingness | Top-1, Top-3, Macro-F1, AUROC vs. v1; ablation: scalar vs. full `d_model`, +self-attn, +CNA, +SV, masked vs. unmasked |
| **E2** | `ml/calibration/conformal.py` | Global split **APS** (`AdaptiveConformalPredictor`), single scalar `q_hat` across all samples/classes | Upgrade to **Mondrian (group-conditional) Conformal Prediction** + **RAPS** (regularized APS), grouped by **panel completeness** bins & **class frequency** (common / medium / rare) | **Gap 2:** Global marginal coverage hides severe under-coverage on rare cancer types and sparse panels; APS can yield overly large prediction sets on tail classes | Marginal coverage, **worst-group coverage**, **coverage gap** (max − min group), mean set size `\|C(X)\|`, abstention rate |
| **E3** | `ml/evaluation/` & `experiments/` | Single train/val/test split; no hypothesis testing; labeled primary/met samples only | **5-fold patient-level stratified CV** (mean ± std), **McNemar's test** (paired errors), **DeLong's test** (correlated AUROC), and real-world **CUP cohort evaluation** (`case_lists/case_list_Cancer_of_Unknown_Primary.txt` in `msk_impact_2017`) | **Evaluation Rigor:** Single splits under-estimate variance and fail to prove statistical significance; CUP is the target clinical task | Mean ± std across 5 folds; exact p-values (McNemar, DeLong); CUP prediction distribution, entropy, conformal set size & abstention rate |
| **E4** | `ml/evolution/clonal_tree.py` | Minimum-spanning clonal tree from driver-weighted Jaccard distance with no uncertainty estimates | Add **gene-resampling bootstrap edge confidence weights** (0–100% support per edge) over the shared sequenced intersection | **Gap 4:** Point-estimate phylogenetic trees lack statistical confidence limits on inferred branching edges | Edge bootstrap support distribution; synthetic benchmark tree recovery accuracy vs. edge confidence calibration |

---

## 2. Core Research Gaps (Summary)

Full gap formalization lives in [research_gap.md](file:///c:/Holidays/Genovaire-v2/docs/survey/research_gap.md).

1. **Gap 1 — Structural Missingness & Cross-Panel Shift (`Unsequenced ≠ Unmutated`):** Targeted panels cover heterogeneous gene sets (and separate assays for SNV/CNA/SV). Imputing unsequenced genes as `0` injects institutional panel bias (MNAR).
2. **Gap 2 — Uncalibrated Uncertainty & Rare-Class Under-Coverage:** Softmax/tree scores are overconfident under panel shift. Global marginal conformal guarantees can still under-cover rare cancer types and sparse panels.
3. **Gap 3 — Fragmented Gene-Level XAI & Missing Pathway Crosstalk:** Sparse somatic mutations cause brittle gene-only SHAP attributions; scalar pathway pooling loses inter-pathway interactions and ignores CNA/SV alterations.
4. **Gap 4 — Origin–Evolution Silo & Unquantified Phylogeny Uncertainty:** Origin prediction and multi-site clonal evolution run in separate pipelines, and MST trees report no confidence limits on branching edges.

---

## 3. Verified Foundational & Methodological Papers (v2 Enhancements)

All DOIs and links below were verified via search on `2026-12-30`.

| # | Citation (Authors, Year, Venue) | DOI / Link | Supports Enhancement | Key Idea / Limitation Addressed |
|---|---|---|---|---|
| **F1** | **Elmarakeby et al., 2021**, *Nature* 598:348–352 — *"Biologically informed deep neural network for prostate cancer discovery"* (**P-NET**) | [10.1038/s41586-021-03922-4](https://doi.org/10.1038/s41586-021-03922-4) | **E1** (`map_net.py`) | Sparse hierarchical gene→pathway neural network. *Gap:* prostate-only, no missingness masking for heterogeneous panels, no pathway-to-pathway self-attention. |
| **F2** | **Vaswani et al., 2017**, *NeurIPS 2017* — *"Attention Is All You Need"* | [10.48550/arXiv.1706.03762](https://doi.org/10.48550/arXiv.1706.03762) / [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | **E1** (`map_net.py`) | Multi-head self-attention basis for Pathway-to-Pathway crosstalk over full `d_model` pathway tokens. |
| **F3** | **Jiao et al., 2020**, *Nature Communications* 11:728 — *"A deep learning system accurately classifies primary and metastatic cancers using passenger mutation patterns"* | [10.1038/s41467-019-13825-8](https://doi.org/10.1038/s41467-019-13825-8) | **E1, E3** | Landmark pan-cancer origin classifier using somatic mutation patterns. *Gap:* relies on whole-genome passenger mutations, unavailable on routine targeted clinical panels. |
| **F4** | **Moon et al., 2023**, *Nature Medicine* 29:2057–2067 — *"Machine learning for genetics-based classification and treatment response prediction in cancer of unknown primary"* (**OncoNPC**) | [10.1038/s41591-023-02482-6](https://doi.org/10.1038/s41591-023-02482-6) | **E1, E3** (CUP eval) | Benchmark clinical CUP classifier on targeted NGS panels (SNV/CNA/SV). *Gap:* lacks missingness-aware pathway attention and distribution-free Mondrian conformal coverage guarantees. |
| **F5** | **Zehir et al., 2017**, *Nature Medicine* 23:703–713 — *"Mutational landscape of metastatic cancer revealed from prospective clinical sequencing of 10,000 patients"* (**MSK-IMPACT**) | [10.1038/nm.4333](https://doi.org/10.1038/nm.4333) | **E1, E3** (Dataset) | Primary benchmark dataset (`data/raw/msk_impact_2017`: `data_mutations.txt`, `data_cna.txt`, `data_sv.txt`, `case_list_Cancer_of_Unknown_Primary.txt`). |
| **F6** | **Romano, Sesia & Candès, 2020**, *NeurIPS 2020* — *"Classification with Valid and Adaptive Coverage"* (**APS**) | [10.48550/arXiv.2006.02544](https://doi.org/10.48550/arXiv.2006.02544) / [arXiv:2006.02544](https://arxiv.org/abs/2006.02544) | **E2** (`conformal.py`) | v1 conformal baseline (Adaptive Prediction Sets). *Gap:* marginal coverage only; no size regularization or group-conditional guarantees. |
| **F7** | **Angelopoulos, Bates, Malik & Jordan, 2021**, *ICLR 2021 (Spotlight)* — *"Uncertainty Sets for Image Classifiers using Conformal Prediction"* (**RAPS**) | [10.48550/arXiv.2009.14193](https://doi.org/10.48550/arXiv.2009.14193) / [arXiv:2009.14193](https://arxiv.org/abs/2009.14193) | **E2** (`conformal.py`) | Regularized APS (`k_reg`, `λ`) producing smaller, more informative prediction sets with valid finite-sample coverage. |
| **F8** | **Ding, Angelopoulos, Bates, Jordan & Tibshirani, 2023**, *NeurIPS 2023* — *"Class-Conditional Conformal Prediction with Many Classes"* (**Clustered / Mondrian CP**) | [10.52202/075280-2817](https://doi.org/10.52202/075280-2817) / [arXiv:2306.09335](https://arxiv.org/abs/2306.09335) | **E2** (`conformal.py`) | Directly motivates grouping rare/similar classes & panel-completeness bins for group-conditional (Mondrian) coverage when per-class calibration counts are small. |
| **F9** | **Dietterich, 1998**, *Neural Computation* 10(7):1895–1923 — *"Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms"* | [10.1162/089976698300017197](https://doi.org/10.1162/089976698300017197) | **E3** (Stats) | Theoretical basis for **McNemar's test** (low Type I error on paired predictions) and cross-validated model comparisons. |
| **F10** | **DeLong, DeLong & Clarke-Pearson, 1988**, *Biometrics* 44(3):837–845 — *"Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves"* | [10.2307/2531595](https://doi.org/10.2307/2531595) | **E3** (Stats) | Nonparametric **DeLong test** for statistically comparing paired/correlated AUROC values across v1 vs. v2 models. |
| **F11** | **Felsenstein, 1985**, *Evolution* 39(4):783–791 — *"Confidence Limits on Phylogenies: An Approach Using the Bootstrap"* | [10.1111/j.1558-5646.1985.tb00420.x](https://doi.org/10.1111/j.1558-5646.1985.tb00420.x) | **E4** (`clonal_tree.py`) | Character (gene) resampling with replacement to compute bootstrap edge confidence limits on reconstructed clonal phylogenies. |

---

## 4. Existing 16 Verified IEEE References (2023–2026)

Full table in [IEEE_16_References_Proof.md](file:///c:/Holidays/Genovaire-v2/docs/survey/IEEE_16_References_Proof.md). Key links grouped by v2 contribution:

- **Pathway / Knowledge-Aware & Somatic ML (`E1`):**
  1. CLARITY (2026), *IEEE Access* — [10.1109/ACCESS.2026.3676284](https://doi.org/10.1109/ACCESS.2026.3676284)
  2. Wang et al. (2025), *IEEE TASE* — [10.1109/TASE.2024.3515839](https://doi.org/10.1109/TASE.2024.3515839)
  3. Alharbi et al. (2025), *IEEE Access* — [10.1109/ACCESS.2025.3540769](https://doi.org/10.1109/ACCESS.2025.3540769)
  4. Mohamed & Ezugwu (2024), *IEEE Access* — [ieeexplore.ieee.org/document/10512595](https://ieeexplore.ieee.org/document/10512595)
  5. MOKAN (2025), *IEEE JBHI* — [10.1109/JBHI.2025.3596817](https://doi.org/10.1109/JBHI.2025.3596817)
  6. Prior-Knowledge GNN (2023), *IEEE JBHI* — [10.1109/JBHI.2023.3284794](https://doi.org/10.1109/JBHI.2023.3284794)
  7. Wu et al. — MOSGAT (2024), *IEEE JBHI* — [10.1109/JBHI.2024.3415641](https://doi.org/10.1109/JBHI.2024.3415641)
  8. SIG (2024), *IEEE/ACM TCBB* — [10.1109/TCBB.2024.3414498](https://doi.org/10.1109/TCBB.2024.3414498)
  9. MTGCL (2025), *IEEE/ACM TCBB* — [10.1109/TCBBIO.2024.3499732](https://doi.org/10.1109/TCBBIO.2024.3499732)
  10. Peng et al. (2023), *IEEE BIBM* — [10.1109/BIBM58861.2023.10385796](https://doi.org/10.1109/BIBM58861.2023.10385796)
  11. Counterfactual Co-Attention Transformer (2025), *IEEE JBHI* — [10.1109/JBHI.2025.3548048](https://doi.org/10.1109/JBHI.2025.3548048)
  12. POLB Mutation ML Analysis (2024), *IEEE/ACM TCBB* — [10.1109/TCBB.2024.3395777](https://doi.org/10.1109/TCBB.2024.3395777)
- **Conformal Prediction in Healthcare (`E2`):**
  13. Pintawong et al. (2025), *IEEE Access* — [10.1109/ACCESS.2025.3552934](https://doi.org/10.1109/ACCESS.2025.3552934)
  14. Kapuria et al. (2024), *IEEE JBHI* — [10.1109/JBHI.2024.3350082](https://doi.org/10.1109/JBHI.2024.3350082)
- **Tumor Evolution & Phylogenetics (`E4`):**
  15. CIMICE: Tumor Evolution Markov Chains (2024), *IEEE/ACM TCBB* — [10.1109/TCBB.2023.3337258](https://doi.org/10.1109/TCBB.2023.3337258)
  16. Tropical Density Estimation of Phylogenetic Trees (2024), *IEEE/ACM TCBB* — [10.1109/TCBB.2024.3420815](https://doi.org/10.1109/TCBB.2024.3420815)

---

## 5. Strict Experimental Protocol (Before Running Step 2)

- **Patient-level isolation:** Zero patient overlap between train/val/cal/test folds across all 5 CV folds.
- **No leakage in v1→v2 comparison:** Lock current v1 results (`outputs/ieee_results/`) before modifying any model code.
- **Matched ablations:** Compare every single v2 addition individually (e.g., `+pathway_self_attn`, `+CNA`, `+SV`, `APS vs. RAPS vs. Mondrian-RAPS`) on identical fold splits.
- **Statistical reporting:** Report `mean ± std` across 5 folds, paired McNemar p-value (accuracy/error differences), and DeLong p-value (AUROC differences).
- **Real CUP separation:** Evaluate `case_list_Cancer_of_Unknown_Primary.txt` strictly as an **unlabeled real-world OOD/clinical inference cohort** (report set size, entropy, abstention, predicted organ distribution — never claim ground-truth accuracy on unlabeled CUP).

---

## 5. Added 2025–2026 IEEE Literature (Verified `10.1109/` DOIs via OpenAlex)

| # | Year | Paper Title | IEEE Venue | DOI | Open Research Gap Targeted by Genovaire |
|---|---:|---|---|---|---|
| I1 | 2026 | *PEaRL: Pathway-Enhanced Representation Learning for Gene and Pathway Expression Prediction from Histology* | IEEE WACV | [10.1109/wacv61042.2026.00777](https://doi.org/10.1109/wacv61042.2026.00777) | Uses pathways for histology→expression, **not** calibrated CUP origin across partial panels. |
| I2 | 2026 | *Uncertainty Quantification for Multimodal Generation in Cancer AI* | IEEE ISBI | [10.1109/isbi61048.2026.11515703](https://doi.org/10.1109/isbi61048.2026.11515703) | Multimodal cancer UQ, **not** Mondrian conformal under rare-class shift or missing omics. |
| I3 | 2026 | *DeepDTF: Dual-Branch Transformer Fusion for Multi-Omics Anticancer Drug Response Prediction* | IEEE EMBC | [10.1109/embc60369.2026.11836613](https://doi.org/10.1109/embc60369.2026.11836613) | Dual-branch fusion for drug response, **not** missing-modality robustness + conformal sets. |
| I4 | 2025 | *DriverMONI: Cancer Driver Gene Prediction With Multimodal Deep Learning Integrating Multiomics Data and Condition-Specific Network Information* | IEEE TCBB | [10.1109/tcbbio.2025.3643887](https://doi.org/10.1109/tcbbio.2025.3643887) | Multi-omics + network info for driver genes, **not** tissue-of-origin or clonal trees. |
| I5 | 2025 | *Trans-Driver: A Deep Learning Approach for Cancer Driver Gene Discovery With Multi-Omics Data* | IEEE TCBB | [10.1109/tcbbio.2025.3612010](https://doi.org/10.1109/tcbbio.2025.3612010) | Transformer multi-omics, **no** uncertainty calibration or rare-class coverage guarantees. |
| I6 | 2025 | *Conformal Prediction for Uncertainty Quantification and Reliable HER2 Status Classification in Breast Cancer IHC Images* | IEEE Access | [10.1109/access.2025.3552934](https://doi.org/10.1109/access.2025.3552934) | Binary IHC images only — **no** 28–33 class pan-cancer genomics or Mondrian tiers. |
| I7 | 2026 | *PROTEAN: An Explainable AI Pipeline for Protein Classification in Support of Precision Medicine* | IEEE JBHI | [10.1109/jbhi.2026.3673854](https://doi.org/10.1109/jbhi.2026.3673854) | XAI for protein class only — **no** quantitative deletion faithfulness test on pan-cancer multi-omics. |
| I8 | 2026 | *A Digital Twin-Inspired Closed-Loop Latent Simulation Framework for Cross-Cohort Breast Cancer Subtype Classification under Modality-Disjoint Learning* | IEEE JBHI | [10.1109/jbhi.2026.3696086](https://doi.org/10.1109/jbhi.2026.3696086) | Breast cancer only — **not** 33-class pan-cancer with calibrated uncertainty. |
| I9 | 2025 | *Breast Cancer Diagnosis With Explainable Artificial Intelligence (XAI): Uncovering Strengths and Biases* | IEEE Access | [10.1109/access.2025.3639184](https://doi.org/10.1109/access.2025.3639184) | Shows XAI often highlights biased/spurious features — motivates quantitative faithfulness testing. |
| I10 | 2025 | *A Picture Guide to Cancer Progression and Evolutionary Accumulation Models: Systematic Critique, Plausible Interpretations, and Alternative Uses* | IEEE Access | [10.1109/access.2025.3558392](https://doi.org/10.1109/access.2025.3558392) | Reviews evolutionary models — motivates bootstrap-validated clonal tree confidence scores. |

> **Target Gaps (v4 & v4.1):**
> - **v4:** Rare-vs-common Mondrian conformal prediction + missing-modality stress testing on 33-class TCGA multi-omics (`experiments/run_tcga_conformal_robustness.py`).
> - **v4.1:** Quantitative **XAI Deletion Faithfulness** test (Top-K important genes vs. Random-K genes) + biomarker gene audit (`experiments/run_tcga_xai_faithfulness.py`).
