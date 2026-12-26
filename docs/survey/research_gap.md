# Genovaire / OncoOrigin — Comprehensive Research Gap Analysis (IEEE-Aligned)

## 1. Executive Summary & Clinical Motivation
In precision oncology, **Cancer of Unknown Primary (CUP)** accounts for approximately 3–5% of all malignancies and carries a poor prognosis because therapeutic regimens depend heavily on identifying the **primary tissue of origin**. Even when a primary site is suspected, metastatic biopsies frequently exhibit ambiguous histopathological morphology, leaving clinicians reliant on **somatic mutation profiling** from targeted Next-Generation Sequencing (NGS) panels (e.g., MSK-IMPACT, FoundationOne CDx, Oncomine).

Simultaneously, tumors evolve dynamically across space and time. Multi-region and longitudinal biopsies (primary tumor vs. lymph node vs. distant metastasis) accumulate both **shared clonal (truncal) mutations** and **private subclonal (branch) mutations** that drive organ-specific colonization (**organ tropism**).

Despite rapid progress in machine learning for computational oncology, current academic and clinical tools suffer from **deep structural fragmentation**:
1. Origin classifiers assume homogeneous, fixed-length genomic feature vectors and silently corrupt predictions when clinical gene panels vary in coverage.
2. Models output overconfident, uncalibrated point predictions without distribution-free uncertainty guarantees or out-of-distribution (OOD) abstention.
3. Explainability is restricted to unstable gene-level feature attributions rather than biologically grounded **Variant → Gene → Pathway → Tissue** reasoning.
4. Primary-origin prediction and clonal tumor evolution are treated as completely separate computational problems, preventing unified analysis of origin and metastatic progression.

This document formalizes the **four primary scientific/algorithmic research gaps** and **one secondary systems/visual-analytics gap** that form the foundation of the **Genovaire / OncoOrigin** IEEE research project.

---

## 2. Synthesis of Existing Literature & Methodological Taxonomy
Based on our structured review of 18 peer-reviewed studies across *Nature/npj*, *IEEE JBHI*, *IEEE TNNLS*, *IEEE Access*, *Artificial Intelligence in Medicine*, *Information Fusion*, and *Computers in Biology and Medicine* (`outputs/C9-Genovaire Genomic Mutation Analysis for Cancer Origin and Tumor Evolution.xlsx`), existing work falls into five methodological families—each leaving critical unresolved limitations:

### 2.1 Gradient-Boosted & Classical Ensembles on Targeted Panels
- **Representative approaches:** XGBoost, LightGBM, CatBoost, and Random Forest + RFE trained on somatic SNVs/Indels and clinical covariates (e.g., GENIE, MSK-IMPACT, TCGA, ICGC).
- **Strengths:** Strong tabular performance (typically 78–85% Top-1 accuracy, 91–95% Top-3 accuracy across ~22 cancer types) and fast Tree-SHAP computation.
- **Core Limitations:**
  - Treat unsequenced panel genes identically to wild-type (`0`) genes, causing severe accuracy degradation under cross-panel shift or >30% missingness.
  - Suffer sharp sensitivity collapse on rare cancer subtypes (<50 samples).
  - Lack calibrated prediction sets and treat every biopsy as a static, isolated vector with no clonal lineage awareness.

### 2.2 Deep Neural Networks & Sequence-Based Architectures
- **Representative approaches:** 4-layer MLPs, 1D-CNN + Self-Attention, 1D-CNN + BiLSTM, and Attention-based Multi-Instance Learning (Attn-MIL).
- **Strengths:** Capture higher-order non-linear co-mutation interactions across large pan-cancer cohorts.
- **Core Limitations:**
  - Dense whole-genome/exome models (e.g., passenger-mutation MLPs) collapse when applied to sparse targeted clinical panels.
  - Attention weights over genomic loci are abstract mathematical scores ungrounded in curated biological ontologies (KEGG, Reactome, GO).
  - Rarely validated with formal calibration metrics (ECE, Brier score) or external multi-center temporal cohorts.

### 2.3 Pathway-Informed & Graph Neural Networks (GNNs)
- **Representative approaches:** GCNs over Protein-Protein Interaction (PPI) networks, Pathway-informed Sparse Neural Networks (PathDNN), and Heterogeneous Graph Attention Networks (HAN).
- **Strengths:** Incorporate biological inductive biases and intrinsic architectural interpretability.
- **Core Limitations:**
  - Predominantly operate on **bulk RNA-seq transcriptomics** or **single-cell sequencing**, which are expensive and rarely available in routine targeted-panel clinical workflows.
  - Hardwired pathway masks discard unannotated or novel somatic driver variants.
  - High computational overhead and zero integration with multi-site clonal evolution or interactive anatomical exploration.

### 2.4 Multimodal Fusion Frameworks
- **Representative approaches:** Deep Belief Networks (DBN) or Late-Fusion LightGBM combining somatic mutations, DNA methylation, mRNA expression, and clinical demographics.
- **Strengths:** High accuracy (~85–90%) when all modalities are complete and synchronized.
- **Core Limitations:**
  - Rigid dependency on complete multi-omics inputs; fail or degrade sharply when clinical demographics or secondary omics layers are missing (common in real-world targeted-panel-only settings).

### 2.5 Clonal Evolution & Organ Tropism Modeling
- **Representative approaches:** Variational Autoencoders (VAE) + Dirichlet Process Mixture Models for subclonal reconstruction (e.g., TRACERx/PCAWG), and Random Forest + Markov State Transitions for organ tropism (MSK-MET).
- **Strengths:** Model subclonal purity, branching phylogenies, or static organ colonization probabilities.
- **Core Limitations:**
  - Completely disconnected from primary site-of-origin classification.
  - High compute latency or reliance on deep multi-region research sequencing rather than standard clinical panel outputs.
  - No unified workflow connecting **variant-level evidence → pathway attribution → primary origin → clonal divergence → 3D anatomical spread**.

---

## 3. Formal Problem Formulation

Let $\mathcal{G} = \{g_1, \dots, g_G\}$ denote the canonical HGNC-normalized gene universe and $\mathcal{Y} = \{1, \dots, C\}$ denote the set of primary cancer types.

1. **Panel-Aware Sample Representation (Gap 1):**
   Each biopsy sample $i$ sequenced on clinical panel $P_i \subseteq \mathcal{G}$ is represented by a dual tuple $(X_i, M_i)$, where:
   - $X_i \in \mathbb{R}^G$ encodes somatic variant features (e.g., mutation status/burden/driver class) for genes in $P_i$, and
   - $M_i \in \{0, 1\}^G$ is the binary **panel observation mask** ($M_{i,g} = 1 \iff g \in P_i$), explicitly separating *wild-type* ($X_{i,g}=0, M_{i,g}=1$) from *unsequenced* ($M_{i,g}=0$).

2. **Calibrated Set-Valued Origin Prediction & Abstention (Gap 2):**
   Given $(X_i, M_i)$, the classifier produces calibrated class probabilities $\hat{p}(y \mid X_i, M_i)$ and a **conformal prediction set** $C_\alpha(X_i, M_i) \subseteq \mathcal{Y}$ satisfying finite-sample marginal coverage:
   $$\mathbb{P}\big(Y_i \in C_\alpha(X_i, M_i)\big) \ge 1 - \alpha$$
   alongside an OOD/low-coverage abstention indicator $a_i = \mathbb{I}[\text{score}(X_i, M_i) < \tau_{\text{OOD}} \lor \|M_i\|_1 < m_{\min}]$.

3. **Pathway-Grounded Attribution (Gap 3):**
   Given local gene attributions $\phi(X_i, M_i) \in \mathbb{R}^G$ and a curated gene-to-pathway bipartite incidence matrix $W \in \{0,1\}^{G \times K}$ (Reactome/KEGG), pathway-level attribution is projected as $\psi_i = f_{\text{agg}}(\phi_i, W, M_i) \in \mathbb{R}^K$, preserving unannotated driver genes while aggregating sparse mutations into stable pathway scores.

4. **Coupled Multi-Site Clonal Evolution (Gap 4):**
   For a patient $p$ with $L_p \ge 2$ biopsies $\{(X_{p,l}, M_{p,l}, s_{p,l})\}_{l=1}^{L_p}$ across anatomical sites $s_{p,l}$, variants are decomposed over the **shared sequenced intersection** $M_p^{\cap} = \bigcap_{l=1}^{L_p} M_{p,l}$ into shared truncal ($V_{\text{truncal}}$) and site-private ($V_{\text{private}, l}$) sets, yielding a clonal distance matrix $D_p$ and reconstructed phylogeny $\hat{\mathcal{T}}_p$.

---

## 4. Deep-Dive into the Core Scientific & Algorithmic Research Gaps

### Gap 1: Structural Missingness, Panel Heterogeneity, and Cross-Panel Shift (`Unsequenced ≠ Unmutated`)
- **Current State:** In clinical practice, patients are sequenced using heterogeneous targeted panels ranging from ~50 genes (hotspot panels) to ~324–468 genes (FoundationOne, MSK-IMPACT) to ~20,000 genes (WES/TCGA). Most ML pipelines construct a unified gene-by-sample matrix $X \in \mathbb{R}^{N \times G}$ and impute missing/unsequenced genes as `0`.
- **Root Technical Failure Mode:** Imputing unsequenced genes as `0` introduces **systematic label-correlated missingness bias** (Missing Not At Random, MNAR / institutional panel bias). A model trained on 468-gene MSK-IMPACT learns that `0` in gene $g$ means *"wild-type"*, whereas on a 50-gene panel, `0` means *"never tested."* Under cross-panel deployment, models either hallucinate spurious negative evidence or overfit to institutional panel signatures rather than tumor biology.
- **Clinical & Experimental Consequence:** Severe Top-1/Macro-F1 drop when models trained on broad cohorts (TCGA/GENIE-MSK) are tested on narrower or partially covered panels, invalidating cross-hospital generalization.
- **Research Opportunity & Hypothesis:**
  - Explicitly separate **mutation state** from **panel observation mask** via a dual/tri-state representation: $(X_{\text{mut}}, M_{\text{obs}})$ where $M_{i,g} \in \{0, 1\}$ indicates whether gene $g$ was sequenced in sample $i$'s panel.
  - Introduce **Stochastic Panel-Masking Augmentation** during training (simulating realistic clinical sub-panels of 50, 150, 300, and 468 genes) paired with **missingness-aware architectures** (masked attention / mask-conditioned tree & neural encoders) so predictions remain invariant to panel breadth.

---

### Gap 2: Uncalibrated Probabilities, Rare-Class Collapse, and Lack of Distribution-Free Uncertainty
- **Current State:** Standard multi-class cancer classifiers output raw softmax or tree-ensemble probabilities and force a single Top-1 label (or fixed Top-3 heuristic) for every input sample.
- **Root Technical Failure Mode:**
  1. **Miscalibration under shift:** Deep models and boosted trees become overconfident when encountering sparse panels, unseen mutational signatures, or **Out-of-Distribution (OOD)** cancer subtypes.
  2. **Long-tail class imbalance:** Pan-cancer cohorts are heavily skewed (e.g., Lung/Breast/Colorectal have thousands of samples, while rare sarcomas/neuroendocrine tumors have <50 samples), causing macro-F1 and rare-class recall to collapse.
  3. **Fixed Top-k rigidity:** Always returning Top-3 wastes specificity on obvious cases (where Top-1 is 99% certain) and gives false confidence on genuinely ambiguous CUP cases (where 5 origins are plausible).
- **Clinical & Experimental Consequence:** Clinicians cannot distinguish between *"high-confidence lung adenocarcinoma"* and *"low-evidence sparse panel guess."*
- **Research Opportunity & Hypothesis:**
  - Replace ad-hoc Top-k outputs with **Distribution-Free Split / Adaptive Conformal Prediction (ACP)** calibrated on held-out patient cohorts, providing **finite-sample coverage guarantees** ($\mathbb{P}(Y \in C(X)) \ge 1 - \alpha$) where the prediction set size $|C(X)|$ dynamically expands for ambiguous/sparse tumors and shrinks to size 1 for clear cases.
  - Combine **temperature/isotonic calibration** with an **epistemic uncertainty & OOD abstention score** driven by both predictive entropy/ensemble variance and **panel completeness** ($M_{\text{obs}}$), explicitly flagging samples with insufficient sequencing coverage.

---

### Gap 3: Fragile Gene-Level Post-Hoc XAI vs. Hierarchical Pathway-Grounded Attribution
- **Current State:** Existing interpretable cancer-origin studies rely predominantly on local gene-level Tree-SHAP, LIME, or raw self-attention weights.
- **Root Technical Failure Mode:**
  - Somatic mutations are **extremely sparse and long-tailed**: two patients with the exact same cancer type may share zero rare passenger/driver mutations, yet both disrupt the **same biological signaling pathway** (e.g., *MAPK*, *PI3K-AKT*, *TP53/Cell Cycle*, *Wnt/β-catenin*).
  - Consequently, gene-only SHAP explanations are brittle across patients and fail to capture functional convergence. Conversely, hardwired pathway-only neural networks (like PathDNN) discard unannotated genes and cannot explain novel variants.
- **Clinical & Experimental Consequence:** Molecular tumor boards receive disconnected lists of gene weights rather than mechanistic biological narratives linking **Variant → Gene → Pathway → Organ Tropism**.
- **Research Opportunity & Hypothesis:**
  - Develop a **Hybrid Pathway-Grounded Explainability Framework** that fuses:
    1. **Gene-level & Variant-level local attributions** (Tree-SHAP / Integrated Gradients over HGNC-normalized variants, preserving unannotated genes), and
    2. **Ontology-projected Pathway Attribution Aggregation** over curated biological knowledge bases (**Reactome**, **KEGG**, **Gene Ontology**), quantifying pathway enrichment/contribution scores alongside gene-level evidence.
  - Validate explanation stability across bootstrap resamples and cross-cohort splits (measuring **explanation consistency** and **biological pathway concordance** against known cancer hallmarks).

---

### Gap 4: Disconnection Between Origin Classification and Clonal Tumor Evolution
- **Current State:** Cancer-origin prediction models treat every biopsy as an independent static point, while tumor evolution tools (e.g., subclonal clustering, phylogenetic reconstruction) operate in isolated pipelines requiring specialized multi-region VAF/copy-number inputs.
- **Root Technical Failure Mode:** In metastatic and CUP workflows, a patient often has **multiple samples** (e.g., primary lesion + liver metastasis, or longitudinal pre-/post-treatment biopsies). Static classifiers may predict conflicting origins or ignore **truncal vs. private subclonal mutations**, missing the evolutionary relationship between sites.
- **Clinical & Experimental Consequence:** Researchers lack a unified computational framework that simultaneously infers **where the tumor originated**, **which pathways drove the primary clone**, and **how metastatic subclones diverged** across anatomical sites.
- **Research Opportunity & Hypothesis:**
  - Build a **Coupled Origin-and-Evolution Pipeline** that:
    1. Enforces **patient-level separation** during origin model training to prevent clonal data leakage across biopsies from the same patient.
    2. For multi-sample patients, decomposes somatic variants into **shared truncal mutations** vs. **site-private mutations**, computes **pairwise clonal divergence** (Jaccard / weighted driver-aware distance), and reconstructs **minimum-spanning / parsimony clonal evolution trees**.
    3. Evaluates origin prediction consistency across primary vs. metastatic paired biopsies and includes a **labeled synthetic evolutionary benchmark** (with known ground-truth clonal trees and noise levels) to rigorously validate tree reconstruction accuracy.

---

## 5. Secondary Gap: Engineering & Visual Analytics Integration (Deployment Tier)
While **not** the primary algorithmic novelty for IEEE, the literature survey (e.g., *Bhattacharya et al., 2022*; *Fernandez-Lozano et al., 2020*) highlights a major translational barrier: existing bioinformatics tools are fragmented command-line scripts unusable in interactive clinical research.

To bridge this gap without diluting scientific rigor, the **Genovaire / OncoOrigin** platform serves as the **Tiered Deployment & Visual Analytics Layer**:
- **Tier 1 (Client Presentation):** React + TypeScript + Tailwind dashboard with:
  - **Cytoscape.js** interactive multi-layer evidence graph (`Variant → Gene → Pathway → Predicted Origin`),
  - **D3/Recharts** clonal evolution tree & shared/private mutation heatmap,
  - **Three.js / WebGL** 3D anatomical organ mapping (strictly distinguishing **observed biopsy sites**, **predicted primary origin**, and **illustrative tropism routes**).
- **Tier 2 (FastAPI Inference & QC Engine):** Sub-200ms REST inference, HGNC symbol normalization, panel completeness QC, conformal prediction set generation, and on-demand SHAP + pathway mapping.
- **Tier 3 (Knowledge Base & Reproducible Artifacts):** Versioned model checkpoints, calibration curves, KEGG/Reactome/HGNC ontology stores, and benchmark cohorts.

---

## 6. Gap-to-Contribution Mapping Matrix (IEEE Paper Blueprint)

| Research Gap | Proposed Technical Mechanism | Quantitative Validation & Ablation | Target IEEE Paper Section |
| :--- | :--- | :--- | :--- |
| **Gap 1: Panel Missingness & Shift** | Tri-state `(mut, obs_mask)` encoding + Stochastic Panel-Masking Augmentation | Cross-panel degradation curves (50 / 150 / 300 / 468 genes) & cross-cohort transfer (TCGA ↔ GENIE) | *Methodology §III-A, Experiments §IV-B* |
| **Gap 2: Uncalibrated Uncertainty & OOD** | Split/Adaptive Conformal Prediction + Platt/Isotonic Calibration + Coverage-aware OOD score | ECE, Brier Score, Conformal Coverage ($1-\alpha$) & Set Size $\|C(X)\|$, OOD AUROC, Rare-class Macro-F1 | *Methodology §III-B, Experiments §IV-C* |
| **Gap 3: Unstable Gene-Only XAI** | Hybrid Tree-SHAP / IG + Reactome/KEGG Pathway Attribution Projection | Explanation stability under panel masking, pathway enrichment concordance vs. hallmarks | *Methodology §III-C, Explainability §V* |
| **Gap 4: Origin–Evolution Silo** | Coupled Origin + Truncal/Private Divergence + Minimum-Spanning Clonal Tree + Synthetic Benchmark | Primary-vs-Metastatic origin consistency, Tree Reconstruction Accuracy (RF/Jaccard distance) on synthetic & paired cohorts | *Methodology §III-D, Evolution §VI* |
| **Secondary: Clinical Usability** | FastAPI + React/TypeScript + Cytoscape + Three.js interactive platform | End-to-end latency (<200ms inference), QC completeness checks, reproducible API tests | *System Architecture §VII* |

---

## 7. Pre-Submission Literature Verification & Scientific Integrity Checklist
1. **Verify all 18 Survey Citations:** Cross-check every author, year, journal, dataset, and metric in `outputs/C9-Genovaire Genomic Mutation Analysis for Cancer Origin and Tumor Evolution.xlsx` against official DOIs (e.g., *Moon et al., Nature Medicine 2023 [OncoNPC]*; *Jiao et al., Nature Communications 2020*) before citing in the IEEE manuscript.
2. **Strict Patient-Level Splitting:** Never allow multiple biopsies from the same patient to appear in both training and validation/test sets.
3. **Epistemic Honesty in UI & Paper:** Clearly label illustrative 3D metastatic tropism routes and synthetic evolutionary benchmarks as **illustrative/simulated**, never as patient-specific clinical diagnoses.
