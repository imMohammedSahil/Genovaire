# Genovaire / OncoOrigin — Master IEEE Project Development Plan (6–7 Weeks)

**Target:** IEEE Conference / Journal-Grade Submission  
**Timeline:** ~6–7 Weeks (Full December + Early–Mid January) | **Team:** Solo Lead (99% self-executed)  
**Effort Split:** 60% Backend (ML Research Pipeline + FastAPI Engine) / 40% Frontend (React + TypeScript + Cytoscape + Three.js + D3)  
**Compute Budget:** Local Ryzen 5 5600H, 16 GB RAM, RTX 3050 (4 GB VRAM) + \$26 AWS Console Credit (reserved for optional large-cohort sweeps)  
**Research Anchor:** [research_gap.md](file:///C:/Antigravity/RM/research_gap.md)

---

## Target Repository Architecture

```text
genovaire/
├── configs/                    # Hydra/YAML configs for datasets, panels, models, conformal alpha
├── data/
│   ├── raw/                    # TCGA, OncoNPC CUP, MSK-IMPACT/MET, AACR GENIE (read-only)
│   ├── ontologies/             # HGNC symbol map, Reactome/KEGG/GO GMT & edge lists
│   └── processed/              # Patient-split sparse CSR matrices (X_mut, M_obs), fold indices
├── ml/
│   ├── data/                   # MAF/TSV/CSV parsers, HGNC normalizer, stochastic panel masker
│   ├── models/                 # Baselines (XGB, LGBM, CatBoost, MLP, PathDNN, GCN) + MAP-Net
│   ├── calibration/            # Temperature scaling, Isotonic, Split & Adaptive Conformal (ACP)
│   ├── xai/                    # Tree-SHAP, Integrated Gradients, Pathway Projection & stability
│   ├── evolution/              # Truncal/private decomposition, Jaccard/parsimony tree, synthetic sim
│   └── evaluation/             # Cross-panel curves, external transfer, DeLong/McNemar/Bootstrap CIs
├── backend/
│   ├── app/
│   │   ├── api/                # FastAPI routers (/predict, /explain, /evolve, /qc, /cohorts)
│   │   ├── core/               # Config, artifact loader, startup warmup
│   │   ├── schemas/            # Pydantic v2 strict contracts
│   │   └── services/           # Inference, QC completeness, Cytoscape graph builder, DB access
│   └── tests/                  # pytest unit, API, latency (<200ms), and schema tests
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── anatomy3d/      # Three.js / React Three Fiber 3D organ mapper + honesty badges
│   │   │   ├── network/        # Cytoscape.js Variant → Gene → Pathway → Origin explorer
│   │   │   ├── evolution/      # D3/Recharts clonal tree & shared/private mutation heatmap
│   │   │   └── dashboard/      # Upload/QC, Conformal Set & Epistemic Uncertainty gauges
│   │   ├── api/                # Typed Axios/Fetch client matching FastAPI OpenAPI
│   │   └── pages/
├── experiments/                # Reproducible CLI runners + MLflow tracking + paper figure scripts
├── docker-compose.yml
├── research_gap.md
└── README.md
```

---

## Phase 0: Environment, Reproducibility & Cohort Acquisition (Days 1–3)

### Objectives
Lock down a leak-free, reproducible engineering and research environment before writing any modeling code.

### Technical Deliverables
1. **Python & CUDA Environment (RTX 3050 4 GB):**
   - Python 3.11 + PyTorch (CUDA 12.x) with `torch.cuda.amp` (FP16 mixed precision) verified on RTX 3050.
   - Core stack: `scikit-learn`, `xgboost`, `lightgbm`, `catboost`, `shap`, `scipy` (sparse CSR), `networkx`, `fastapi`, `pydantic>=2`, `mlflow` (local SQLite backend for tracking every run, seed, and metric).
2. **External Cohort Acquisition:**
   - Verify existing `database/raw/tcga-mutations-part1.txt` (10,254 samples, 25 cancer types) and `onconpc_processed_cups_data.csv`.
   - Download **MSK-IMPACT / MSK-MET** somatic mutation + clinical sample files from **cBioPortal Datahub** (public, no controlled-access bottleneck) for external cross-panel validation.
   - *(Optional via AWS if needed)* Pull **AACR Project GENIE** public release via Synapse/cBioPortal for multi-center panel diversity.
3. **Biological Ontologies Store (`data/ontologies/`):**
   - Download **HGNC complete gene set** (official symbol + alias/prev_symbol lookup table).
   - Download **Reactome** & **KEGG / MSigDB Hallmark** gene-set GMT files to construct the curated Gene-to-Pathway bipartite incidence matrix $H \in \{0, 1\}^{G \times P}$.
4. **Literature DOI Audit:**
   - Cross-check the 18 papers in `outputs/C9-Genovaire...xlsx` against PubMed/DOI so the IEEE *Related Work* table is 100% accurate.

---

## Phase 1: Genomic Harmonization & Missingness-Aware Data Engine (Week 1)

### Objectives
Solve **Gap 1** at the data-representation level and guarantee **zero patient-level data leakage**.

### Technical Deliverables
1. **HGNC Normalization & MAF/TSV Ingestion (`ml/data/harmonizer.py`):**
   - Map all legacy/synonymous gene symbols (e.g., `MLL2 → KMT2D`, `PARK2 → PRKN`) to canonical HGNC symbols.
   - Standardize variant classifications (Missense, Nonsense, Frame_Shift, Splice_Site, In_Frame_Indel; filter silent/synonymous variants as configurable ablation).
2. **Strict Patient-Level Splitting (`ml/data/splits.py`):**
   - Group all samples by `patient_id` using `StratifiedGroupKFold` (5-fold CV on TCGA) + a held-out 15% patient-separated test set.
   - Assert `len(train_patients & val_patients) == 0` and `len(train_patients & test_patients) == 0` in automated tests.
3. **Tri-State Missingness Representation (`ml/data/panel_matrix.py`):**
   - Represent each sample $i$ as $(X_{\text{mut}}^{(i)}, M_{\text{obs}}^{(i)})$ where:
     - $X_{\text{mut}} \in \mathbb{R}^{N \times G}$ encodes binary/count somatic mutations.
     - $M_{\text{obs}} \in \{0, 1\}^{N \times G}$ encodes whether gene $g$ was sequenced in sample $i$'s panel.
     - Compute `panel_completeness` $= \frac{1}{G}\sum_g M_{i,g}$ per sample.
4. **Stochastic Panel-Masking Simulator (`ml/data/panel_masker.py`):**
   - Define realistic nested clinical gene panels: **50-gene hotspot**, **150-gene**, **300-gene**, and **468-gene (MSK-IMPACT)**, plus random dropout masks.
   - Enables both **training-time augmentation** and **test-time cross-panel degradation benchmarking**.

---

## Phase 2: Baseline Suite & MAP-Net Architecture (Week 2)

### Objectives
Build a rigorous, apples-to-apples benchmark suite and implement the novel **Missingness-Aware Pathway-Informed Attention Network (MAP-Net)**.

### Technical Deliverables
1. **Classical & GBDT Baselines (`ml/models/baselines_tree.py`):**
   - Regularized Logistic Regression (ElasticNet), Random Forest, **XGBoost**, **LightGBM**, and **CatBoost** (using native `NaN` handling for unsequenced genes vs. naive `0`-imputation as an explicit ablation!).
   - Class-weighted / focal-aware tuning for rare cancer subtypes.
2. **Deep Learning Baselines (`ml/models/baselines_deep.py`):**
   - **4-Layer MLP** (standard dense baseline).
   - **PathDNN** (pathway-masked sparse neural network using $H \in \{0, 1\}^{G \times P}$).
   - **PPI-GCN** (Graph Convolutional Network over STRING/Reactome gene interaction graph).
3. **Novel Architecture: MAP-Net (`ml/models/map_net.py`):**
   - **Dual Gene + Mask Embedding:** Each gene $g$ receives a learned gene identity embedding $e_g \in \mathbb{R}^d$, modulated by mutation state $x_{i,g}$ and observation mask $m_{i,g}$ (unsequenced genes are explicitly masked out of attention keys/values rather than treated as `0`).
   - **Bipartite Gene → Pathway Masked Cross-Attention:** Aggregates observed mutated/wild-type gene tokens into $P$ curated **Reactome/KEGG Pathway Tokens** using the incidence matrix $H$ as a sparse attention mask—producing interpretable pathway activation vectors $z_{i,p}$.
   - **Unannotated Variant Residual Skip:** A parallel gated residual branch processes genes outside curated pathways so novel/unannotated drivers are *not* discarded (directly fixing PathDNN's limitation).
   - **4 GB VRAM Optimization:** Sparse/batched attention + FP16 `amp` + gradient accumulation; target <15 min per full TCGA 5-fold run on RTX 3050.
4. **Hybrid MAP-Net + LightGBM Ensemble:**
   - Test late-fusion / stacking of MAP-Net pathway representations + LightGBM logits as an ablation.

---

## Phase 3: Conformal Uncertainty & Pathway-Grounded XAI (Week 3)

### Objectives
Solve **Gap 2** (calibrated uncertainty + abstention) and **Gap 3** (stable, biologically grounded explanations).

### Technical Deliverables
1. **Probability Calibration (`ml/calibration/calibrate.py`):**
   - Fit **Temperature Scaling** (for MAP-Net) and **Isotonic / Platt Scaling** (for GBDTs) on the held-out calibration split.
   - Measure **Expected Calibration Error (ECE)**, **Brier Score**, and **Negative Log-Likelihood (NLL)**.
2. **Adaptive Conformal Prediction (`ml/calibration/conformal.py`):**
   - Implement **Split Conformal Prediction** and **Adaptive Prediction Sets (APS)** with user-configurable error rate $\alpha \in \{0.05, 0.10\}$ (95% / 90% coverage guarantee).
   - Return a dynamic prediction set $C(X_i)$: size 1 on high-confidence tumors, expanding to 2–4 candidates on ambiguous CUP cases, or triggering an **Insufficient Panel Coverage / OOD Abstention** flag when epistemic uncertainty or missingness exceeds threshold.
3. **Pathway-Grounded Explainability (`ml/xai/pathway_xai.py`):**
   - Extract **MAP-Net Pathway Attention Weights** + **Integrated Gradients** (neural) and **Tree-SHAP** (GBDTs).
   - Project gene-level attributions onto **Reactome/KEGG pathways** to generate a structured hierarchy: `Variant → Gene (HGNC) → Pathway → Predicted Origin`.
   - **Stability Benchmark:** Measure rank correlation (Spearman/Jaccard@10) of top pathways vs. top raw genes under 50%/70% panel masking to prove pathway-level explanations are significantly more stable than gene-only SHAP.

---

## Phase 4: Clonal Evolution Engine & Full IEEE Experiments (Week 4)

### Objectives
Solve **Gap 4** (coupled origin + evolution) and execute the complete **IEEE experimental & statistical validation suite**.

### Technical Deliverables
1. **Clonal Evolution Reconstruction (`ml/evolution/clonal_tree.py`):**
   - For multi-sample patients (primary + metastasis, or longitudinal biopsies):
     - Decompose mutations into **Truncal (shared across all samples)**, **Shared Branch**, and **Site-Private** sets.
     - Compute pairwise **Driver-Weighted Jaccard Divergence Matrix**.
     - Reconstruct **Minimum-Spanning / Maximum-Parsimony Clonal Evolution Trees** rooted at a germline/normal node.
2. **Labeled Synthetic Evolutionary Benchmark (`ml/evolution/synthetic_bench.py`):**
   - Generate synthetic multi-site tumor lineages with known ground-truth clonal trees, controlled sequencing noise, and panel dropout to quantitatively evaluate **Tree Reconstruction Accuracy** (Robinson-Foulds distance & edge precision/recall).
3. **IEEE Master Experiment Suite (`experiments/run_ieee_suite.py`):**
   - **Exp 1 (Internal Pan-Cancer Benchmark):** 5-fold patient-grouped CV on TCGA (25 cancer types): Top-1 Acc, Top-3 Acc, Macro-F1, AUROC, AUPRC, Rare-class F1 (<50 samples).
   - **Exp 2 (Cross-Panel Missingness Curves — Gap 1):** Evaluate all models at 100%, 468-gene, 300-gene, 150-gene, and 50-gene panel coverage.
   - **Exp 3 (External Cross-Cohort Transfer):** Train on TCGA → Zero-shot evaluate on **MSK-IMPACT / MSK-MET** and **OncoNPC CUP**.
   - **Exp 4 (Calibration & Conformal Coverage — Gap 2):** Reliability diagrams, ECE, Brier Score, Conformal Coverage ($1-\alpha$) vs. Average Set Size $|C(X)|$, OOD detection AUROC.
   - **Exp 5 (Ablation Study):** MAP-Net full vs. no-masking vs. no-pathway-attention vs. no-residual-skip vs. MAP-Net+LGBM hybrid.
   - **Exp 6 (Statistical Rigor):** 1,000-resample **Bootstrap 95% Confidence Intervals**, **DeLong's test** (AUROC), and **McNemar's test** (accuracy) comparing MAP-Net against the strongest baseline.
   - **Publication Figures:** Auto-generate 300-DPI IEEE-formatted PDF/PNG plots.

---

## Phase 5: Tier-2 FastAPI Inference, QC & Evolution Backend (Week 5)

### Objectives
Complete the **60% Backend** commitment by wrapping all trained, calibrated artifacts into a fast, tested, production-grade REST API.

### Technical Deliverables
1. **FastAPI Application (`backend/app/`):**
   - `POST /api/v1/predict`: Accepts CSV/TSV/MAF/JSON mutation profiles; runs HGNC normalization, Panel Completeness QC, MAP-Net/Hybrid inference (<200ms), Temperature calibration, and Conformal Prediction Set generation.
   - `POST /api/v1/explain`: Returns gene-level + Reactome/KEGG pathway-grounded attributions formatted directly as **Cytoscape.js nodes & edges** (`Variant → Gene → Pathway → Origin`).
   - `POST /api/v1/evolve`: Accepts multi-sample patient profiles; returns truncal/private mutation breakdown, divergence matrix, and clonal evolution tree JSON.
   - `GET /api/v1/records` & `GET /api/v1/cohorts/demo`: Serves curated benchmark & `oncoorigin_records.db` demo cases.
2. **Quality & Testing (`backend/tests/`):**
   - `pytest` suite covering HGNC edge cases, missing-panel QC warnings, conformal set validity, API schema contracts, and latency benchmarks.

---

## Phase 6: Tier-1 Interactive React / TypeScript / 3D / Graph Frontend (Current)

### Objectives
Deliver the **40% Frontend** commitment—100% live-wired to the FastAPI backend with clean biomedical UX and strict scientific honesty.

### Technical Deliverables
1. **Core Workspace (`React + Vite + TypeScript + Tailwind CSS`):**
   - **Upload & Panel QC Panel:** Drag-and-drop CSV/TSV/MAF or select TCGA/OncoNPC demo cases; displays HGNC mapping rate, panel completeness gauge, and missing-gene warnings.
   - **Calibrated Origin & Conformal Dashboard:** Displays Top-k probabilities, **95% Conformal Prediction Set $C(X)$** badge, and Epistemic Uncertainty / OOD abstention indicator.
2. **Genomic Evidence Network (`Cytoscape.js`):**
   - Interactive, filterable multi-layer graph (`Variant → Gene → Pathway → Predicted Origin`) with click-to-inspect pathway enrichment and SHAP/IG contribution scores.
3. **Clonal Evolution Explorer (`D3.js / Recharts`):**
   - Interactive phylogenetic clonal tree + shared vs. private mutation matrix heatmap for multi-region/longitudinal samples (with clear badge for synthetic benchmark mode).
4. **3D Spatial Anatomical Mapper (`Three.js / React Three Fiber`):**
   - Interactive 3D human anatomical model highlighting predicted primary organ, observed biopsy sites, and **clearly labeled illustrative metastatic tropism routes**.

---

## Phase 7: Integration, Dockerization & IEEE Manuscript Assembly (Scheduled: ~2 Weeks Later, After Phase 6)

> [!NOTE]
> **Schedule Update:** Phase 7 will be completed **around 2 weeks later** alongside/after Phase 6. Until then, we continue improving the ML pipeline, benchmarks, and backend.

### Objectives
End-to-end verification, reproducible packaging, and translating results directly into the IEEE paper.

### Technical Deliverables
1. **Docker & Reproducibility:**
   - `docker-compose.yml` launching `backend` (FastAPI + model artifacts) and `frontend` (Nginx/Vite), verified end-to-end.
   - Optional \$26 AWS spot run (`g4dn.xlarge` / `g5.xlarge`) if full multi-cohort GENIE hyperparameter sweeps exceed local time.
2. **IEEE Manuscript & Artifact Package:**
   - `IEEEtran` LaTeX template populated with verified DOIs, system architecture diagram, MAP-Net mathematical formulation, and all generated tables/figures from Phase 4.

---

## Weekly Milestone Summary

| Week | Focus Area | Primary Output |
| :--- | :--- | :--- |
| **Days 1–3** | Setup, Ontologies & External Data | CUDA/MLflow env, MSK-IMPACT/MET + Reactome/HGNC downloaded |
| **Week 1** | Harmonization & Missingness Engine | Patient-split sparse `(X_mut, M_obs)` pipeline + Panel Masker |
| **Week 2** | Baselines & MAP-Net Training | 7+ baselines + MAP-Net trained on TCGA in 4 GB VRAM |
| **Week 3** | Conformal UQ & Pathway XAI | Calibrated ACP sets + Pathway XAI + stability benchmarks |
| **Week 4** | Clonal Evolution & IEEE Suite | Evolution trees + synthetic bench + all 6 IEEE experiments + CIs |
| **Week 5** | FastAPI Backend (60% done) | Tested `<200ms` REST API for predict, explain, evolve, QC |
| **Week 6 (Current)** | React/3D/Cytoscape Frontend (40% done) | Live-wired dashboard, Cytoscape graph, D3 tree, Three.js 3D body |
| **Week 7 (~2 Weeks Later)** | Docker, E2E & IEEE Paper | Dockerized demo + verified LaTeX tables/figures ready for submission (until then: ongoing ML/backend improvements) |
