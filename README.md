# Genovaire

Mask-aware conformal Cancer of Unknown Primary (CUP) tissue-of-origin prediction, pathway-level explainability (XAI), multi-site clonal evolution reconstruction, and interactive 3D anatomical visualization.

Genovaire addresses **panel missingness** across heterogeneous clinical sequencing assays (small targeted panels vs. whole-exome cohorts) by separating unsequenced genes from true wild-type genes using an explicit observation mask $m \in \{0, 1\}^G$, calibrating predictive uncertainty via temperature scaling and split conformal prediction, and exposing biological attributions and clonal phylogenies through a FastAPI + React/TypeScript web platform.

---

## Table of Contents

- [System Architecture](#system-architecture)
- [Request and Inference Sequence](#request-and-inference-sequence)
- [Mathematical Formulation](#mathematical-formulation)
- [MAP-Net Architecture](#map-net-architecture)
- [Verified Benchmark Results](#verified-benchmark-results)
- [Repository Layout](#repository-layout)
- [Frontend Views and Modules](#frontend-views-and-modules)
- [REST API Reference](#rest-api-reference)
- [Configuration](#configuration)
- [Quickstart](#quickstart)
- [Running Tests](#running-tests)
- [Reproducing Benchmarks](#reproducing-benchmarks)
- [Deployment](#deployment)

---

## System Architecture

```mermaid
flowchart LR
    subgraph Input["Clinical Sample Input"]
        A1["Mutation Vector x"]
        A2["Sequenced Panel m"]
        A3["Multi-Site Biopsies"]
    end

    subgraph Core["ML Core (ml/)"]
        B["HGNC / OncoTree Harmonizer\n+ Panel Masker"]
        C["MAP-Net\nMask-Aware Pathway Attention"]
        D["Temperature Scaling (T)\n+ Split Conformal Set C(X)"]
        E["Pathway & Gene Attribution\n(pathway_xai.py)"]
        F["Clonal Evolution Engine\n(MST / Distance Matrix)"]
    end

    subgraph API["Backend (backend/)"]
        G["FastAPI Service\n/api/v1/*"]
    end

    subgraph UI["Frontend (frontend/src/)"]
        H1["Setup\nTumorSampleSetup.tsx"]
        H2["Origin\nOriginConformalView.tsx"]
        H3["Pathway\nPathwayNetwork.tsx"]
        H4["Clonal\nClonalTree.tsx"]
        H5["3D Map\nOrganMapper3D.tsx"]
    end

    A1 --> B
    A2 --> B
    A3 --> F
    B --> C
    C --> D
    C --> E
    D --> G
    E --> G
    F --> G
    G --> H1
    G --> H2
    G --> H3
    G --> H4
    G --> H5
```

---

## Request and Inference Sequence

```mermaid
sequenceDiagram
    participant U as User (Browser)
    participant FE as React Client (client.ts)
    participant API as FastAPI (routes.py)
    participant SVC as Inference Engine (inference.py)
    participant ML as MAP-Net + Conformal + XAI

    U->>FE: Configure sample & click Analyze Sample
    par Parallel Inference
        FE->>API: POST /api/v1/predict (sample_id, mutations, sequenced_genes, alpha)
        API->>SVC: engine.predict(...)
        SVC->>ML: Harmonize -> Mask -> Forward -> Scale(T) -> Conformal Set
        ML-->>API: PredictResponse (top_k, conformal_set, entropy_ratio, abstain, QC)
    and
        FE->>API: POST /api/v1/explain (sample_id, mutations, sequenced_genes)
        API->>SVC: engine.explain(...)
        SVC->>ML: Gene & Pathway Attributions + Graph Construction
        ML-->>API: ExplainResponse (top_genes, top_pathways, cytoscape_nodes/edges)
    end
    API-->>FE: JSON payloads
    FE-->>U: Render Origin view (01-08), Pathway graph, and 3D Organ Map

    opt Multi-Site Biopsies
        U->>FE: Open Clonal view
        FE->>API: POST /api/v1/evolve (patient_id, biopsies)
        API->>SVC: engine.evolve(...)
        SVC-->>API: EvolveResponse (tree nodes/edges, truncal/shared/private, distance_matrix)
        API-->>FE: Render D3 clonal tree & OncoPrint matrix
    end
```

---

## Mathematical Formulation

### 1. Observation-Masked Representation

Let $\mathcal{G} = \lbrace g_1, \dots, g_G \rbrace$ be the canonical HGNC gene universe. Clinical panels assay only a subset of genes; each sample is encoded as $(x, m)$:

$$
x \in \mathbb{R}^G, \qquad m \in \lbrace 0, 1 \rbrace^G, \qquad \tilde{x} = x \odot m
$$

where $m_j = 1$ means gene $g_j$ was covered by the panel and $m_j = 0$ marks it as unsequenced (distinct from wild-type $x_j = 0, m_j = 1$).

### 2. Calibration, Conformal Sets, and Abstention

Logits $z \in \mathbb{R}^{|\mathcal{Y}|}$ are calibrated on a held-out calibration split using a learned temperature $T > 0$:

$$
p_k(x, m) = \frac{\exp(z_k / T)}{\sum_{j=1}^{|\mathcal{Y}|} \exp(z_j / T)}
$$

Using non-conformity score $s(x, m, y) = 1 - p_y(x, m)$, split conformal prediction produces a prediction set with finite-sample marginal coverage guarantee $1 - \alpha$:

$$
C_\alpha(x, m) = \left\lbrace y \in \mathcal{Y} : 1 - p_y(x, m) \le \hat{q}_{1-\alpha} \right\rbrace
$$

Samples whose normalized predictive entropy exceeds $\tau$ (or fail panel coverage checks) are flagged for manual review:

$$
\text{Abstain}(x, m) = \mathbb{I}\left( \frac{-\sum_{k=1}^{|\mathcal{Y}|} p_k \log p_k}{\log |\mathcal{Y}|} > \tau \right)
$$

---

## MAP-Net Architecture

```mermaid
flowchart TD
    X["Mutation Vector x"] --> E["Gene Embedding + Value Projection"]
    M["Observation Mask m"] --> E
    E --> P["Mask-Normalized Pathway Pooling\n(MSigDB / Hallmark Pathways)"]
    P --> S["Multi-Head Pathway Self-Attention"]
    S --> L["Classifier Head -> Logits z"]
    L --> T["Temperature Scaling: softmax(z / T)"]
    T --> C["Split Conformal Set C_alpha(x, m)\n+ Coverage-Aware Abstention"]
```

---

## Verified Benchmark Results

All metrics below are reproduced directly from the JSON summaries under `outputs/`.

### 1. TCGA Multi-Omics Suite (5-Fold CV, 33 Types, 9,875 Samples)

Source: `outputs/tcga_results/tcga_summary.json` (`k_rna = 1200`, `k_snv = 300`).

| Model | Top-1 Acc | Top-3 Acc | Macro F1 | Macro AUROC | Rare-Class F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ensemble_TCGA_multiomics** | **0.9534** | **0.9972** | **0.9290** | **0.9988** | **0.9145** |
| XGB_RNA_plus_SNV | 0.9525 | 0.9957 | 0.9267 | 0.9987 | 0.9113 |
| LGBM_RNA_only | 0.9510 | 0.9948 | 0.9250 | 0.9985 | 0.9090 |
| LGBM_RNA_plus_SNV | 0.9506 | 0.9949 | 0.9258 | 0.9984 | 0.9105 |
| MLP_RNA_plus_SNV | 0.9463 | 0.9955 | 0.9210 | 0.9983 | 0.9053 |

### 2. MSK-IMPACT v3.1 Suite (5-Fold CV, 28 Types, 1,357 Features)

Source: `outputs/v3_results/v31_ablation_summary.json` (`n_features_clean_base = 1091`, `n_features_hotspots_arms = 1357`).

| Model | Top-1 Acc | Top-3 Acc | Macro F1 | Macro AUROC | Rare-Class F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ensemble_v31_prior_tuned** | **0.7053** | 0.8554 | **0.5969** | **0.9623** | **0.5622** |
| Ensemble_v31_clean | 0.6975 | **0.8583** | 0.5698 | 0.9621 | 0.5344 |
| LGBM_v31_hotspots_arms | 0.6960 | 0.8471 | 0.5675 | 0.9541 | 0.5295 |
| XGB_v31_hotspots_arms | 0.6909 | 0.8411 | 0.5554 | 0.9565 | 0.5179 |
| CatBoost_v31_hotspots_arms | 0.6851 | 0.8500 | 0.5524 | 0.9599 | 0.5168 |
| LGBM_v31_clean_base (1,091 feat.) | 0.6823 | 0.8422 | 0.5413 | 0.9517 | 0.5004 |

Top contributing features (fold 0 gain): `seg_mean_q10`, `seg_abs_std`, `seg_mean_q90`, `vaf_median`, `vaf_max`, `seg_fga`, `clin_tumor_purity`, `vaf_mean`, `vaf_std`, `seg_abs_mean`, `seg_log_cnt`, `chr6_loss`, `chr1_gain`, `sbs_tstv`, `clin_tmb_nonsynonymous`.

### 3. Locked v1 Mutation-Only Baseline

Source: `outputs/ieee_results/ieee_summary.json` and `outputs/ieee_results/msk_impact_summary.json`.

| Dataset | Model | Top-1 Acc | Top-3 Acc | Macro F1 | Macro AUROC | Rare-Class F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TCGA (96 genes, 25 types) | **MAP-Net** | **0.3795** | **0.5898** | **0.3001** | **0.8306** | 0.1152 |
| TCGA (96 genes, 25 types) | LightGBM | 0.3167 | 0.5072 | 0.2849 | 0.7949 | **0.1260** |
| TCGA (96 genes, 25 types) | PathDNN | 0.3031 | 0.5283 | 0.2065 | 0.7757 | 0.0385 |
| TCGA (96 genes, 25 types) | MLP | 0.2437 | 0.4096 | 0.1368 | 0.7811 | 0.0082 |
| TCGA (96 genes, 25 types) | GeneGCN | 0.1379 | 0.3584 | 0.0443 | 0.6616 | 0.0000 |
| MSK-IMPACT (411 genes, 28 types) | **MAP-Net** | **0.4815** | **0.6716** | 0.3105 | **0.8759** | 0.2652 |
| MSK-IMPACT (411 genes, 28 types) | LightGBM | 0.4754 | 0.6534 | **0.3464** | 0.8462 | **0.3044** |
| MSK-IMPACT (411 genes, 28 types) | PathDNN | 0.3129 | 0.5394 | 0.1488 | 0.7824 | 0.1036 |
| MSK-IMPACT (411 genes, 28 types) | GeneGCN | 0.1612 | 0.3871 | 0.0099 | 0.5977 | 0.0000 |
| MSK-IMPACT (411 genes, 28 types) | MLP | 0.1531 | 0.3466 | 0.0357 | 0.7572 | 0.0189 |

### 4. Panel Missingness Stress Test (Top-1 Accuracy)

| Cohort | Observed Genes | MAP-Net | LightGBM (NaN) | LightGBM (Zero) |
| :--- | :---: | :---: | :---: | :---: |
| TCGA | 25 / 96 | **0.3270** | 0.2526 | 0.2526 |
| TCGA | 50 / 96 | **0.3652** | 0.2928 | 0.2928 |
| TCGA | 75 / 96 | **0.3768** | 0.2997 | 0.2997 |
| TCGA | 96 / 96 | **0.3795** | 0.3167 | 0.3167 |
| MSK-IMPACT | 50 / 411 | **0.4019** | 0.3621 | 0.3621 |
| MSK-IMPACT | 150 / 411 | **0.4606** | 0.4518 | 0.4518 |
| MSK-IMPACT | 300 / 411 | **0.4774** | 0.4727 | 0.4727 |
| MSK-IMPACT | 411 / 411 | **0.4815** | 0.4754 | 0.4754 |

### 5. Zero-Shot Transfer (`MSK-IMPACT -> TCGA`, N = 9,591, 96 Shared Genes)

| Model | Top-1 Acc | Top-3 Acc | Macro F1 |
| :--- | :---: | :---: | :---: |
| **MAP-Net** | **0.3069** | **0.4469** | **0.1607** |
| LightGBM (NaN) | 0.2666 | 0.4127 | 0.1556 |
| LightGBM (Zero) | 0.2666 | 0.4127 | 0.1556 |

### 6. Calibration, Conformal, XAI, and Clonal Metrics

| Suite | Metric | TCGA | MSK-IMPACT |
| :--- | :--- | :---: | :---: |
| Calibration | ECE | `0.0234` | `0.0500` |
| Calibration | Brier Score | `0.7411` | `0.6536` |
| Calibration | NLL | `2.1535` | `1.9070` |
| Conformal (alpha = 0.10) | Empirical Coverage | `0.8990` | `0.9218` |
| Conformal (alpha = 0.10) | Mean Set Size | `10.88` | `10.58` |
| Conformal (alpha = 0.10) | Abstention Rate | `0.0355` | `0.0074` |
| XAI (50-gene subsample) | Pathway Jaccard@3 / Spearman | `0.8220` / `0.6770` | -- |
| XAI (50-gene subsample) | Gene Jaccard@5 / Spearman | `0.8755` / `0.9384` | -- |
| Clonal Evolution (synthetic) | Edge Precision / Recall / F1 | `0.7333` / `0.7333` / `0.7333` | -- |

---

## Repository Layout

```text
Genovaire/
├── backend/
│   ├── app/
│   │   ├── api/routes.py                  # /api/v1 endpoints and curated demo payloads
│   │   ├── schemas/contracts.py           # Pydantic v2 request/response schemas
│   │   ├── services/inference.py          # Artifact loader, prediction, XAI, evolution engine
│   │   └── main.py                        # FastAPI initialization and CORS middleware
│   └── tests/                             # Pytest suite (phases 1-5 + v2 upgrades)
├── configs/
│   └── base.yaml                          # Model, ontology, and conformal hyperparameters
├── database/                              # Reference TSV/SQLite records
├── docs/
│   └── v3_goals.md                        # v3 engineering targets and roadmap
├── experiments/
│   ├── audit_data.py                      # Dataset integrity & class balance checks
│   ├── run_ieee_suite.py                  # v1 TCGA benchmark suite
│   ├── run_msk_impact.py                  # MSK-IMPACT & zero-shot transfer suite
│   ├── run_tcga_multiomics.py             # 33-type TCGA RNA + SNV ensemble CV
│   ├── run_tcga_panel_sweep.py            # Clinical RNA-panel degradation sweep
│   ├── run_tcga_conformal_robustness.py   # Missing-modality & RAPS/Mondrian conformal test
│   ├── run_tcga_xai_faithfulness.py       # Deletion faithfulness proof
│   ├── run_v2_1_suite.py                  # v2.1 CV benchmark
│   ├── run_v2_ablations.py                # v2 ablation suite
│   ├── run_v2_champion.py                 # v2 champion model export
│   ├── run_v3_suite.py                    # v3 MSK-IMPACT benchmark
│   ├── run_v3_1_ablation.py               # v3.1 hotspots + chromosome arms ablation
│   └── finalize_v3_assets.py              # Figures and LaTeX table generation
├── frontend/
│   ├── public/                            # Favicons, manifest, service worker, Z-Anatomy GLBs
│   └── src/
│       ├── api/client.ts                  # Typed REST client
│       ├── hooks/useHeavyScroll.ts        # GSAP ticker-driven damped smooth scroll
│       ├── components/
│       │   ├── anatomy3d/OrganMapper3D.tsx        # Three.js Z-Anatomy organ & tropism viewer
│       │   ├── audio/AmbientSound.tsx             # Persistent YouTube IFrame ambient soundbar
│       │   ├── evolution/ClonalTree.tsx           # D3 clonal lineage tree & OncoPrint matrix
│       │   ├── landing/LandingPage.tsx            # Hero showcase & product walkthrough
│       │   ├── network/PathwayNetwork.tsx         # Interactive Gene -> Pathway -> Origin graph
│       │   ├── overview/OriginConformalView.tsx   # Sections 01-08 origin & conformal dashboard
│       │   ├── sample/TumorSampleSetup.tsx        # 3-card interactive sample builder
│       │   ├── sidebar/MutationProfilePanel.tsx   # Mutation profile editor panel
│       │   └── ui/SegmentedControl.tsx            # Shared segmented toggle control
│       ├── App.tsx                        # Routing, state, navbar, persistent audio provider
│       ├── index.css                      # Tailwind v4 layers and animation keyframes
│       └── main.tsx                       # React entrypoint
├── ml/
│   ├── calibration/
│   │   ├── calibrate.py                   # Temperature scaling
│   │   └── conformal.py                   # Split conformal prediction sets
│   ├── data/
│   │   ├── harmonizer.py                  # HGNC / OncoTree harmonization
│   │   ├── ontologies.py                  # Canonical gene/pathway definitions
│   │   ├── panel_masker.py                # Observation mask construction
│   │   ├── panel_matrix.py                # Matrix builders
│   │   ├── rich_features.py               # VAF, CNA/arm, SBS, clinical feature builders
│   │   └── splits.py                      # Stratified CV splits
│   ├── evaluation/metrics.py              # Top-k, F1, AUROC, ECE, Brier, bootstrap CI
│   ├── evolution/
│   │   ├── clonal_tree.py                 # Multi-site tree reconstruction (MST)
│   │   └── synthetic_bench.py             # Synthetic lineage benchmark
│   ├── models/
│   │   ├── map_net.py                     # MAP-Net architecture
│   │   ├── baselines_deep.py              # MLP, PathDNN, GeneGCN
│   │   ├── baselines_tree.py              # LightGBM, XGBoost, CatBoost wrappers
│   │   └── trainer.py                     # Training & evaluation loop
│   └── xai/pathway_xai.py                 # Gene and pathway attribution engine
├── outputs/                               # Verified JSON metrics, figures, and LaTeX tables
├── app.py                                 # Root application entrypoint
├── Dockerfile                             # Container build definition
├── launch.bat                             # Windows local launcher
├── pyproject.toml                         # Python project metadata
└── requirements.txt                       # Python dependencies
```

---

## Frontend Views and Modules

| View | Component | Key Libraries | Capabilities |
| :--- | :--- | :--- | :--- |
| Home | `LandingPage.tsx` | Framer Motion, GSAP | Full-bleed dark hero, walkthrough sections, smooth heavy scroll |
| Setup | `TumorSampleSetup.tsx` | Framer Motion | 3-card interactive builder for sample/biopsy site, mutated genes, gene panel, alpha coverage, file upload |
| Origin | `OriginConformalView.tsx` | Recharts, D3.js | Sections 01-08: top prediction, sample KPIs, safe shortlist, probability curve & cutoff, candidate radar, gene saliency, alluvial pathway flow, benchmark comparison |
| Pathway | `PathwayNetwork.tsx` | Cytoscape.js, SVG | Signal flow network with fullscreen mode, top pathways/drivers chart, gene-pathway-origin connections |
| Clonal | `ClonalTree.tsx` | D3.js | Multi-site phylogenetic tree (8-site demo, 9 nodes, 4 levels), truncal/shared/private OncoPrint matrix, site distance heatmap |
| 3D Map | `OrganMapper3D.tsx` | Three.js, Z-Anatomy GLBs | Clearcoat glass organs, skeletal x-ray, lymphatic nodes, pulsing origin/biopsy beacons, traveling tropism arc, click-to-focus camera transitions, fullscreen mode |

---

## REST API Reference

Base prefix: `/api/v1`

| Method | Endpoint | Request | Response |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | -- | `status`, `model_loaded`, `n_genes`, `n_classes` |
| `POST` | `/predict` | `sample_id`, `mutations`, `sequenced_genes`, `alpha` | `top_prediction`, `top_k`, `conformal_set`, `entropy_ratio`, `abstain`, `panel_completeness`, `observed_genes_count`, `inference_ms` |
| `POST` | `/explain` | `sample_id`, `mutations`, `sequenced_genes` | `predicted_origin`, `top_genes`, `top_pathways`, `cytoscape_nodes`, `cytoscape_edges` |
| `POST` | `/evolve` | `patient_id`, `biopsies[]`, `is_synthetic_demo` | Phylogenetic tree nodes/edges, truncal/shared/private mutations, `distance_matrix` |
| `GET` | `/benchmark/summary` | -- | Verified TCGA Multi-Omics and MSK-IMPACT v3.1 5-fold CV summaries (legacy fallback) |
| `GET` | `/cohorts/demo` | -- | Curated 30-gene single-biopsy demos (`DEMO_LUAD_50GENE`, `DEMO_COADREAD_FULL`, `DEMO_LOW_COVERAGE_OOD`) and 8-site synthetic evolution demo |

---

## Configuration

Core hyperparameters live in `configs/base.yaml`:

- Canonical gene universe and MSigDB / Hallmark pathway mappings
- MAP-Net hidden dimensions, dropout, attention heads, and optimizer settings
- Temperature scaling and split conformal target coverage (`alpha = 0.10` / `0.05`)
- Entropy abstention threshold (`tau`) and minimum panel coverage rules

---

## Quickstart

### Prerequisites

- Python 3.11+
- Node.js 20+ and npm

### 1. Backend

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
uvicorn backend.app.main:app --reload --port 8000
```

API server runs at `http://localhost:8000` (OpenAPI docs at `http://localhost:8000/docs`).

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend runs at `http://localhost:5173`. Production type-check and build:

```bash
cd frontend
npx tsc --noEmit
npm run build
```

---

## Running Tests

```bash
pytest -v
```

Test coverage under `backend/tests/`:
- `test_phase1_data.py` — HGNC harmonization, masking, split integrity
- `test_phase2_models.py` — MAP-Net and baseline forward/training checks
- `test_phase3_cal_xai.py` — Temperature scaling, conformal sets, XAI outputs
- `test_phase4_evolution.py` — Clonal tree reconstruction and distance matrix
- `test_phase5_api.py` — FastAPI endpoint contracts
- `test_v2_upgrades.py` — v2 regression and upgrade checks

---

## Reproducing Benchmarks

```bash
# Locked v1 mutation-only baselines
python -m experiments.run_ieee_suite
python -m experiments.run_msk_impact

# TCGA Multi-Omics 33-type suite
python -m experiments.run_tcga_multiomics
python -m experiments.run_tcga_panel_sweep
python -m experiments.run_tcga_conformal_robustness
python -m experiments.run_tcga_xai_faithfulness

# MSK-IMPACT v3 / v3.1 suites
python -m experiments.run_v3_suite
python -m experiments.run_v3_1_ablation
```

---

## Deployment

A container definition is provided in `Dockerfile` at the repository root. Build and run with:

```bash
docker build -t genovaire .
docker run -p 8000:8000 genovaire
```

For Windows local startup, run `launch.bat` from the repository root.
