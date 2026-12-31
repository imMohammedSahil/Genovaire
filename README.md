# Genovaire

**Live Demo:** [genovaire.vercel.app](https://genovaire.vercel.app/)

Mask-aware conformal Cancer of Unknown Primary (CUP) tissue-of-origin prediction, pathway-level explainability (XAI), and clonal evolution analysis.

Genovaire addresses **panel missingness** across heterogeneous clinical sequencing assays (small targeted panels vs. whole-exome cohorts) by separating unsequenced genes from true wild-type genes using an explicit observation mask $m \in \{0, 1\}^G$, calibrating predictive uncertainty via temperature scaling and split conformal prediction, and exposing biological attributions and multi-region clonal phylogenies through a FastAPI + React/TypeScript web platform.

---

## System Architecture

```mermaid
flowchart LR
    A["Targeted / Exome Input\n(mutations x, sequenced_genes m)"] --> B["HGNC & OncoTree\nHarmonizer + Panel Masker"]
    B --> C["MAP-Net\n(Mask-Aware Pathway Attention)"]
    C --> D["Temperature Scaling (T)\n+ Split Conformal Set C(X)"]
    C --> E["Pathway & Gene\nAttribution Engine (XAI)"]
    B --> F["Clonal Evolution Engine\n(Neighbor-Joining / MST)"]
    D --> G["FastAPI REST Service\n/api/v1/*"]
    E --> G
    F --> G
    G --> H["React + TypeScript UI\nCytoscape | D3.js | Three.js"]
```

---

## Problem Formulation

### 1. Observation-Masked Representation

Let $\mathcal{G} = \{g_1, \dots, g_G\}$ be the canonical HGNC gene universe. For a tumor sample, clinical sequencing panels only assay a subset of genes. We represent each sample as a pair $(x, m)$:

$$
x \in \mathbb{R}^G, \qquad m \in \{0, 1\}^G
$$

where $m_j = 1$ indicates gene $g_j$ was covered by the assay panel and $m_j = 0$ indicates $g_j$ was unsequenced (as opposed to wild-type $x_j = 0, m_j = 1$). Effective feature values are masked as $\tilde{x} = x \odot m$.

### 2. MAP-Net Architecture

```mermaid
flowchart TD
    X["Mutation Vector x"] --> E["Gene Embedding + Value Projection"]
    M["Observation Mask m"] --> E
    E --> P["Mask-Normalized Pathway Pooling\n(MSigDB / Hallmark Pathways)"]
    P --> S["Multi-Head Pathway Self-Attention"]
    S --> L["Classifier Head -> Logits z"]
    L --> T["Temperature Scaling: softmax(z / T)"]
    T --> C["Conformal Set C_alpha(x, m) + Abstention"]
```

### 3. Calibration, Conformal Sets, and Abstention

Raw logits $z \in \mathbb{R}^{|\mathcal{Y}|}$ are calibrated on a held-out calibration split using a learned temperature $T > 0$:

$$
p_k(x, m) = \frac{\exp(z_k / T)}{\sum_{j=1}^{|\mathcal{Y}|} \exp(z_j / T)}
$$

Using non-conformity score $s(x, m, y) = 1 - p_y(x, m)$, split conformal prediction constructs a prediction set with finite-sample marginal coverage guarantee $1 - \alpha$:

$$
C_\alpha(x, m) = \left\{ y \in \mathcal{Y} \;:\; 1 - p_y(x, m) \le \hat{q}_{1-\alpha} \right\}
$$

Samples with normalized predictive entropy exceeding the abstention threshold $\tau$ are flagged for clinical review:

$$
\text{Abstain}(x, m) = \mathbb{I}\left( \frac{-\sum_{k=1}^{|\mathcal{Y}|} p_k \log p_k}{\log |\mathcal{Y}|} > \tau \right)
$$

---

## Verified Benchmark Results

### Latest v2/v3 Suites (`outputs/tcga_results/tcga_summary.json` & `outputs/v3_results/v31_ablation_summary.json`)

| Suite | Model | Top-1 Acc | Top-3 Acc | Macro F1 | Macro AUROC | Rare-Class F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **TCGA Multi-Omics** (33 types, 9,875 samples) | **Ensemble_TCGA_multiomics** | **0.9534** | **0.9972** | **0.9290** | **0.9988** | **0.9145** |
| TCGA Multi-Omics (33 types) | XGB_RNA_plus_SNV | 0.9525 | 0.9957 | 0.9267 | 0.9987 | 0.9113 |
| TCGA Multi-Omics (33 types) | LGBM_RNA_only | 0.9510 | 0.9948 | 0.9250 | 0.9985 | 0.9090 |
| TCGA Multi-Omics (33 types) | LGBM_RNA_plus_SNV | 0.9506 | 0.9949 | 0.9258 | 0.9984 | 0.9105 |
| TCGA Multi-Omics (33 types) | MLP_RNA_plus_SNV | 0.9463 | 0.9955 | 0.9210 | 0.9983 | 0.9053 |
| **MSK-IMPACT v3.1** (28 types, 1,357 features) | **Ensemble_v31_prior_tuned** | **0.7053** | 0.8554 | **0.5969** | **0.9623** | **0.5622** |
| MSK-IMPACT v3.1 (28 types) | Ensemble_v31_clean | 0.6975 | **0.8583** | 0.5698 | 0.9621 | 0.5344 |
| MSK-IMPACT v3.1 (28 types) | LGBM_v31_hotspots_arms | 0.6960 | 0.8471 | 0.5675 | 0.9541 | 0.5295 |
| MSK-IMPACT v3.1 (28 types) | XGB_v31_hotspots_arms | 0.6909 | 0.8411 | 0.5554 | 0.9565 | 0.5179 |
| MSK-IMPACT v3.1 (28 types) | CatBoost_v31_hotspots_arms | 0.6851 | 0.8500 | 0.5524 | 0.9599 | 0.5168 |

### Legacy v1 Baseline (`outputs/ieee_results/ieee_summary.json` & `outputs/ieee_results/msk_impact_summary.json`)

### 1. Internal Cohort Performance

| Dataset | Model | Top-1 Acc | Top-3 Acc | Macro F1 | Macro AUROC | Rare-Class F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **TCGA** (96 genes, 25 types) | **MAP-Net** | **0.3795** | **0.5898** | **0.3001** | **0.8306** | 0.1152 |
| TCGA (96 genes, 25 types) | LightGBM | 0.3167 | 0.5072 | 0.2849 | 0.7949 | **0.1260** |
| TCGA (96 genes, 25 types) | PathDNN | 0.3031 | 0.5283 | 0.2065 | 0.7757 | 0.0385 |
| TCGA (96 genes, 25 types) | MLP | 0.2437 | 0.4096 | 0.1368 | 0.7811 | 0.0082 |
| TCGA (96 genes, 25 types) | GeneGCN | 0.1379 | 0.3584 | 0.0443 | 0.6616 | 0.0000 |
| **MSK-IMPACT** (411 genes, 28 types) | **MAP-Net** | **0.4815** | **0.6716** | 0.3105 | **0.8759** | 0.2652 |
| MSK-IMPACT (411 genes, 28 types) | LightGBM | 0.4754 | 0.6534 | **0.3464** | 0.8462 | **0.3044** |
| MSK-IMPACT (411 genes, 28 types) | PathDNN | 0.3129 | 0.5394 | 0.1488 | 0.7824 | 0.1036 |
| MSK-IMPACT (411 genes, 28 types) | GeneGCN | 0.1612 | 0.3871 | 0.0099 | 0.5977 | 0.0000 |
| MSK-IMPACT (411 genes, 28 types) | MLP | 0.1531 | 0.3466 | 0.0357 | 0.7572 | 0.0189 |

- **TCGA Bootstrap 95% CI (MAP-Net Top-1):** `[0.3536, 0.4048]` (McNemar vs. LightGBM $p = 3.50 \times 10^{-11}$)
- **MSK-IMPACT Bootstrap 95% CI (MAP-Net Top-1):** `[0.4572, 0.5064]` ($N = 10{,}376$ samples)

### 2. Panel Missingness Stress Test (Top-1 Accuracy)

Models trained on the full canonical gene set are evaluated under random panel sub-sampling without retraining.

| Cohort | Observed Genes | MAP-Net | LightGBM (NaN) | LightGBM (Zero) |
| :--- | :---: | :---: | :---: | :---: |
| **TCGA** | 25 / 96 | **0.3270** | 0.2526 | 0.2526 |
| TCGA | 50 / 96 | **0.3652** | 0.2928 | 0.2928 |
| TCGA | 75 / 96 | **0.3768** | 0.2997 | 0.2997 |
| TCGA | 96 / 96 | **0.3795** | 0.3167 | 0.3167 |
| **MSK-IMPACT** | 50 / 411 | **0.4019** | 0.3621 | 0.3621 |
| MSK-IMPACT | 150 / 411 | **0.4606** | 0.4518 | 0.4518 |
| MSK-IMPACT | 300 / 411 | **0.4774** | 0.4727 | 0.4727 |
| MSK-IMPACT | 411 / 411 | **0.4815** | 0.4754 | 0.4754 |

### 3. Zero-Shot Cross-Cohort Transfer (`MSK-IMPACT -> TCGA`)

Evaluated on $N = 9{,}591$ TCGA samples over the $96$ shared genes without fine-tuning:

| Model | Top-1 Acc | Top-3 Acc | Macro F1 |
| :--- | :---: | :---: | :---: |
| **MAP-Net** | **0.3069** | **0.4469** | **0.1607** |
| LightGBM (NaN) | 0.2666 | 0.4127 | 0.1556 |
| LightGBM (Zero) | 0.2666 | 0.4127 | 0.1556 |

### 4. Calibration, Conformal Prediction, XAI Stability, and Evolution

| Evaluation Suite | Metric | TCGA | MSK-IMPACT |
| :--- | :--- | :---: | :---: |
| **Calibration** | ECE | `0.0234` | `0.0500` |
| **Calibration** | Brier Score | `0.7411` | `0.6536` |
| **Calibration** | NLL | `2.1535` | `1.9070` |
| **Conformal ($\alpha = 0.10$)** | Empirical Coverage | `0.8990` | `0.9218` |
| **Conformal ($\alpha = 0.10$)** | Mean Set Size | `10.88` | `10.58` |
| **Conformal ($\alpha = 0.10$)** | Abstention Rate | `0.0355` | `0.0074` |
| **XAI (50-gene subsampling)** | Pathway Jaccard@3 / Spearman | `0.8220` / `0.6770` | -- |
| **XAI (50-gene subsampling)** | Gene Jaccard@5 / Spearman | `0.8755` / `0.9384` | -- |
| **Clonal Evolution (Synthetic)** | Edge Precision / Recall / F1 | `0.7333` / `0.7333` / `0.7333` | -- |

---

## Repository Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── api/routes.py          # REST endpoints (/predict, /explain, /evolve, /health, ...)
│   │   ├── schemas/contracts.py   # Pydantic request/response contracts
│   │   ├── services/inference.py  # Artifact loading, inference, XAI, conformal wrapper
│   │   └── main.py                # FastAPI app & CORS configuration
│   └── tests/                     # Pytest suite covering Phases 1-5 (9 tests)
├── configs/base.yaml              # Training, ontology, and conformal hyperparameters
├── data/processed/
│   ├── artifacts/                 # Trained TCGA MAP-Net weights & metadata
│   └── artifacts_msk/             # Trained MSK-IMPACT MAP-Net weights & metadata
├── experiments/
│   ├── audit_data.py              # Dataset integrity & class balance audit
│   ├── run_ieee_suite.py          # Full TCGA benchmark, calibration, XAI & evolution suite
│   └── run_msk_impact.py          # MSK-IMPACT + zero-shot MSK->TCGA transfer suite
├── frontend/
│   └── src/
│       ├── api/client.ts          # Typed FastAPI client
│       ├── components/
│       │   ├── network/PathwayNetwork.tsx   # Cytoscape.js Gene -> Pathway -> Origin graph
│       │   ├── evolution/ClonalTree.tsx     # D3.js phylogenetic clonal tree
│       │   └── anatomy3d/OrganMapper3D.tsx  # Three.js anatomical site & tropism viewer
│       └── App.tsx                # Main dashboard, upload/QC, conformal set viewer
├── ml/
│   ├── calibration/               # Temperature scaling & split conformal prediction
│   ├── data/                      # HGNC/OncoTree harmonizer, panel masker, splits
│   ├── evaluation/                # Accuracy, calibration, conformal & bootstrap metrics
│   ├── evolution/                 # Clonal tree reconstruction & synthetic benchmark
│   ├── models/                    # MAP-Net, LightGBM, MLP, PathDNN, GeneGCN, trainer
│   └── xai/                       # Pathway and gene attribution engine
├── outputs/ieee_results/          # Verified JSON benchmark summaries
├── project_development_plan.md    # Phased roadmap (Phases 0-7)
└── research_gap.md                # Literature gap analysis & formal problem statement
```

---

## REST API Reference

Base prefix: `/api/v1`

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, loaded artifact metadata (`n_genes`, `n_classes`). |
| `POST` | `/predict` | Returns top-k calibrated probabilities, conformal set $C_\alpha(X)$, entropy ratio, abstention flag, and panel QC metrics. |
| `POST` | `/explain` | Returns top gene/pathway attributions and Cytoscape graph elements (`Gene -> Pathway -> Origin`). |
| `POST` | `/evolve` | Reconstructs clonal phylogenetic tree, truncal/branch/private mutations, and pairwise divergence matrix across biopsies. |
| `GET` | `/benchmark/summary` | Serves updated TCGA Multi-Omics & MSK-IMPACT v3.1 verified metrics (legacy fallback). |
| `GET` | `/cohorts/demo` | Provides curated single-biopsy profiles and a labeled synthetic multi-region evolution demo. |

---

## Quickstart

### Prerequisites

- Python 3.11+
- Node.js 20+ and npm

### 1. Backend Setup & Tests

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
pytest -v
```

Start the FastAPI server on port `8000`:

```bash
uvicorn backend.app.main:app --reload --port 8000
```

### 2. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser. To verify the production TypeScript and Vite bundle:

```bash
cd frontend
npm run build
```

### 3. Reproducing Benchmarks

```bash
python -m experiments.run_ieee_suite
python -m experiments.run_msk_impact
```

---

## Roadmap Status

- **Phases 0-6 (Complete):** Data harmonization, MAP-Net, temperature scaling + split conformal prediction, pathway XAI, clonal evolution engine, TCGA & MSK-IMPACT benchmarks, FastAPI backend, and React/Cytoscape/D3/Three.js frontend.
- **Phase 7 (Scheduled):** Dockerization (`docker-compose.yml`), full end-to-end integration verification, and IEEE `IEEEtran` manuscript assembly.
