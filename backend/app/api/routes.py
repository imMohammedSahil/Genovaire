"""FastAPI v1 endpoints for prediction, explanation, clonal evolution, and demo cohorts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from fastapi import APIRouter, HTTPException

from backend.app.schemas.contracts import (
    EvolveRequest,
    EvolveResponse,
    ExplainResponse,
    MutationSampleInput,
    PredictResponse,
)
from backend.app.services.inference import engine

router = APIRouter(prefix="/api/v1", tags=["OncoOrigin"])
ROOT = Path(__file__).resolve().parents[3]


@router.get("/health")
def health_check() -> Dict[str, object]:
    return {"status": "ok", "model_loaded": engine.loaded, "n_genes": len(engine.genes), "n_classes": len(engine.classes)}


@router.post("/predict", response_model=PredictResponse)
def predict_origin(payload: MutationSampleInput) -> Dict[str, object]:
    try:
        return engine.predict(payload.sample_id, payload.mutations, payload.sequenced_genes, payload.alpha)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/explain", response_model=ExplainResponse)
def explain_origin(payload: MutationSampleInput) -> Dict[str, object]:
    try:
        return engine.explain(payload.sample_id, payload.mutations, payload.sequenced_genes)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/evolve", response_model=EvolveResponse)
def evolve_tumor(payload: EvolveRequest) -> Dict[str, object]:
    try:
        biopsies = [b.model_dump() for b in payload.biopsies]
        return engine.evolve(payload.patient_id, biopsies, payload.is_synthetic_demo)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@router.get("/benchmark/summary")
def get_benchmark_summary() -> Dict[str, object]:
    v31_path = ROOT / "outputs" / "v3_results" / "v31_ablation_summary.json"
    tcga_path = ROOT / "outputs" / "tcga_results" / "tcga_summary.json"
    legacy_path = ROOT / "outputs" / "ieee_results" / "ieee_summary.json"

    payload: Dict[str, object] = {}
    if tcga_path.exists():
        tcga_raw = json.loads(tcga_path.read_text())
        tcga_ens = tcga_raw.get("cv_5fold_mean_std", {}).get("Ensemble_TCGA_multiomics", {})
        payload["tcga_multiomics"] = {
            "label": "TCGA Multi-Omics",
            "model": "Ensemble_TCGA_multiomics",
            "n_samples": tcga_raw.get("n_samples"),
            "n_classes": tcga_raw.get("n_classes"),
            "metrics": {
                k: round(float(v["mean"]), 6)
                for k, v in tcga_ens.items()
                if isinstance(v, dict) and "mean" in v
            },
            "cv_5fold_mean_std": tcga_raw.get("cv_5fold_mean_std", {}),
        }

    if v31_path.exists():
        v31_raw = json.loads(v31_path.read_text())
        v31_ens = v31_raw.get("cv_5fold_mean_std", {}).get("Ensemble_v31_prior_tuned", {})
        payload["msk_impact_v31"] = {
            "label": "MSK-IMPACT v3.1",
            "model": "Ensemble_v31_prior_tuned",
            "n_features": v31_raw.get("n_features_hotspots_arms"),
            "n_classes": 28,
            "metrics": {
                k: round(float(v["mean"]), 6)
                for k, v in v31_ens.items()
                if isinstance(v, dict) and "mean" in v
            },
            "cv_5fold_mean_std": v31_raw.get("cv_5fold_mean_std", {}),
        }

    if payload:
        payload["default_cohort"] = "tcga_multiomics" if "tcga_multiomics" in payload else "msk_impact_v31"
        return payload

    if not legacy_path.exists():
        raise HTTPException(status_code=404, detail="Benchmark summary not generated yet.")
    return json.loads(legacy_path.read_text())


@router.get("/cohorts/demo")
def get_demo_cases() -> Dict[str, object]:
    """Curated demo cases for immediate frontend exploration."""
    return {
        "single_biopsies": [
            {
                "sample_id": "DEMO_LUAD_50GENE",
                "description": "Lung Adenocarcinoma (30-gene panel, 7-driver multi-pathway profile)",
                "mutations": {"KRAS": 1, "EGFR": 1, "STK11": 1, "NF1": 1, "SMARCA4": 1, "CDKN2A": 1, "ATM": 1, "BRAF": 0},
                "sequenced_genes": ["EGFR", "KRAS", "STK11", "NF1", "MET", "ALK", "RET", "BRAF", "PIK3CA", "PTEN", "AKT1", "ERBB2", "FGFR2", "FGFR3", "APC", "CTNNB1", "SMAD4", "CDKN2A", "RB1", "ATM", "BRCA1", "BRCA2", "ARID1A", "SETD2", "SMARCA4", "IDH1", "IDH2", "ATRX", "FBXW7", "NOTCH1"],
            },
            {
                "sample_id": "DEMO_COADREAD_FULL",
                "description": "Colorectal Adenocarcinoma (30-gene panel, 8-driver WNT/RTK/TGF-β/DDR profile)",
                "mutations": {"APC": 1, "KRAS": 1, "SMAD4": 1, "PIK3CA": 1, "FBXW7": 1, "ARID1A": 1, "ATM": 1, "PTEN": 1, "BRAF": 0},
                "sequenced_genes": ["APC", "KRAS", "SMAD4", "PIK3CA", "FBXW7", "ARID1A", "ATM", "PTEN", "BRAF", "EGFR", "STK11", "NF1", "MET", "ALK", "RET", "AKT1", "ERBB2", "FGFR2", "FGFR3", "CTNNB1", "CDKN2A", "RB1", "BRCA1", "BRCA2", "SETD2", "SMARCA4", "IDH1", "IDH2", "ATRX", "NOTCH1"],
            },
            {
                "sample_id": "DEMO_LOW_COVERAGE_OOD",
                "description": "Sparse 5-gene panel triggering Coverage-Aware Abstention",
                "mutations": {"KRAS": 1},
                "sequenced_genes": ["KRAS", "BRAF", "EGFR", "PIK3CA", "APC"],
            },
        ],
        "evolution_demo": {
            "patient_id": "SYNTHETIC_LINEAGE_01",
            "is_synthetic_demo": True,
            "biopsies": [
                {
                    "site_name": "Primary_Lung",
                    "mutations": {"EGFR": 1, "KRAS": 1},
                    "sequenced_genes": ["EGFR", "KRAS", "STK11", "MET", "NF1", "ALK", "RET", "PIK3CA", "PTEN", "APC", "AXIN1", "SMAD4", "CTNNB1", "GNAS", "CDKN2A", "RB1", "ATRX", "IDH1", "ERBB2", "FGFR3", "BRCA2", "BRAF", "ATM", "SETD2", "KEAP1"],
                },
                {
                    "site_name": "Lymph_Node",
                    "mutations": {"EGFR": 1, "KRAS": 1, "STK11": 1, "MET": 1},
                    "sequenced_genes": ["EGFR", "KRAS", "STK11", "MET", "NF1", "ALK", "RET", "PIK3CA", "PTEN", "APC", "AXIN1", "SMAD4", "CTNNB1", "GNAS", "CDKN2A", "RB1", "ATRX", "IDH1", "ERBB2", "FGFR3", "BRCA2", "BRAF", "ATM", "SETD2", "KEAP1"],
                },
                {
                    "site_name": "Met_Pleura",
                    "mutations": {"EGFR": 1, "KRAS": 1, "STK11": 1, "MET": 1, "ALK": 1, "RET": 1},
                    "sequenced_genes": ["EGFR", "KRAS", "STK11", "MET", "NF1", "ALK", "RET", "PIK3CA", "PTEN", "APC", "AXIN1", "SMAD4", "CTNNB1", "GNAS", "CDKN2A", "RB1", "ATRX", "IDH1", "ERBB2", "FGFR3", "BRCA2", "BRAF", "ATM", "SETD2", "KEAP1"],
                },
                {
                    "site_name": "Met_Liver_A",
                    "mutations": {"EGFR": 1, "KRAS": 1, "PIK3CA": 1, "PTEN": 1, "APC": 1},
                    "sequenced_genes": ["EGFR", "KRAS", "STK11", "MET", "NF1", "ALK", "RET", "PIK3CA", "PTEN", "APC", "AXIN1", "SMAD4", "CTNNB1", "GNAS", "CDKN2A", "RB1", "ATRX", "IDH1", "ERBB2", "FGFR3", "BRCA2", "BRAF", "ATM", "SETD2", "KEAP1"],
                },
                {
                    "site_name": "Met_Liver_B",
                    "mutations": {"EGFR": 1, "KRAS": 1, "PIK3CA": 1, "PTEN": 1, "APC": 1, "SMAD4": 1, "CTNNB1": 1},
                    "sequenced_genes": ["EGFR", "KRAS", "STK11", "MET", "NF1", "ALK", "RET", "PIK3CA", "PTEN", "APC", "AXIN1", "SMAD4", "CTNNB1", "GNAS", "CDKN2A", "RB1", "ATRX", "IDH1", "ERBB2", "FGFR3", "BRCA2", "BRAF", "ATM", "SETD2", "KEAP1"],
                },
                {
                    "site_name": "Met_Brain",
                    "mutations": {"EGFR": 1, "KRAS": 1, "CDKN2A": 1, "RB1": 1, "ATRX": 1},
                    "sequenced_genes": ["EGFR", "KRAS", "STK11", "MET", "NF1", "ALK", "RET", "PIK3CA", "PTEN", "APC", "AXIN1", "SMAD4", "CTNNB1", "GNAS", "CDKN2A", "RB1", "ATRX", "IDH1", "ERBB2", "FGFR3", "BRCA2", "BRAF", "ATM", "SETD2", "KEAP1"],
                },
                {
                    "site_name": "Met_Bone",
                    "mutations": {"EGFR": 1, "KRAS": 1, "CDKN2A": 1, "RB1": 1, "ERBB2": 1, "FGFR3": 1, "BRCA2": 1},
                    "sequenced_genes": ["EGFR", "KRAS", "STK11", "MET", "NF1", "ALK", "RET", "PIK3CA", "PTEN", "APC", "AXIN1", "SMAD4", "CTNNB1", "GNAS", "CDKN2A", "RB1", "ATRX", "IDH1", "ERBB2", "FGFR3", "BRCA2", "BRAF", "ATM", "SETD2", "KEAP1"],
                },
                {
                    "site_name": "Met_Adrenal",
                    "mutations": {"EGFR": 1, "KRAS": 1, "BRAF": 1, "ATM": 1, "SETD2": 1},
                    "sequenced_genes": ["EGFR", "KRAS", "STK11", "MET", "NF1", "ALK", "RET", "PIK3CA", "PTEN", "APC", "AXIN1", "SMAD4", "CTNNB1", "GNAS", "CDKN2A", "RB1", "ATRX", "IDH1", "ERBB2", "FGFR3", "BRCA2", "BRAF", "ATM", "SETD2", "KEAP1"],
                },
            ],
        },
    }
