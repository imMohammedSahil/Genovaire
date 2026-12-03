"""Pydantic v2 API contracts for Genovaire / OncoOrigin FastAPI backend."""
from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class MutationSampleInput(BaseModel):
    sample_id: str = Field(default="SAMPLE_001")
    mutations: Dict[str, float] = Field(
        ..., description="Mapping of gene symbol -> mutation value (e.g., 1.0 for mutated, 0.0 for WT)."
    )
    sequenced_genes: Optional[List[str]] = Field(
        default=None,
        description="Optional explicit list of genes covered by the clinical panel. If omitted, keys of `mutations` are treated as sequenced.",
    )
    alpha: float = Field(default=0.10, ge=0.01, le=0.50, description="Conformal error rate (e.g., 0.10 = 90% coverage).")


class ClassProbability(BaseModel):
    cancer_type: str
    probability: float


class PredictResponse(BaseModel):
    sample_id: str
    top_prediction: str
    top_k: List[ClassProbability]
    conformal_set: List[str]
    conformal_alpha: float
    entropy_ratio: float
    abstain: bool
    low_panel_coverage: bool
    panel_completeness: float
    hgnc_mapping_rate: float
    observed_genes_count: int
    total_canonical_genes: int
    inference_ms: float


class CytoscapeNode(BaseModel):
    data: Dict[str, object]


class CytoscapeEdge(BaseModel):
    data: Dict[str, object]


class ExplainResponse(BaseModel):
    sample_id: str
    predicted_origin: str
    top_genes: List[Dict[str, object]]
    top_pathways: List[Dict[str, object]]
    cytoscape_nodes: List[CytoscapeNode]
    cytoscape_edges: List[CytoscapeEdge]


class BiopsySiteInput(BaseModel):
    site_name: str
    mutations: Dict[str, float]
    sequenced_genes: Optional[List[str]] = None


class EvolveRequest(BaseModel):
    patient_id: str = "PATIENT_001"
    biopsies: List[BiopsySiteInput] = Field(..., min_length=2)
    is_synthetic_demo: bool = False


class EvolveResponse(BaseModel):
    patient_id: str
    is_synthetic_demo: bool
    nodes: List[Dict[str, object]]
    edges: List[Dict[str, object]]
    truncal_mutations: List[str]
    shared_branch_mutations: List[str]
    private_mutations: Dict[str, List[str]]
    distance_matrix: List[List[float]]
    n_shared_sequenced_genes: int
