"""Inference, QC, Pathway-XAI, and Clonal Evolution service."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import torch

from ml.data.harmonizer import normalize_gene_symbol
from ml.evolution.clonal_tree import reconstruct_clonal_tree
from ml.models.map_net import MAPNet
from ml.xai.pathway_xai import compute_mapnet_attributions

ROOT = Path(__file__).resolve().parents[3]
ART_DIR = ROOT / "data" / "processed" / "artifacts"


class OncoOriginEngine:
    """Singleton inference engine wrapping calibrated MAP-Net, ACP, XAI, and Evolution."""

    def __init__(self, art_dir: Path = ART_DIR):
        self.art_dir = art_dir
        self.loaded = False
        self.genes: List[str] = []
        self.gene_to_idx: Dict[str, int] = {}
        self.pathway_names: List[str] = []
        self.H: np.ndarray = np.zeros((1, 1), dtype=np.float32)
        self.classes: List[str] = []
        self.model: Optional[MAPNet] = None
        self.temp_scaler = None
        self.acp = None

    def load(self) -> None:
        meta_path = self.art_dir / "metadata.joblib"
        weights_path = self.art_dir / "mapnet.pt"
        if not meta_path.exists() or not weights_path.exists():
            raise FileNotFoundError(f"Trained artifacts not found in {self.art_dir}. Run experiments/run_ieee_suite.py first.")

        meta = joblib.load(meta_path)
        self.genes = list(meta["genes"])
        self.gene_to_idx = {g: i for i, g in enumerate(self.genes)}
        self.pathway_names = list(meta["pathway_names"])
        self.H = np.asarray(meta["H"], dtype=np.float32)
        self.classes = list(meta["label_encoder"].classes_)
        self.temp_scaler = meta["temp_scaler"]
        self.acp = meta["acp"]

        model = MAPNet(torch.from_numpy(self.H), n_classes=len(self.classes), d_model=64, n_heads=4)
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        model.eval()
        self.model = model
        self.loaded = True

    def encode_sample(
        self,
        mutations: Dict[str, float],
        sequenced_genes: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Normalize HGNC symbols and return (x_mut, m_obs, panel_completeness, mapping_rate)."""
        g_count = len(self.genes)
        x_mut = np.zeros((1, g_count), dtype=np.float32)
        m_obs = np.zeros((1, g_count), dtype=np.float32)

        seq_source = sequenced_genes if sequenced_genes is not None else list(mutations.keys())
        mapped = 0
        for raw_g in seq_source:
            norm_g = normalize_gene_symbol(raw_g)
            idx = self.gene_to_idx.get(norm_g)
            if idx is not None:
                m_obs[0, idx] = 1.0
                mapped += 1

        for raw_g, val in mutations.items():
            norm_g = normalize_gene_symbol(raw_g)
            idx = self.gene_to_idx.get(norm_g)
            if idx is not None:
                m_obs[0, idx] = 1.0
                x_mut[0, idx] = float(val > 0)

        mapping_rate = mapped / max(len(seq_source), 1)
        completeness = float(m_obs.mean())
        return x_mut, m_obs, completeness, float(mapping_rate)

    def predict(
        self,
        sample_id: str,
        mutations: Dict[str, float],
        sequenced_genes: Optional[List[str]] = None,
        alpha: float = 0.10,
    ) -> Dict[str, object]:
        if not self.loaded:
            self.load()
        t0 = time.perf_counter()
        x_mut, m_obs, completeness, mapping_rate = self.encode_sample(mutations, sequenced_genes)

        with torch.no_grad():
            logits = self.model(torch.from_numpy(x_mut), torch.from_numpy(m_obs)).numpy()
        probs = self.temp_scaler.predict_proba(logits)

        self.acp.alpha = alpha
        conf = self.acp.predict_sets(probs, panel_completeness=np.array([completeness]))
        p_vec = probs[0]
        order = np.argsort(-p_vec)
        top_k = [
            {"cancer_type": str(self.classes[i]), "probability": round(float(p_vec[i]), 4)}
            for i in order[:5]
        ]
        conformal_set = [str(self.classes[i]) for i in conf["sets"][0]]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "sample_id": sample_id,
            "top_prediction": top_k[0]["cancer_type"],
            "top_k": top_k,
            "conformal_set": conformal_set,
            "conformal_alpha": alpha,
            "entropy_ratio": round(float(conf["entropy_ratio"][0]), 4),
            "abstain": bool(conf["abstain"][0]),
            "low_panel_coverage": bool(conf["low_panel_coverage"][0]),
            "panel_completeness": round(completeness, 4),
            "hgnc_mapping_rate": round(mapping_rate, 4),
            "observed_genes_count": int(m_obs.sum()),
            "total_canonical_genes": len(self.genes),
            "inference_ms": round(elapsed_ms, 2),
        }

    def explain(
        self,
        sample_id: str,
        mutations: Dict[str, float],
        sequenced_genes: Optional[List[str]] = None,
    ) -> Dict[str, object]:
        if not self.loaded:
            self.load()
        x_mut, m_obs, _, _ = self.encode_sample(mutations, sequenced_genes)
        attr = compute_mapnet_attributions(self.model, x_mut, m_obs, self.H, self.genes, self.pathway_names)
        pred_cls = str(self.classes[int(attr["predicted_classes"][0])])

        g_scores = np.abs(attr["gene_attr"][0])
        p_scores = attr["pathway_attr"][0]
        top_g_idx = [int(i) for i in np.argsort(-g_scores) if x_mut[0, i] > 0][:8]
        if not top_g_idx:
            top_g_idx = [int(i) for i in np.argsort(-g_scores)[:5]]
        top_p_idx = [int(i) for i in np.argsort(-p_scores)[:6]]

        top_genes = [{"gene": self.genes[i], "score": round(float(g_scores[i]), 4)} for i in top_g_idx]
        top_pathways = [{"pathway": self.pathway_names[j], "score": round(float(p_scores[j]), 4)} for j in top_p_idx]

        # Build Cytoscape.js graph: Gene -> Pathway -> Predicted Origin
        nodes = [{"data": {"id": f"ORIGIN_{pred_cls}", "label": pred_cls, "type": "origin"}}]
        edges = []
        for g_item in top_genes:
            g_name = g_item["gene"]
            nodes.append({"data": {"id": f"GENE_{g_name}", "label": g_name, "type": "gene", "score": g_item["score"]}})
        for p_item in top_pathways:
            p_name = p_item["pathway"]
            nodes.append({"data": {"id": f"PATH_{p_name}", "label": p_name, "type": "pathway", "score": p_item["score"]}})
            edges.append({"data": {"source": f"PATH_{p_name}", "target": f"ORIGIN_{pred_cls}", "weight": p_item["score"]}})

        for i in top_g_idx:
            linked = False
            for j in top_p_idx:
                if self.H[i, j] > 0:
                    edges.append({"data": {"source": f"GENE_{self.genes[i]}", "target": f"PATH_{self.pathway_names[j]}", "weight": round(float(g_scores[i]), 4)}})
                    linked = True
            if not linked:
                edges.append({"data": {"source": f"GENE_{self.genes[i]}", "target": f"ORIGIN_{pred_cls}", "weight": round(float(g_scores[i]), 4)}})

        return {
            "sample_id": sample_id,
            "predicted_origin": pred_cls,
            "top_genes": top_genes,
            "top_pathways": top_pathways,
            "cytoscape_nodes": nodes,
            "cytoscape_edges": edges,
        }

    def evolve(self, patient_id: str, biopsies: List[Dict[str, object]], is_synthetic_demo: bool = False) -> Dict[str, object]:
        if not self.loaded:
            self.load()
        names = [b["site_name"] for b in biopsies]
        xs, ms = [], []
        for b in biopsies:
            x, m, _, _ = self.encode_sample(b["mutations"], b.get("sequenced_genes"))
            xs.append(x[0])
            ms.append(m[0])
        res = reconstruct_clonal_tree(names, np.stack(xs), np.stack(ms), self.genes)
        return {"patient_id": patient_id, "is_synthetic_demo": is_synthetic_demo, **res}


engine = OncoOriginEngine()
