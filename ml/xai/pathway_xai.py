"""Pathway-grounded explainability: Gene attributions -> Reactome/KEGG Pathway projection."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr

from ml.models.map_net import MAPNet


def compute_mapnet_attributions(
    model: MAPNet,
    x_mut: np.ndarray,
    m_obs: np.ndarray,
    H: np.ndarray,
    genes: Sequence[str],
    pathway_names: Sequence[str],
    target_classes: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Compute gene-level (grad*input) and pathway-level (attention + projected) attributions."""
    model.eval()
    x_t = torch.tensor(x_mut, dtype=torch.float32, requires_grad=True)
    m_t = torch.tensor(m_obs, dtype=torch.float32)

    logits, aux = model(x_t, m_t, return_attentions=True)
    if target_classes is None:
        target_classes = logits.argmax(dim=-1).detach().numpy()

    selected = logits[torch.arange(len(x_mut)), torch.tensor(target_classes, dtype=torch.long)]
    selected.sum().backward()

    # Gradient * input masked to observed genes
    gene_attr = (x_t.grad.detach().numpy() * x_mut * m_obs)
    # Project gene attributions onto pathways via normalized H (G x P)
    h_norm = H / np.maximum(H.sum(axis=0, keepdims=True), 1.0)
    projected_pathway = np.abs(gene_attr) @ h_norm
    attn_pathway = np.abs(aux["pathway_activations"].detach().numpy())

    # Combined pathway score
    pathway_attr = 0.5 * projected_pathway + 0.5 * attn_pathway

    return {
        "gene_attr": gene_attr,
        "pathway_attr": pathway_attr,
        "gene_to_pathway_attn": aux["gene_to_pathway_attn"].detach().numpy(),
        "predicted_classes": target_classes,
        "genes": np.asarray(genes),
        "pathways": np.asarray(pathway_names),
    }


def jaccard_at_k(scores_a: np.ndarray, scores_b: np.ndarray, k: int = 5) -> float:
    """Mean Jaccard@k overlap between top-k attributed features across two conditions."""
    n = scores_a.shape[0]
    k = min(k, scores_a.shape[1])
    overlaps = []
    for i in range(n):
        top_a = set(np.argsort(-np.abs(scores_a[i]))[:k].tolist())
        top_b = set(np.argsort(-np.abs(scores_b[i]))[:k].tolist())
        union = len(top_a | top_b)
        overlaps.append(len(top_a & top_b) / union if union > 0 else 1.0)
    return float(np.mean(overlaps))


def explanation_stability_score(
    base_attr: np.ndarray,
    masked_attr: np.ndarray,
    k: int = 5,
) -> Dict[str, float]:
    """Measure explanation stability (Jaccard@k and Spearman rho) under panel masking."""
    j_k = jaccard_at_k(base_attr, masked_attr, k=k)
    rhos = []
    for i in range(len(base_attr)):
        r, _ = spearmanr(np.abs(base_attr[i]), np.abs(masked_attr[i]))
        if not np.isnan(r):
            rhos.append(float(r))
    return {
        f"jaccard@{k}": j_k,
        "mean_spearman": float(np.mean(rhos)) if rhos else 0.0,
    }
