"""Clonal evolution decomposition and minimum-spanning phylogeny reconstruction."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import networkx as nx
import numpy as np


def reconstruct_clonal_tree(
    sample_names: Sequence[str],
    X_mut: np.ndarray,
    M_obs: np.ndarray,
    genes: Sequence[str],
    driver_weights: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Decompose multi-site patient biopsies into truncal/branch/private & build clonal tree.

    Args:
        sample_names: List of L biopsy labels (e.g., ['Primary_Lung', 'Met_Liver']).
        X_mut: Binary/numeric mutation matrix (L, G).
        M_obs: Observation mask (L, G).
        genes: Canonical HGNC gene list of length G.
        driver_weights: Optional (G,) weights emphasizing canonical cancer drivers.
    """
    L, G = X_mut.shape
    if L < 2:
        raise ValueError("Clonal evolution requires at least 2 biopsies.")

    # Restrict comparison to genes observed across ALL biopsies to avoid panel-bias artifacts
    shared_obs = M_obs.min(axis=0) > 0
    obs_idx = np.where(shared_obs)[0]
    if len(obs_idx) == 0:
        obs_idx = np.arange(G)

    mut_bin = (X_mut[:, obs_idx] > 0).astype(np.float32)
    w = np.ones(len(obs_idx), dtype=np.float32) if driver_weights is None else driver_weights[obs_idx]
    sub_genes = [genes[j] for j in obs_idx]

    # Mutation decomposition
    counts_per_gene = mut_bin.sum(axis=0)
    truncal = [sub_genes[j] for j in np.where(counts_per_gene == L)[0]]
    shared_branch = [sub_genes[j] for j in np.where((counts_per_gene >= 2) & (counts_per_gene < L))[0]]
    private_by_site: Dict[str, List[str]] = {}
    for i, sname in enumerate(sample_names):
        priv_idx = np.where((mut_bin[i] > 0) & (counts_per_gene == 1))[0]
        private_by_site[sname] = [sub_genes[j] for j in priv_idx]

    # Pairwise driver-weighted Jaccard distance matrix (including GERMLINE root = all zeros)
    nodes = ["GERMLINE"] + list(sample_names)
    vecs = np.vstack([np.zeros((1, len(obs_idx)), dtype=np.float32), mut_bin])
    n_nodes = len(nodes)
    dist = np.zeros((n_nodes, n_nodes), dtype=np.float64)

    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            union_w = np.sum(w * np.maximum(vecs[i], vecs[j]))
            inter_w = np.sum(w * np.minimum(vecs[i], vecs[j]))
            d = 1.0 - (inter_w / union_w) if union_w > 0 else 0.0
            dist[i, j] = dist[j, i] = float(d)

    # Minimum spanning tree rooted at GERMLINE
    g_full = nx.Graph()
    for idx, name in enumerate(nodes):
        g_full.add_node(name, n_mutations=int(vecs[idx].sum()))
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            g_full.add_edge(nodes[i], nodes[j], weight=dist[i, j])

    mst = nx.minimum_spanning_tree(g_full, weight="weight")
    directed = nx.bfs_tree(mst, source="GERMLINE")

    edges = [
        {"source": u, "target": v, "distance": round(float(mst[u][v]["weight"]), 4)}
        for u, v in directed.edges()
    ]

    return {
        "nodes": [{"id": n, "n_mutations": int(vecs[i].sum())} for i, n in enumerate(nodes)],
        "edges": edges,
        "truncal_mutations": truncal,
        "shared_branch_mutations": shared_branch,
        "private_mutations": private_by_site,
        "distance_matrix": dist.round(4).tolist(),
        "n_shared_sequenced_genes": int(len(obs_idx)),
    }
