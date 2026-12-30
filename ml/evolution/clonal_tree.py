"""Clonal evolution decomposition and minimum-spanning phylogeny reconstruction."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import networkx as nx
import numpy as np


def _build_mst_edges(vecs: np.ndarray, w: np.ndarray, nodes: List[str]):
    """Compute pairwise driver-weighted Jaccard distance matrix & directed MST from GERMLINE."""
    n_nodes = len(nodes)
    dist = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            union_w = np.sum(w * np.maximum(vecs[i], vecs[j]))
            inter_w = np.sum(w * np.minimum(vecs[i], vecs[j]))
            d = 1.0 - (inter_w / union_w) if union_w > 0 else 0.0
            dist[i, j] = dist[j, i] = float(d)

    g_full = nx.Graph()
    for idx, name in enumerate(nodes):
        g_full.add_node(name, n_mutations=int(vecs[idx].sum()))
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            g_full.add_edge(nodes[i], nodes[j], weight=dist[i, j])

    mst = nx.minimum_spanning_tree(g_full, weight="weight")
    directed = nx.bfs_tree(mst, source="GERMLINE")
    return dist, mst, list(directed.edges())


def reconstruct_clonal_tree(
    sample_names: Sequence[str],
    X_mut: np.ndarray,
    M_obs: np.ndarray,
    genes: Sequence[str],
    driver_weights: Optional[np.ndarray] = None,
    n_bootstrap: int = 0,
    seed: int = 42,
) -> Dict[str, object]:
    """Decompose multi-site patient biopsies into truncal/branch/private & build clonal tree.

    Args:
        sample_names: List of L biopsy labels (e.g., ['Primary_Lung', 'Met_Liver']).
        X_mut: Binary/numeric mutation matrix (L, G).
        M_obs: Observation mask (L, G).
        genes: Canonical HGNC gene list of length G.
        driver_weights: Optional (G,) weights emphasizing canonical cancer drivers.
        n_bootstrap: Number of gene-resampling bootstrap replicates (Felsenstein 1985)
            for edge confidence weights (0 disables bootstrap for speed).
        seed: Random seed for reproducible bootstrap resampling.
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

    nodes = ["GERMLINE"] + list(sample_names)
    vecs = np.vstack([np.zeros((1, len(obs_idx)), dtype=np.float32), mut_bin])
    dist, mst, dir_edges = _build_mst_edges(vecs, w, nodes)

    # Optional Felsenstein (1985) gene-resampling bootstrap edge confidence
    edge_confidence: Dict[tuple, float] = {}
    if n_bootstrap > 0 and len(obs_idx) > 0:
        rng = np.random.default_rng(seed)
        n_g = len(obs_idx)
        target_set = set(dir_edges)
        undirected_target = {frozenset(e) for e in dir_edges}
        hit_counts = {e: 0 for e in dir_edges}
        for _ in range(n_bootstrap):
            col_idx = rng.integers(0, n_g, size=n_g)
            _, _, b_edges = _build_mst_edges(vecs[:, col_idx], w[col_idx], nodes)
            b_undirected = {frozenset(e) for e in b_edges}
            for e in target_set:
                if frozenset(e) in b_undirected:
                    hit_counts[e] += 1
        edge_confidence = {e: round(hit_counts[e] / float(n_bootstrap), 4) for e in dir_edges}

    edges = []
    for u, v in dir_edges:
        entry = {"source": u, "target": v, "distance": round(float(mst[u][v]["weight"]), 4)}
        if n_bootstrap > 0:
            entry["bootstrap_confidence"] = edge_confidence.get((u, v), 0.0)
        edges.append(entry)

    return {
        "nodes": [{"id": n, "n_mutations": int(vecs[i].sum())} for i, n in enumerate(nodes)],
        "edges": edges,
        "truncal_mutations": truncal,
        "shared_branch_mutations": shared_branch,
        "private_mutations": private_by_site,
        "distance_matrix": dist.round(4).tolist(),
        "n_shared_sequenced_genes": int(len(obs_idx)),
        "n_bootstrap": int(n_bootstrap),
    }
