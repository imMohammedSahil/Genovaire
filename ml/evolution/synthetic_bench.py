"""Synthetic multi-site clonal evolution benchmark with ground-truth trees."""
from __future__ import annotations

from typing import Dict, List, Set, Tuple

import numpy as np

from ml.evolution.clonal_tree import reconstruct_clonal_tree


def generate_synthetic_lineage(
    n_genes: int = 96,
    n_truncal: int = 4,
    n_branch: int = 3,
    n_private: int = 3,
    noise_rate: float = 0.02,
    dropout_rate: float = 0.10,
    seed: int = 42,
) -> Dict[str, object]:
    """Generate a 4-sample tumor lineage (Primary -> Met_A -> Met_A1, Primary -> Met_B)."""
    rng = np.random.default_rng(seed)
    genes = [f"GENE_{i}" for i in range(n_genes)]

    # Ground-truth directed edges
    gt_edges: Set[Tuple[str, str]] = {
        ("GERMLINE", "Primary"),
        ("Primary", "Met_A"),
        ("Primary", "Met_B"),
        ("Met_A", "Met_A1"),
    }
    samples = ["Primary", "Met_A", "Met_B", "Met_A1"]

    perm = rng.permutation(n_genes)
    truncal_idx = perm[:n_truncal]
    branch_a_idx = perm[n_truncal : n_truncal + n_branch]
    priv_idx = np.array_split(perm[n_truncal + n_branch : n_truncal + n_branch + 4 * n_private], 4)

    X = np.zeros((4, n_genes), dtype=np.float32)
    # Primary: truncal + priv[0]
    X[0, truncal_idx] = 1.0
    X[0, priv_idx[0]] = 1.0
    # Met_A: truncal + branch_a + priv[1]
    X[1, truncal_idx] = 1.0
    X[1, branch_a_idx] = 1.0
    X[1, priv_idx[1]] = 1.0
    # Met_B: truncal + priv[2]
    X[2, truncal_idx] = 1.0
    X[2, priv_idx[2]] = 1.0
    # Met_A1: truncal + branch_a + priv[3]
    X[3, truncal_idx] = 1.0
    X[3, branch_a_idx] = 1.0
    X[3, priv_idx[3]] = 1.0

    # Inject sequencing noise & panel dropout
    if noise_rate > 0:
        flip = rng.random(X.shape) < noise_rate
        X = np.where(flip, 1.0 - X, X)
    M = (rng.random(X.shape) >= dropout_rate).astype(np.float32)
    X = X * M

    return {"samples": samples, "X_mut": X, "M_obs": M, "genes": genes, "gt_edges": gt_edges}


def evaluate_synthetic_benchmark(n_trials: int = 30, noise_rate: float = 0.02, dropout_rate: float = 0.10) -> Dict[str, float]:
    """Evaluate edge precision, recall, and F1 across synthetic clonal lineages."""
    precisions, recalls, f1s = [], [], []
    for t in range(n_trials):
        sim = generate_synthetic_lineage(noise_rate=noise_rate, dropout_rate=dropout_rate, seed=100 + t)
        res = reconstruct_clonal_tree(sim["samples"], sim["X_mut"], sim["M_obs"], sim["genes"])
        pred_edges = {(e["source"], e["target"]) for e in res["edges"]}
        gt_edges = sim["gt_edges"]

        tp = len(pred_edges & gt_edges)
        p = tp / max(len(pred_edges), 1)
        r = tp / max(len(gt_edges), 1)
        f1 = 2 * p * r / max(p + r, 1e-12)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    return {
        "edge_precision": float(np.mean(precisions)),
        "edge_recall": float(np.mean(recalls)),
        "edge_f1": float(np.mean(f1s)),
    }
