"""Stochastic panel-masking simulator for training augmentation & cross-panel benchmarks."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def build_nested_panels(
    genes: Sequence[str],
    gene_frequencies: np.ndarray,
    target_sizes: Sequence[int] = (20, 40, 65, 96),
) -> Dict[int, np.ndarray]:
    """Build nested clinical gene panels ordered by somatic mutation prevalence.

    Returns a dict mapping panel_size -> binary mask of shape (G,).
    """
    n_genes = len(genes)
    order = np.argsort(-gene_frequencies)
    panels: Dict[int, np.ndarray] = {}
    for size in target_sizes:
        k = min(int(size), n_genes)
        mask = np.zeros(n_genes, dtype=np.float32)
        mask[order[:k]] = 1.0
        panels[int(size)] = mask
    return panels


def apply_panel_mask(
    X_mut: np.ndarray,
    M_obs: np.ndarray,
    panel_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply a 1D (G,) or 2D (N, G) panel mask to (X_mut, M_obs)."""
    new_M = M_obs * panel_mask
    new_X = X_mut * new_M
    return new_X.astype(np.float32), new_M.astype(np.float32)


def sample_stochastic_masks(
    n_samples: int,
    n_genes: int,
    panels: Dict[int, np.ndarray],
    rng: np.random.Generator,
    probs: Sequence[float] | None = None,
    random_dropout_std: float = 0.05,
) -> np.ndarray:
    """Sample realistic per-sample panel observation masks (N, G) for training augmentation."""
    sizes = sorted(panels.keys())
    if probs is None:
        probs = [1.0 / len(sizes)] * len(sizes)
    chosen_sizes = rng.choice(sizes, size=n_samples, p=probs)
    masks = np.stack([panels[int(s)] for s in chosen_sizes], axis=0).astype(np.float32)

    if random_dropout_std > 0:
        drop_rates = np.clip(rng.normal(0.02, random_dropout_std, size=(n_samples, 1)), 0.0, 0.25)
        keep = (rng.random((n_samples, n_genes)) >= drop_rates).astype(np.float32)
        masks = masks * keep

    return masks
