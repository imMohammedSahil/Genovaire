"""Tri-state missingness representation (X_mut, M_obs) for panel-aware ML."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class PanelDataset:
    """Dual mutation + observation-mask dataset."""

    X_mut: np.ndarray  # (N, G) float32: mutation state for observed genes, 0 for unobserved
    M_obs: np.ndarray  # (N, G) float32: 1.0 if gene sequenced in sample's panel, else 0.0
    genes: List[str]
    y: Optional[np.ndarray] = None
    patient_ids: Optional[np.ndarray] = None

    @property
    def panel_completeness(self) -> np.ndarray:
        """Fraction of canonical genes observed per sample."""
        return self.M_obs.mean(axis=1)

    def to_nan_matrix(self) -> np.ndarray:
        """Convert to (N, G) matrix where unobserved entries are np.nan (for GBDTs)."""
        mat = self.X_mut.astype(np.float32, copy=True)
        mat[self.M_obs == 0] = np.nan
        return mat

    def to_zero_imputed_matrix(self) -> np.ndarray:
        """Convert to naive zero-imputed (N, G) matrix (baseline ablation)."""
        mat = self.X_mut.astype(np.float32, copy=True)
        mat[self.M_obs == 0] = 0.0
        return mat

    def subset(self, indices: np.ndarray) -> "PanelDataset":
        return PanelDataset(
            X_mut=self.X_mut[indices],
            M_obs=self.M_obs[indices],
            genes=self.genes,
            y=self.y[indices] if self.y is not None else None,
            patient_ids=self.patient_ids[indices] if self.patient_ids is not None else None,
        )


def align_external_panel(
    df: pd.DataFrame,
    canonical_genes: List[str],
    binary: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align an external cohort DataFrame to canonical_genes, returning (X_mut, M_obs)."""
    n_samples = len(df)
    n_genes = len(canonical_genes)
    X_mut = np.zeros((n_samples, n_genes), dtype=np.float32)
    M_obs = np.zeros((n_samples, n_genes), dtype=np.float32)

    col_map = {c.strip().upper(): c for c in df.columns}
    for j, gene in enumerate(canonical_genes):
        if gene in col_map:
            vals = df[col_map[gene]].to_numpy(dtype=np.float32)
            obs = ~np.isnan(vals)
            M_obs[:, j] = obs.astype(np.float32)
            clean_vals = np.where(obs, vals, 0.0)
            if binary:
                clean_vals = (clean_vals > 0).astype(np.float32)
            X_mut[:, j] = clean_vals

    return X_mut, M_obs
