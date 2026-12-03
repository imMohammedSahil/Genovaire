"""Split & Adaptive Conformal Prediction (APS) with panel-aware OOD abstention."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


class AdaptiveConformalPredictor:
    """Distribution-free Adaptive Prediction Sets (APS) + coverage-aware abstention.

    Provides finite-sample marginal coverage guarantee: P(Y in C(X)) >= 1 - alpha.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        min_panel_completeness: float = 0.20,
        max_entropy_ratio: float = 0.92,
    ):
        self.alpha = alpha
        self.min_panel_completeness = min_panel_completeness
        self.max_entropy_ratio = max_entropy_ratio
        self.q_hat: float = 1.0
        self.n_classes: int = 0

    @staticmethod
    def _aps_scores(probs: np.ndarray, y_true: Optional[np.ndarray] = None, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """Compute Adaptive Prediction Set non-conformity scores."""
        n, c = probs.shape
        order = np.argsort(-probs, axis=1)
        sorted_p = np.take_along_axis(probs, order, axis=1)
        cumsum_p = np.cumsum(sorted_p, axis=1)

        if y_true is None:
            return cumsum_p

        # Find rank of true class
        true_mask = order == y_true[:, None]
        true_rank = np.argmax(true_mask, axis=1)
        scores = cumsum_p[np.arange(n), true_rank]
        if rng is not None:
            u = rng.uniform(0.0, 1.0, size=n)
            scores = scores - u * sorted_p[np.arange(n), true_rank]
        return scores

    def fit(self, cal_probs: np.ndarray, cal_y: np.ndarray, seed: int = 42) -> "AdaptiveConformalPredictor":
        """Calibrate conformal quantile q_hat on a held-out calibration set."""
        n, self.n_classes = cal_probs.shape
        rng = np.random.default_rng(seed)
        scores = self._aps_scores(cal_probs, cal_y, rng=rng)
        q_level = min(np.ceil((n + 1) * (1.0 - self.alpha)) / n, 1.0)
        self.q_hat = float(np.quantile(scores, q_level, method="higher"))
        return self

    def predict_sets(
        self,
        probs: np.ndarray,
        panel_completeness: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        """Return conformal prediction sets, set sizes, and OOD/coverage abstention flags."""
        n, c = probs.shape
        order = np.argsort(-probs, axis=1)
        sorted_p = np.take_along_axis(probs, order, axis=1)
        cumsum_p = np.cumsum(sorted_p, axis=1)

        # Include classes up to and including the first class crossing q_hat
        pred_sets: List[List[int]] = []
        set_sizes = np.zeros(n, dtype=int)
        for i in range(n):
            k = int(np.searchsorted(cumsum_p[i], self.q_hat, side="left")) + 1
            k = max(1, min(k, c))
            pred_sets.append(order[i, :k].tolist())
            set_sizes[i] = k

        # Epistemic entropy & panel-coverage abstention
        eps = 1e-12
        entropy = -np.sum(probs * np.log(np.clip(probs, eps, 1.0)), axis=1)
        entropy_ratio = entropy / np.log(max(c, 2))
        low_cov = (
            (panel_completeness < self.min_panel_completeness)
            if panel_completeness is not None
            else np.zeros(n, dtype=bool)
        )
        abstain = low_cov | (entropy_ratio >= self.max_entropy_ratio)

        return {
            "sets": pred_sets,
            "set_sizes": set_sizes,
            "entropy_ratio": entropy_ratio,
            "abstain": abstain,
            "low_panel_coverage": low_cov,
        }

    def evaluate(self, probs: np.ndarray, y_true: np.ndarray, panel_completeness: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Compute empirical marginal coverage and mean prediction set size."""
        out = self.predict_sets(probs, panel_completeness)
        covered = np.mean([int(y_true[i]) in out["sets"][i] for i in range(len(y_true))])
        return {
            "coverage": float(covered),
            "target_coverage": float(1.0 - self.alpha),
            "mean_set_size": float(np.mean(out["set_sizes"])),
            "abstention_rate": float(np.mean(out["abstain"])),
        }
