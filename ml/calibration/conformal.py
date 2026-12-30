"""Split, Adaptive (APS), Regularized (RAPS), and Mondrian Conformal Prediction."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split conformal quantile at level ceil((n+1)(1-alpha))/n."""
    n = len(scores)
    if n == 0:
        return 1.0
    q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(scores, q_level, method="higher"))


def _compute_aps_raps_score_matrix(
    probs: np.ndarray,
    score_type: str = "aps",
    k_reg: int = 5,
    lam_reg: float = 0.01,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Compute per-(sample, class) non-conformity scores for APS or RAPS.

    Returns array `S` of shape (N, C) where `S[i, c]` is the non-conformity score
    for candidate class `c` on sample `i`.
    """
    n, c = probs.shape
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cumsum_p = np.cumsum(sorted_p, axis=1)

    if score_type.lower() == "raps":
        ranks = np.arange(1, c + 1)[None, :]  # 1-indexed rank
        penalty = lam_reg * np.maximum(ranks - k_reg, 0)
        base_sorted = cumsum_p + penalty
    else:
        base_sorted = cumsum_p

    if rng is not None:
        u = rng.uniform(0.0, 1.0, size=(n, c))
        base_sorted = base_sorted - u * sorted_p

    scores = np.empty_like(base_sorted, dtype=np.float64)
    np.put_along_axis(scores, order, base_sorted, axis=1)
    return scores


class AdaptiveConformalPredictor:
    """Distribution-free Adaptive Prediction Sets (APS / RAPS) + coverage-aware abstention.

    Provides finite-sample marginal coverage guarantee: P(Y in C(X)) >= 1 - alpha.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        min_panel_completeness: float = 0.20,
        max_entropy_ratio: float = 0.92,
        score_type: str = "aps",
        k_reg: int = 5,
        lam_reg: float = 0.01,
    ):
        self.alpha = alpha
        self.min_panel_completeness = min_panel_completeness
        self.max_entropy_ratio = max_entropy_ratio
        self.score_type = score_type.lower()
        self.k_reg = k_reg
        self.lam_reg = lam_reg
        self.q_hat: float = 1.0
        self.n_classes: int = 0

    @staticmethod
    def _aps_scores(
        probs: np.ndarray,
        y_true: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        score_type: str = "aps",
        k_reg: int = 5,
        lam_reg: float = 0.01,
    ) -> np.ndarray:
        """Compute APS/RAPS non-conformity scores."""
        n, c = probs.shape
        order = np.argsort(-probs, axis=1)
        sorted_p = np.take_along_axis(probs, order, axis=1)
        cumsum_p = np.cumsum(sorted_p, axis=1)
        if score_type.lower() == "raps":
            ranks = np.arange(1, c + 1)[None, :]
            cumsum_p = cumsum_p + lam_reg * np.maximum(ranks - k_reg, 0)

        if y_true is None:
            return cumsum_p

        true_mask = order == y_true[:, None]
        true_rank = np.argmax(true_mask, axis=1)
        scores = cumsum_p[np.arange(n), true_rank]
        if rng is not None:
            u = rng.uniform(0.0, 1.0, size=n)
            scores = scores - u * sorted_p[np.arange(n), true_rank]
        return scores

    def fit(self, cal_probs: np.ndarray, cal_y: np.ndarray, seed: int = 42) -> "AdaptiveConformalPredictor":
        """Calibrate conformal quantile q_hat on a held-out calibration set."""
        _, self.n_classes = cal_probs.shape
        rng = np.random.default_rng(seed)
        scores = self._aps_scores(
            cal_probs, cal_y, rng=rng, score_type=self.score_type, k_reg=self.k_reg, lam_reg=self.lam_reg
        )
        self.q_hat = _conformal_quantile(scores, self.alpha)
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
        if getattr(self, "score_type", "aps") == "raps":
            ranks = np.arange(1, c + 1)[None, :]
            cumsum_p = cumsum_p + getattr(self, "lam_reg", 0.01) * np.maximum(ranks - getattr(self, "k_reg", 5), 0)

        pred_sets: List[List[int]] = []
        set_sizes = np.zeros(n, dtype=int)
        for i in range(n):
            k = int(np.searchsorted(cumsum_p[i], self.q_hat, side="left")) + 1
            k = max(1, min(k, c))
            pred_sets.append(order[i, :k].tolist())
            set_sizes[i] = k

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

    def evaluate(
        self,
        probs: np.ndarray,
        y_true: np.ndarray,
        panel_completeness: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Compute empirical marginal coverage and mean prediction set size."""
        out = self.predict_sets(probs, panel_completeness)
        covered = np.mean([int(y_true[i]) in out["sets"][i] for i in range(len(y_true))])
        return {
            "coverage": float(covered),
            "target_coverage": float(1.0 - self.alpha),
            "mean_set_size": float(np.mean(out["set_sizes"])),
            "abstention_rate": float(np.mean(out["abstain"])),
        }


class MondrianConformalPredictor:
    """Group-conditional (Mondrian) Conformal Predictor using APS or RAPS scores.

    Groups calibration samples by:
      1. Panel completeness bin (observed at test time), and
      2. Class-frequency tier ('rare', 'medium', 'common') per candidate class.

    For each test sample i and candidate class c, c is included in C(X_i) iff
    score(X_i, c) <= q_hat[(panel_bin(X_i), freq_tier(c))] (falling back to
    freq_tier-only quantile or global q_hat if a cell has < min_group_size samples).
    """

    def __init__(
        self,
        alpha: float = 0.10,
        score_type: str = "raps",
        k_reg: int = 5,
        lam_reg: float = 0.01,
        panel_bins: Sequence[float] = (0.0, 0.35, 0.70, 1.01),
        freq_quantiles: Tuple[float, float] = (0.33, 0.67),
        min_group_size: int = 20,
        min_panel_completeness: float = 0.20,
        max_entropy_ratio: float = 0.92,
        randomized: bool = False,
    ):
        self.alpha = alpha
        self.score_type = score_type.lower()
        self.k_reg = k_reg
        self.lam_reg = lam_reg
        self.panel_bins = tuple(panel_bins)
        self.freq_quantiles = freq_quantiles
        self.min_group_size = min_group_size
        self.min_panel_completeness = min_panel_completeness
        self.max_entropy_ratio = max_entropy_ratio
        self.randomized = randomized

        self.n_classes: int = 0
        self.global_q_hat: float = 1.0
        self.class_to_freq_group: np.ndarray = np.array([], dtype=int)
        self.freq_group_names: Tuple[str, str, str] = ("rare", "medium", "common")
        self.q_by_freq: Dict[str, float] = {}
        self.q_by_panel_and_freq: Dict[Tuple[int, str], float] = {}

    def _panel_bin(self, panel_completeness: np.ndarray) -> np.ndarray:
        edges = np.array(self.panel_bins, dtype=np.float64)
        idx = np.digitize(panel_completeness, edges, right=False) - 1
        return np.clip(idx, 0, len(edges) - 2)

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_y: np.ndarray,
        panel_completeness: Optional[np.ndarray] = None,
        class_counts: Optional[np.ndarray] = None,
        seed: int = 42,
    ) -> "MondrianConformalPredictor":
        n, c = cal_probs.shape
        self.n_classes = c
        rng = np.random.default_rng(seed)

        if panel_completeness is None:
            panel_completeness = np.ones(n, dtype=np.float64)
        if class_counts is None:
            class_counts = np.bincount(cal_y, minlength=c)

        # Assign classes to rare / medium / common tiers
        q1, q2 = np.quantile(class_counts, self.freq_quantiles)
        tiers = np.full(c, 1, dtype=int)
        tiers[class_counts <= q1] = 0
        tiers[class_counts > q2] = 2
        self.class_to_freq_group = tiers

        score_mat = _compute_aps_raps_score_matrix(
            cal_probs,
            score_type=self.score_type,
            k_reg=self.k_reg,
            lam_reg=self.lam_reg,
            rng=(rng if self.randomized else None),
        )
        y_scores = score_mat[np.arange(n), cal_y]
        self.global_q_hat = _conformal_quantile(y_scores, self.alpha)

        y_freq = tiers[cal_y]
        p_bins = self._panel_bin(panel_completeness)

        # Level 1: class-frequency conditional quantiles
        self.q_by_freq = {}
        for g_idx, g_name in enumerate(self.freq_group_names):
            mask = y_freq == g_idx
            if int(mask.sum()) >= self.min_group_size:
                self.q_by_freq[g_name] = _conformal_quantile(y_scores[mask], self.alpha)
            else:
                self.q_by_freq[g_name] = self.global_q_hat

        # Level 2: (panel_bin, class_freq) conditional quantiles
        self.q_by_panel_and_freq = {}
        for b in range(len(self.panel_bins) - 1):
            for g_idx, g_name in enumerate(self.freq_group_names):
                mask = (p_bins == b) & (y_freq == g_idx)
                if int(mask.sum()) >= self.min_group_size:
                    self.q_by_panel_and_freq[(b, g_name)] = _conformal_quantile(y_scores[mask], self.alpha)
                else:
                    self.q_by_panel_and_freq[(b, g_name)] = self.q_by_freq[g_name]

        return self

    def predict_sets(
        self,
        probs: np.ndarray,
        panel_completeness: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        n, c = probs.shape
        if panel_completeness is None:
            panel_completeness = np.ones(n, dtype=np.float64)
        p_bins = self._panel_bin(panel_completeness)

        # Deterministic upper-bound scores for test-time set construction
        score_mat = _compute_aps_raps_score_matrix(
            probs, score_type=self.score_type, k_reg=self.k_reg, lam_reg=self.lam_reg, rng=None
        )

        pred_sets: List[List[int]] = []
        set_sizes = np.zeros(n, dtype=int)
        for i in range(n):
            b = int(p_bins[i])
            thresh = np.array([
                self.q_by_panel_and_freq.get(
                    (b, self.freq_group_names[self.class_to_freq_group[cls]]),
                    self.global_q_hat,
                )
                for cls in range(c)
            ])
            included = np.where(score_mat[i] <= thresh)[0].tolist()
            if not included:
                included = [int(np.argmax(probs[i]))]
            pred_sets.append(included)
            set_sizes[i] = len(included)

        eps = 1e-12
        entropy = -np.sum(probs * np.log(np.clip(probs, eps, 1.0)), axis=1)
        entropy_ratio = entropy / np.log(max(c, 2))
        low_cov = panel_completeness < self.min_panel_completeness
        abstain = low_cov | (entropy_ratio >= self.max_entropy_ratio)

        return {
            "sets": pred_sets,
            "set_sizes": set_sizes,
            "entropy_ratio": entropy_ratio,
            "abstain": abstain,
            "low_panel_coverage": low_cov,
        }

    def evaluate_groups(
        self,
        probs: np.ndarray,
        y_true: np.ndarray,
        panel_completeness: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        """Evaluate marginal coverage, per-group coverage, worst-group coverage, and coverage gap."""
        n = len(y_true)
        if panel_completeness is None:
            panel_completeness = np.ones(n, dtype=np.float64)
        out = self.predict_sets(probs, panel_completeness)
        covered = np.array([int(y_true[i]) in out["sets"][i] for i in range(n)], dtype=np.float64)
        sizes = out["set_sizes"]

        # Group by class-frequency tier
        y_freq = self.class_to_freq_group[y_true]
        freq_cov: Dict[str, float] = {}
        freq_size: Dict[str, float] = {}
        for g_idx, g_name in enumerate(self.freq_group_names):
            mask = y_freq == g_idx
            if mask.any():
                freq_cov[g_name] = float(covered[mask].mean())
                freq_size[g_name] = float(sizes[mask].mean())

        # Group by panel completeness bin
        p_bins = self._panel_bin(panel_completeness)
        panel_cov: Dict[str, float] = {}
        for b in range(len(self.panel_bins) - 1):
            mask = p_bins == b
            if mask.any():
                label = f"panel_{self.panel_bins[b]:.2f}-{self.panel_bins[b+1]:.2f}"
                panel_cov[label] = float(covered[mask].mean())

        all_group_covs = list(freq_cov.values())
        worst_cov = float(min(all_group_covs)) if all_group_covs else float("nan")
        cov_gap = float(max(all_group_covs) - min(all_group_covs)) if len(all_group_covs) >= 2 else 0.0

        return {
            "coverage": float(covered.mean()),
            "target_coverage": float(1.0 - self.alpha),
            "mean_set_size": float(sizes.mean()),
            "abstention_rate": float(np.mean(out["abstain"])),
            "worst_group_coverage": worst_cov,
            "coverage_gap": cov_gap,
            "per_freq_group_coverage": freq_cov,
            "per_freq_group_set_size": freq_size,
            "per_panel_bin_coverage": panel_cov,
        }


def evaluate_group_coverage_generic(
    pred_sets: List[List[int]],
    y_true: np.ndarray,
    class_to_freq_group: np.ndarray,
    freq_group_names: Tuple[str, str, str] = ("rare", "medium", "common"),
) -> Dict[str, object]:
    """Compute worst-group coverage & coverage gap for any predictor (e.g. global APS baseline)."""
    covered = np.array([int(y_true[i]) in pred_sets[i] for i in range(len(y_true))], dtype=np.float64)
    y_freq = class_to_freq_group[y_true]
    freq_cov = {}
    for g_idx, g_name in enumerate(freq_group_names):
        mask = y_freq == g_idx
        if mask.any():
            freq_cov[g_name] = float(covered[mask].mean())
    vals = list(freq_cov.values())
    return {
        "coverage": float(covered.mean()),
        "worst_group_coverage": float(min(vals)) if vals else float("nan"),
        "coverage_gap": float(max(vals) - min(vals)) if len(vals) >= 2 else 0.0,
        "per_freq_group_coverage": freq_cov,
    }
