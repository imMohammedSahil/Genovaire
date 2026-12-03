"""Phase 4 tests: Clonal evolution tree, synthetic benchmark, and IEEE metrics."""
import numpy as np

from ml.evolution.clonal_tree import reconstruct_clonal_tree
from ml.evolution.synthetic_bench import evaluate_synthetic_benchmark
from ml.evaluation.metrics import compute_classification_metrics, bootstrap_ci, mcnemar_test


def test_clonal_tree_and_synthetic_benchmark():
    genes = ["TP53", "KRAS", "EGFR", "PIK3CA", "BRAF", "APC"]
    X = np.array([
        [1, 1, 1, 0, 0, 0],  # Primary
        [1, 1, 0, 1, 0, 0],  # Met_Liver
        [1, 0, 0, 0, 1, 0],  # Met_Brain
    ], dtype=np.float32)
    M = np.ones_like(X)
    res = reconstruct_clonal_tree(["Primary", "Met_Liver", "Met_Brain"], X, M, genes)
    assert "TP53" in res["truncal_mutations"]
    assert "KRAS" in res["shared_branch_mutations"]
    assert "EGFR" in res["private_mutations"]["Primary"]
    assert len(res["edges"]) == 3

    bench = evaluate_synthetic_benchmark(n_trials=20, noise_rate=0.01, dropout_rate=0.05)
    assert bench["edge_f1"] >= 0.70


def test_ieee_metrics_and_stats():
    rng = np.random.default_rng(42)
    y = rng.integers(0, 4, size=100)
    probs = rng.dirichlet(np.ones(4), size=100)
    probs[np.arange(100), y] += 1.5
    probs /= probs.sum(axis=1, keepdims=True)

    m = compute_classification_metrics(y, probs, rare_threshold=30)
    assert m["top1_acc"] > 0.5
    assert m["top3_acc"] >= m["top1_acc"]
    mean, lo, hi = bootstrap_ci(y, probs.argmax(axis=1), n_resamples=200)
    assert lo <= mean <= hi
    p = mcnemar_test(y, probs.argmax(axis=1), rng.integers(0, 4, size=100))
    assert 0.0 <= p <= 1.0
