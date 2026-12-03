"""Phase 3 tests: Calibration, Conformal Prediction Sets, OOD Abstention, and Pathway XAI."""
import numpy as np
import torch

from ml.calibration.calibrate import TemperatureScaler, compute_brier_nll
from ml.calibration.conformal import AdaptiveConformalPredictor
from ml.data.ontologies import build_pathway_incidence
from ml.models.map_net import MAPNet
from ml.xai.pathway_xai import compute_mapnet_attributions, explanation_stability_score


def test_temperature_scaling_and_conformal():
    rng = np.random.default_rng(42)
    N, C = 400, 6
    logits = rng.normal(0, 2.0, size=(N, C))
    y = logits.argmax(axis=1)
    # Inject ~15% label noise
    flip = rng.random(N) < 0.15
    y[flip] = rng.integers(0, C, size=flip.sum())

    scaler = TemperatureScaler().fit(logits[:200], y[:200])
    cal_probs = scaler.predict_proba(logits[:200])
    test_probs = scaler.predict_proba(logits[200:])

    metrics = compute_brier_nll(test_probs, y[200:])
    assert 0.0 <= metrics["ece"] <= 1.0

    acp = AdaptiveConformalPredictor(alpha=0.10, min_panel_completeness=0.25)
    acp.fit(cal_probs, y[:200])
    ev = acp.evaluate(test_probs, y[200:], panel_completeness=np.ones(200))
    assert ev["coverage"] >= 0.80  # finite-sample around 0.90
    assert ev["mean_set_size"] >= 1.0

    # Low panel completeness should trigger abstention
    low_cov = acp.predict_sets(test_probs[:5], panel_completeness=np.full(5, 0.10))
    assert low_cov["abstain"].all()


def test_pathway_xai_and_stability():
    genes = ["TP53", "KRAS", "BRAF", "PIK3CA", "PTEN", "APC", "BRCA1", "EGFR"]
    H, pnames, _ = build_pathway_incidence(genes, min_genes_per_pathway=1)
    model = MAPNet(torch.from_numpy(H), n_classes=4, d_model=16, n_heads=2)

    rng = np.random.default_rng(7)
    X = (rng.random((12, len(genes))) < 0.4).astype(np.float32)
    M_full = np.ones_like(X)
    M_half = np.ones_like(X)
    M_half[:, :3] = 0.0

    res_full = compute_mapnet_attributions(model, X, M_full, H, genes, pnames)
    res_half = compute_mapnet_attributions(model, X * M_half, M_half, H, genes, pnames)

    assert res_full["gene_attr"].shape == (12, len(genes))
    assert res_full["pathway_attr"].shape == (12, len(pnames))
    stab = explanation_stability_score(res_full["pathway_attr"], res_half["pathway_attr"], k=3)
    assert "jaccard@3" in stab and "mean_spearman" in stab
