"""Unit tests for Genovaire v2 upgrades: MAP-Net v2, Mondrian+RAPS, DeLong, bootstrap tree."""
import numpy as np
import torch

from ml.calibration.conformal import (
    AdaptiveConformalPredictor,
    MondrianConformalPredictor,
    evaluate_group_coverage_generic,
)
from ml.data.ontologies import build_pathway_incidence
from ml.evaluation.metrics import delong_multiclass_ovr_test, delong_roc_test, summarize_cv_folds
from ml.evolution.clonal_tree import reconstruct_clonal_tree
from ml.models.map_net import MAPNet
from ml.models.trainer import predict_torch_proba, train_torch_model


def test_mapnet_v2_self_attn_cna_sv():
    genes = ["TP53", "KRAS", "BRAF", "PIK3CA", "PTEN", "APC", "BRCA1", "EGFR", "ALK", "ROS1"]
    H, _, _ = build_pathway_incidence(genes, min_genes_per_pathway=1)
    H_t = torch.from_numpy(H)
    rng = np.random.default_rng(7)
    N, G, C = 32, len(genes), 4

    X_mut = (rng.random((N, G)) < 0.25).astype(np.float32)
    M_mut = (rng.random((N, G)) > 0.2).astype(np.float32)
    X_cna = rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], size=(N, G)).astype(np.float32)
    M_cna = (rng.random((N, G)) > 0.3).astype(np.float32)
    X_sv = (rng.random((N, G)) < 0.05).astype(np.float32)
    M_sv = (rng.random((N, G)) > 0.1).astype(np.float32)
    y = rng.integers(0, C, size=N)

    model = MAPNet(
        H_t,
        n_classes=C,
        d_model=32,
        n_heads=4,
        keep_pathway_dim=True,
        use_pathway_self_attn=True,
        use_cna=True,
        use_sv=True,
    )
    logits, aux = model(
        torch.from_numpy(X_mut),
        torch.from_numpy(M_mut),
        return_attentions=True,
        x_cna=torch.from_numpy(X_cna),
        m_cna=torch.from_numpy(M_cna),
        x_sv=torch.from_numpy(X_sv),
        m_sv=torch.from_numpy(M_sv),
    )
    assert logits.shape == (N, C)
    assert aux["pathway_tokens"].shape == (N, H.shape[1], 32)
    assert aux["pathway_to_pathway_attn"].shape == (N, H.shape[1], H.shape[1])
    assert aux["pathway_activations"].shape == (N, H.shape[1])

    extra_tr = {"x_cna": X_cna[:24], "m_cna": M_cna[:24], "x_sv": X_sv[:24], "m_sv": M_sv[:24]}
    extra_va = {"x_cna": X_cna[24:], "m_cna": M_cna[24:], "x_sv": X_sv[24:], "m_sv": M_sv[24:]}
    trained, _ = train_torch_model(
        model, X_mut[:24], M_mut[:24], y[:24], X_mut[24:], M_mut[24:], y[24:],
        n_classes=C, epochs=2, use_amp=False, extra_tr=extra_tr, extra_va=extra_va,
    )
    probs = predict_torch_proba(trained, X_mut[24:], M_mut[24:], extra=extra_va)
    assert probs.shape == (8, C)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)


def test_mondrian_raps_conformal():
    rng = np.random.default_rng(42)
    N, C = 600, 6
    # Skewed class distribution (rare vs common)
    probs_c = np.array([0.05, 0.05, 0.12, 0.18, 0.25, 0.35])
    y = rng.choice(C, size=N, p=probs_c)
    logits = rng.normal(0, 1.5, size=(N, C))
    logits[np.arange(N), y] += 1.8
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)
    comp = rng.uniform(0.25, 1.0, size=N)

    # Global RAPS baseline
    raps = AdaptiveConformalPredictor(alpha=0.10, score_type="raps", k_reg=2, lam_reg=0.05)
    raps.fit(probs[:300], y[:300])
    raps_ev = raps.evaluate(probs[300:], y[300:], panel_completeness=comp[300:])
    assert raps_ev["coverage"] >= 0.80

    # Mondrian + RAPS
    mcp = MondrianConformalPredictor(alpha=0.10, score_type="raps", k_reg=2, lam_reg=0.05, min_group_size=15)
    mcp.fit(probs[:300], y[:300], panel_completeness=comp[:300])
    m_ev = mcp.evaluate_groups(probs[300:], y[300:], panel_completeness=comp[300:])
    assert "worst_group_coverage" in m_ev
    assert "coverage_gap" in m_ev
    assert m_ev["coverage"] >= 0.80
    assert 0.0 <= m_ev["coverage_gap"] <= 1.0

    g_ev = evaluate_group_coverage_generic(
        raps.predict_sets(probs[300:], comp[300:])["sets"], y[300:], mcp.class_to_freq_group
    )
    assert "worst_group_coverage" in g_ev


def test_delong_and_cv_summary():
    rng = np.random.default_rng(123)
    y_bin = rng.integers(0, 2, size=300)
    strong = y_bin * 2.0 + rng.normal(0, 1.0, size=300)
    weak = y_bin * 0.3 + rng.normal(0, 1.0, size=300)
    res = delong_roc_test(y_bin, strong, weak)
    assert res["auc_a"] > res["auc_b"]
    assert res["p_value"] < 0.01

    y_mc = rng.integers(0, 4, size=240)
    pa = rng.dirichlet(np.ones(4), size=240)
    pa[np.arange(240), y_mc] += 2.0
    pa /= pa.sum(axis=1, keepdims=True)
    pb = rng.dirichlet(np.ones(4), size=240)
    pb[np.arange(240), y_mc] += 0.5
    pb /= pb.sum(axis=1, keepdims=True)
    mc_res = delong_multiclass_ovr_test(y_mc, pa, pb)
    assert mc_res["macro_delta_auc"] > 0
    assert mc_res["p_value"] < 0.01

    s = summarize_cv_folds([{"acc": 0.4}, {"acc": 0.5}, {"acc": 0.6}])
    assert np.isclose(s["acc"]["mean"], 0.5)
    assert np.isclose(s["acc"]["std"], 0.1)


def test_clonal_tree_bootstrap_edge_confidence():
    genes = ["TP53", "KRAS", "EGFR", "PIK3CA", "BRAF", "APC", "PTEN", "SMAD4", "CDKN2A", "RB1"]
    X = np.array([
        [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],  # Primary
        [1, 1, 1, 0, 1, 0, 0, 0, 0, 0],  # Met_Liver
        [1, 0, 0, 0, 0, 1, 1, 0, 0, 0],  # Met_Brain
    ], dtype=np.float32)
    M = np.ones_like(X)
    res = reconstruct_clonal_tree(["Primary", "Met_Liver", "Met_Brain"], X, M, genes, n_bootstrap=50, seed=42)
    assert res["n_bootstrap"] == 50
    for edge in res["edges"]:
        assert "bootstrap_confidence" in edge
        assert 0.0 <= edge["bootstrap_confidence"] <= 1.0
