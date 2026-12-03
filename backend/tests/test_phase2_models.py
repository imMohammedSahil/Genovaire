"""Phase 2 smoke tests: Ontology matrix, tree baselines, deep baselines, and MAP-Net."""
import numpy as np
import torch

from ml.data.ontologies import build_pathway_incidence
from ml.models.baselines_tree import build_tree_or_linear_baseline, prepare_tabular_features
from ml.models.baselines_deep import MLPBaseline, PathDNNBaseline, GeneGraphGCNBaseline
from ml.models.map_net import MAPNet
from ml.models.trainer import train_torch_model, predict_torch_proba


def test_ontology_and_models_smoke():
    genes = ["TP53", "KRAS", "BRAF", "PIK3CA", "PTEN", "APC", "BRCA1", "EGFR", "NOVEL1", "NOVEL2"]
    H, pnames, annotated = build_pathway_incidence(genes, min_genes_per_pathway=1)
    assert H.shape[0] == len(genes)
    assert len(pnames) >= 5
    assert annotated[-1] == 0.0  # NOVEL2 unannotated

    rng = np.random.default_rng(42)
    N, G, C = 40, len(genes), 4
    X = (rng.random((N, G)) < 0.25).astype(np.float32)
    M = (rng.random((N, G)) > 0.2).astype(np.float32)
    y = rng.integers(0, C, size=N)

    # Tree baseline (LightGBM) with NaN mode
    X_nan = prepare_tabular_features(X, M, missing_mode="nan")
    lgbm = build_tree_or_linear_baseline("lightgbm", n_classes=C)
    lgbm.fit(X_nan, y)
    assert lgbm.predict_proba(X_nan).shape == (N, C)

    # Deep baselines + MAP-Net forward
    H_t = torch.from_numpy(H)
    x_t, m_t = torch.from_numpy(X), torch.from_numpy(M)
    for model in [
        MLPBaseline(G, C, hidden_dim=32, use_mask_input=True),
        PathDNNBaseline(H_t, C, hidden_dim=32),
        GeneGraphGCNBaseline(H_t, C, hidden_dim=32),
    ]:
        out = model(x_t, m_t)
        assert out.shape == (N, C)

    mapnet = MAPNet(H_t, C, d_model=32, n_heads=4)
    logits, aux = mapnet(x_t, m_t, return_attentions=True)
    assert logits.shape == (N, C)
    assert aux["pathway_activations"].shape == (N, H.shape[1])
    assert aux["gene_to_pathway_attn"].shape == (N, H.shape[1], G)

    trained, metrics = train_torch_model(mapnet, X[:30], M[:30], y[:30], X[30:], M[30:], y[30:], n_classes=C, epochs=2, use_amp=False)
    probs = predict_torch_proba(trained, X[30:], M[30:])
    assert probs.shape == (10, C)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
