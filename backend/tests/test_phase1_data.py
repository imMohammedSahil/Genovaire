"""Phase 1 tests: HGNC normalization, zero patient leakage, and panel masking."""
from pathlib import Path
import numpy as np
import pytest

from ml.data.harmonizer import load_tcga_dataset, normalize_gene_symbol
from ml.data.splits import make_patient_splits, assert_no_patient_leakage
from ml.data.panel_matrix import PanelDataset
from ml.data.panel_masker import build_nested_panels, apply_panel_mask, sample_stochastic_masks

ROOT = Path(__file__).resolve().parents[2]
TCGA_PATH = ROOT / "database/raw/tcga-mutations-part1.txt"


def test_hgnc_normalization():
    assert normalize_gene_symbol("mll2") == "KMT2D"
    assert normalize_gene_symbol("PARK2") == "PRKN"
    assert normalize_gene_symbol("tp53") == "TP53"


@pytest.mark.skipif(not TCGA_PATH.exists(), reason="TCGA raw file not present")
def test_tcga_load_and_zero_patient_leakage():
    X_df, y, pids, genes = load_tcga_dataset(str(TCGA_PATH))
    assert len(X_df) == 10254
    assert len(genes) == 96
    assert y.nunique() == 25

    splits = make_patient_splits(y, pids, n_splits=5, test_size=0.15, seed=42)
    tv_idx = splits["train_val_idx"]
    te_idx = splits["test_idx"]
    assert_no_patient_leakage(pids, tv_idx, te_idx)

    pids_tv = pids.iloc[tv_idx].to_numpy()
    for tr_rel, va_rel in splits["folds"]:
        assert_no_patient_leakage(pids_tv, tr_rel, va_rel)


def test_panel_masker_and_tristate():
    rng = np.random.default_rng(42)
    genes = [f"G{i}" for i in range(96)]
    freqs = np.linspace(0.5, 0.01, 96)
    panels = build_nested_panels(genes, freqs, target_sizes=(20, 40, 65, 96))

    X = (rng.random((10, 96)) < 0.1).astype(np.float32)
    M = np.ones_like(X)
    ds = PanelDataset(X_mut=X, M_obs=M, genes=genes)
    assert np.allclose(ds.panel_completeness, 1.0)

    X_m, M_m = apply_panel_mask(X, M, panels[20])
    ds_m = PanelDataset(X_mut=X_m, M_obs=M_m, genes=genes)
    assert np.allclose(ds_m.panel_completeness, 20.0 / 96.0)
    nan_mat = ds_m.to_nan_matrix()
    assert np.isnan(nan_mat[:, 20:]).all()

    stoch = sample_stochastic_masks(10, 96, panels, rng)
    assert stoch.shape == (10, 96)
