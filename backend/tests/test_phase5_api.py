"""Phase 5 API & latency tests (<200ms inference SLA)."""
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.inference import ART_DIR

HAS_ARTIFACTS = (ART_DIR / "mapnet.pt").exists() and (ART_DIR / "metadata.joblib").exists()


@pytest.mark.skipif(not HAS_ARTIFACTS, reason="Trained artifacts not yet exported")
def test_api_predict_explain_evolve_and_latency():
    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True

        # Predict
        resp = client.post("/api/v1/predict", json={
            "sample_id": "TEST_01",
            "mutations": {"APC": 1, "KRAS": 1, "TP53": 1, "SMAD4": 1},
            "alpha": 0.10,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["inference_ms"] < 200.0
        assert len(data["conformal_set"]) >= 1

        # Explain
        exp = client.post("/api/v1/explain", json={
            "sample_id": "TEST_01",
            "mutations": {"APC": 1, "KRAS": 1, "TP53": 1},
        })
        assert exp.status_code == 200
        assert len(exp.json()["cytoscape_nodes"]) >= 2

        # Evolve
        evo = client.post("/api/v1/evolve", json={
            "patient_id": "P_TEST",
            "is_synthetic_demo": True,
            "biopsies": [
                {"site_name": "Primary", "mutations": {"EGFR": 1, "KRAS": 1}},
                {"site_name": "Met_Liver", "mutations": {"EGFR": 1, "PIK3CA": 1}},
            ],
        })
        assert evo.status_code == 200
        assert "EGFR" in evo.json()["truncal_mutations"]
