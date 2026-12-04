"""End-to-end verification tests for simplified HCM Gene x Environment/Chemical pipeline."""

from pathlib import Path
import sys
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import app
from backend.src.vcf_parser import parse_genetic_upload

client = TestClient(app)


def test_health_and_metrics():
    res_h = client.get("/api/health")
    assert res_h.status_code == 200
    assert res_h.json()["status"] == "ok"

    res_m = client.get("/api/metrics")
    assert res_m.status_code == 200
    metrics = res_m.json()
    assert metrics["dataset_summary"]["n_genetic_features"] == 9
    assert metrics["dataset_summary"]["n_environmental_features"] == 7
    assert metrics["held_out_test_metrics"]["roc_auc"] > 0.78


def test_vcf_parser_and_young_carrier():
    vcf_path = PROJECT_ROOT / "samples" / "sample_patient_variants.vcf"
    feats, variants, fmt = parse_genetic_upload(vcf_path.name, vcf_path.read_bytes())
    assert fmt == "VCF"
    assert feats["MYBPC3"] >= 1.0
    assert any(v["gene"] == "MYBPC3" for v in variants)

    with vcf_path.open("rb") as f:
        res = client.post(
            "/api/predict",
            files={"gene_file": ("sample_patient_variants.vcf", f, "text/plain")},
            data={
                "age": "22",
                "living_environment": "1",
                "chemical_toxin_exposure": "1",
                "smoking": "0",
                "alcohol_heavy": "0",
                "unhealthy_diet_stimulants": "1",
                "intense_athletic_exertion": "1",
            },
        )
    assert res.status_code == 200
    body = res.json()
    assert body["prediction"]["hcm_risk_pct"] > 50.0
    assert body["recommendations"]["family_cascade_screening"]["first_degree_relative_risk_pct"] == 50
    assert "Young-Age Alert" in body["recommendations"]["age_guidance"]


def test_chemical_env_vs_low_risk():
    res_env = client.post(
        "/api/predict",
        data={
            "sample_name": "sample_env_chemical_profile.csv",
            "age": "45",
            "living_environment": "2",
            "chemical_toxin_exposure": "2",
            "smoking": "1",
            "alcohol_heavy": "1",
            "unhealthy_diet_stimulants": "1",
            "intense_athletic_exertion": "0",
        },
    )
    assert res_env.status_code == 200
    env_body = res_env.json()
    assert (
        env_body["prediction"]["dual_attribution"]["environmental_share_pct"]
        > env_body["prediction"]["dual_attribution"]["genetic_share_pct"]
    )

    res_low = client.post(
        "/api/predict",
        data={
            "sample_name": "sample_low_risk.csv",
            "age": "28",
            "living_environment": "0",
            "chemical_toxin_exposure": "0",
            "smoking": "0",
            "alcohol_heavy": "0",
            "unhealthy_diet_stimulants": "0",
            "intense_athletic_exertion": "0",
        },
    )
    assert res_low.status_code == 200
    low_body = res_low.json()
    assert low_body["prediction"]["risk_tier"] == "Low"
    assert low_body["recommendations"]["family_cascade_screening"]["first_degree_relative_risk_pct"] <= 10


if __name__ == "__main__":
    test_health_and_metrics()
    test_vcf_parser_and_young_carrier()
    test_chemical_env_vs_low_risk()
    print("All simplified backend pipeline & API tests passed!")
