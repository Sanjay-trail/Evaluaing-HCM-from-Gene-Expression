"""FastAPI backend for simplified CardioGxE — HCM Gene x Environment/Chemical Screening."""

import json
import sys
from pathlib import Path
from typing import Optional
import joblib
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.recommendations import build_recommendations
from backend.src.schema import (
    ALL_FEATURES,
    CHEMICAL_EXPOSURE_LABELS,
    ENV_FEATURES,
    GENETIC_FEATURES,
    HEALTHY_BASELINE,
    LIVING_ENV_LABELS,
)
from backend.src.train_and_evaluate import train_and_validate
from backend.src.vcf_parser import _summarize_detected_variants, parse_genetic_upload

ARTIFACTS_DIR = PROJECT_ROOT / "backend" / "artifacts"
SAMPLES_DIR = PROJECT_ROOT / "samples"
MODEL_PATH = ARTIFACTS_DIR / "hcm_bundle.joblib"
METRICS_PATH = ARTIFACTS_DIR / "validation_metrics.json"

app = FastAPI(
    title="CardioGxE — Simplified HCM Gene x Environment/Chemical API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model_cache = None


def get_model():
    global _model_cache
    if _model_cache is None:
        if not MODEL_PATH.exists():
            train_and_validate()
        _model_cache = joblib.load(MODEL_PATH)
    return _model_cache


@app.get("/api/health")
def health_check():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.get("/api/schema")
def get_schema():
    sample_files = sorted([p.name for p in SAMPLES_DIR.glob("*") if p.is_file()]) if SAMPLES_DIR.exists() else []
    return {
        "living_env_labels": LIVING_ENV_LABELS,
        "chemical_exposure_labels": CHEMICAL_EXPOSURE_LABELS,
        "genetic_features": GENETIC_FEATURES,
        "environmental_features": ENV_FEATURES,
        "healthy_baseline": HEALTHY_BASELINE,
        "available_samples": sample_files,
    }


@app.get("/api/metrics")
def get_validation_metrics():
    if not METRICS_PATH.exists():
        return train_and_validate()
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.get("/api/samples/{filename}")
def get_sample_file(filename: str):
    target = (SAMPLES_DIR / filename).resolve()
    if not target.exists() or target.parent != SAMPLES_DIR.resolve():
        raise HTTPException(status_code=404, detail="Sample file not found.")
    return PlainTextResponse(target.read_text(encoding="utf-8"), media_type="text/plain")


@app.post("/api/predict")
async def predict_hcm(
    gene_file: Optional[UploadFile] = File(default=None),
    sample_name: Optional[str] = Form(default=None),
    age: float = Form(default=28.0),
    living_environment: int = Form(default=0),
    chemical_toxin_exposure: int = Form(default=0),
    smoking: int = Form(default=0),
    alcohol_heavy: int = Form(default=0),
    unhealthy_diet_stimulants: int = Form(default=0),
    intense_athletic_exertion: int = Form(default=0),
    family_history_hcm: Optional[float] = Form(default=None),
):
    model = get_model()
    patient_features = {k: float(v) for k, v in HEALTHY_BASELINE.items()}
    detected_variants = []
    input_source = "Baseline Genetic Profile"
    file_format = "None"

    if gene_file is not None and gene_file.filename:
        raw_bytes = await gene_file.read()
        if not raw_bytes.strip():
            raise HTTPException(status_code=400, detail="Uploaded genetic file is empty.")
        try:
            g_feats, detected_variants, file_format = parse_genetic_upload(gene_file.filename, raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse genetic file: {exc}") from exc
        patient_features.update(g_feats)
        input_source = gene_file.filename
    elif sample_name:
        target = (SAMPLES_DIR / sample_name).resolve()
        if not target.exists() or target.parent != SAMPLES_DIR.resolve():
            raise HTTPException(status_code=404, detail=f"Sample '{sample_name}' not found.")
        g_feats, detected_variants, file_format = parse_genetic_upload(target.name, target.read_bytes())
        patient_features.update(g_feats)
        input_source = f"Sample: {target.name}"
    else:
        detected_variants = _summarize_detected_variants(patient_features)

    patient_features["age"] = float(age)
    patient_features["living_environment"] = float(living_environment)
    patient_features["chemical_toxin_exposure"] = float(chemical_toxin_exposure)
    patient_features["smoking"] = float(smoking)
    patient_features["alcohol_heavy"] = float(alcohol_heavy)
    patient_features["unhealthy_diet_stimulants"] = float(unhealthy_diet_stimulants)
    patient_features["intense_athletic_exertion"] = float(intense_athletic_exertion)
    if family_history_hcm is not None:
        patient_features["family_history_hcm"] = float(family_history_hcm)

    explanation = model.explain_patient(patient_features)
    recommendations = build_recommendations(patient_features, explanation, detected_variants)

    return {
        "input_summary": {
            "genetic_source": input_source,
            "file_format": file_format,
            "living_environment_label": LIVING_ENV_LABELS.get(int(living_environment), "Clean / Rural / Suburban"),
            "chemical_exposure_label": CHEMICAL_EXPOSURE_LABELS.get(int(chemical_toxin_exposure), "None / Minimal"),
            "features_used": {k: patient_features[k] for k in ALL_FEATURES},
            "detected_variants": detected_variants,
        },
        "prediction": explanation,
        "recommendations": recommendations,
    }
