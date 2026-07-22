"""
Prediction API for the house price model.

Run: uvicorn api:app --reload --port 8000
Then: POST http://localhost:8000/predict
Docs (auto-generated): http://localhost:8000/docs
"""

import sys
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parent))
from src.preprocessing import FEATURE_COLS
from src.train import ROOT, load_registry

app = FastAPI(
    title="Nigerian House Price Prediction API",
    description="Predicts house price and reports which model version served the prediction.",
    version="1.0",
)

_state = {"artifact": None, "entry": None}

KNOWN_TITLES = [
    "Detached Duplex", "Terraced Duplexes", "Semi Detached Duplex",
    "Detached Bungalow", "Block of Flats", "Semi Detached Bungalow",
    "Terraced Bungalow",
]
KNOWN_STATES = [
    "Abuja", "Lagos", "Edo", "Ogun", "Oyo", "Imo", "Anambara", "Rivers",
    "Enugu", "Kaduna", "Kwara", "Nasarawa", "Abia", "Delta", "Akwa Ibom",
]


class PredictionRequest(BaseModel):
    bedrooms: int = Field(..., ge=1, le=20, description="Number of bedrooms")
    bathrooms: int = Field(..., ge=1, le=20, description="Number of bathrooms")
    toilets: int = Field(..., ge=1, le=20, description="Number of toilets")
    parking_space: int = Field(..., ge=0, le=20, description="Number of parking spaces")
    title: str = Field(..., description=f"Property type. One of: {KNOWN_TITLES}")
    state: str = Field(..., description=f"Nigerian state. One of: {KNOWN_STATES}")
    town: str = Field(..., description="Town/area name (unknown towns fall back to 'Other')")


class PredictionResponse(BaseModel):
    predicted_price_naira: float
    model_version: str
    town_bucket_used: str
    note: str


def _load_active_model():
    registry = load_registry()
    if registry["active_version"] is None:
        raise HTTPException(status_code=503, detail="No trained model available. Run `python -m src.train` first.")
    entry = next(v for v in registry["versions"] if v["version_id"] == registry["active_version"])
    artifact = joblib.load(ROOT / entry["artifact_path"])
    return artifact, entry


@app.on_event("startup")
def startup():
    artifact, entry = _load_active_model()
    _state["artifact"] = artifact
    _state["entry"] = entry


@app.get("/health")
def health():
    return {"status": "ok", "active_model_version": _state["entry"]["version_id"] if _state["entry"] else None}


@app.get("/model-info")
def model_info():
    if _state["entry"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return _state["entry"]


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    if _state["artifact"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    artifact = _state["artifact"]
    known_towns = set(artifact["known_towns"])
    town_bucket = req.town if req.town in known_towns else "Other"

    row = pd.DataFrame([{
        "bedrooms": req.bedrooms,
        "bathrooms": req.bathrooms,
        "toilets": req.toilets,
        "parking_space": req.parking_space,
        "title": req.title,
        "state": req.state,
        "town_grouped": town_bucket,
    }])[FEATURE_COLS]

    pred_log = artifact["pipeline"].predict(row)[0]
    pred_naira = float(np.expm1(pred_log))

    return PredictionResponse(
        predicted_price_naira=round(pred_naira, 2),
        model_version=_state["entry"]["version_id"],
        town_bucket_used=town_bucket,
        note=(
            "Town not seen in training — used 'Other' bucket, prediction is a rough estimate."
            if town_bucket == "Other" and req.town not in known_towns
            else "OK"
        ),
    )


@app.post("/reload-model")
def reload_model():
    """Call this after src.monitor triggers a retrain, so the API picks up the new version
    without a server restart."""
    artifact, entry = _load_active_model()
    _state["artifact"] = artifact
    _state["entry"] = entry
    return {"reloaded": True, "active_model_version": entry["version_id"]}
