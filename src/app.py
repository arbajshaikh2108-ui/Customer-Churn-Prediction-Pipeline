"""FastAPI service exposing the trained churn model.

Run:  uvicorn src.app:app --reload      Docs: http://127.0.0.1:8000/docs
"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.schemas import CustomerData, PredictionResponse

MODEL_PATH = Path("models/churn_model.joblib")
log = logging.getLogger("api")
artifact: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        log.error("Model file %s not found. Run `python -m src.train` first.", MODEL_PATH)
    else:
        artifact.update(joblib.load(MODEL_PATH))
        log.info("Loaded model '%s'", artifact["model_name"])
    yield
    artifact.clear()


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Returns churn probability and a binary prediction for a subscription customer.",
    version="1.0.0",
    lifespan=lifespan,
)


def risk_band(p: float) -> str:
    return "high" if p >= 0.7 else "medium" if p >= 0.4 else "low"


@app.get("/health", tags=["meta"])
def health():
    return {"status": "ok" if artifact else "model_not_loaded",
            "model": artifact.get("model_name")}


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(customer: CustomerData):
    if not artifact:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")

    frame = pd.DataFrame([customer.model_dump()])
    probability = float(artifact["pipeline"].predict_proba(frame)[0, 1])
    threshold = artifact["threshold"]
    return PredictionResponse(
        churn_probability=round(probability, 4),
        churn_prediction=int(probability >= threshold),
        risk_level=risk_band(probability),
        threshold=round(threshold, 2),
        model_name=artifact["model_name"],
    )
