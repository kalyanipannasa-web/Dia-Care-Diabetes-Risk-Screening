"""
Dia Care - FastAPI service
Serves the calibrated diabetes-risk model trained on the CDC BRFSS2015 dataset.

Run:  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
Docs: http://localhost:8000/docs
"""
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import recommendations as rec

HERE = Path(__file__).parent
model = joblib.load(HERE / "diabetes_model.joblib")
meta = json.loads((HERE / "model_meta.json").read_text())
FEATURES = meta["features"]

app = FastAPI(title="Dia Care API", version="1.0",
              description="Calibrated diabetes-risk scoring (CDC BRFSS2015).")

# Allow the Streamlit UI (different port) to call this API
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


class Patient(BaseModel):
    # All fields match the BRFSS2015 schema. Binary fields are 0/1.
    HighBP: int = Field(0, ge=0, le=1, description="High blood pressure")
    HighChol: int = Field(0, ge=0, le=1, description="High cholesterol")
    CholCheck: int = Field(1, ge=0, le=1, description="Cholesterol check in 5 yrs")
    BMI: float = Field(28, ge=10, le=100, description="Body Mass Index")
    Smoker: int = Field(0, ge=0, le=1)
    Stroke: int = Field(0, ge=0, le=1)
    HeartDiseaseorAttack: int = Field(0, ge=0, le=1)
    PhysActivity: int = Field(1, ge=0, le=1, description="Physical activity in last 30 days")
    Fruits: int = Field(1, ge=0, le=1)
    Veggies: int = Field(1, ge=0, le=1)
    HvyAlcoholConsump: int = Field(0, ge=0, le=1)
    AnyHealthcare: int = Field(1, ge=0, le=1)
    NoDocbcCost: int = Field(0, ge=0, le=1, description="Couldn't see doctor due to cost")
    GenHlth: int = Field(3, ge=1, le=5, description="General health 1=excellent..5=poor")
    MentHlth: int = Field(0, ge=0, le=30, description="Days poor mental health (0-30)")
    PhysHlth: int = Field(0, ge=0, le=30, description="Days poor physical health (0-30)")
    DiffWalk: int = Field(0, ge=0, le=1, description="Difficulty walking")
    Sex: int = Field(0, ge=0, le=1, description="0=female, 1=male")
    Age: int = Field(7, ge=1, le=13, description="Age band 1=18-24 .. 13=80+")
    Education: int = Field(4, ge=1, le=6)
    Income: int = Field(5, ge=1, le=8)


def risk_band(p: float) -> str:
    if p < 0.20:
        return "Low"
    if p < 0.50:
        return "Moderate"
    return "High"


@app.get("/")
def root():
    return {"service": "Dia Care API", "status": "ok",
            "model_roc_auc": meta.get("roc_auc"), "docs": "/docs"}


@app.post("/predict")
def predict(patient: Patient):
    row = pd.DataFrame([[getattr(patient, f) for f in FEATURES]], columns=FEATURES)
    prob = float(model.predict_proba(row)[0, 1])

    # Lightweight, honest "why": flag the patient's own elevated risk factors
    flags = []
    if patient.HighBP: flags.append("High blood pressure")
    if patient.HighChol: flags.append("High cholesterol")
    if patient.BMI >= 30: flags.append(f"BMI {patient.BMI} (obese range)")
    elif patient.BMI >= 25: flags.append(f"BMI {patient.BMI} (overweight range)")
    if patient.GenHlth >= 4: flags.append("Self-reported poor general health")
    if patient.Age >= 9: flags.append("Older age band")
    if patient.HeartDiseaseorAttack: flags.append("History of heart disease")
    if patient.DiffWalk: flags.append("Difficulty walking")
    if not patient.PhysActivity: flags.append("No recent physical activity")

    return {
        "risk_probability": round(prob, 4),
        "risk_percent": round(prob * 100, 1),
        "risk_band": risk_band(prob),
        "contributing_factors": flags or ["No major risk factors flagged"],
        "disclaimer": "Screening estimate only. Not a medical diagnosis.",
    }


@app.post("/recommend")
def recommend(patient: Patient):
    """Full personalized plan: risk + counterfactuals + diet + age-based exercise."""
    pdict = patient.model_dump()
    row = pd.DataFrame([[pdict[f] for f in FEATURES]], columns=FEATURES)
    prob = float(model.predict_proba(row)[0, 1])
    plan = rec.build(model, FEATURES, pdict)
    return {
        "risk_percent": round(prob * 100, 1),
        "risk_band": risk_band(prob),
        **plan,
    }
