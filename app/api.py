from pathlib import Path
import json

import pandas as pd
from fastapi import FastAPI, HTTPException

app = FastAPI(
    title="Maritime Anomaly Detection API",
    description="API for validated AI vessel anomaly results and AIS-presence data.",
    version="1.0.0",
)

AI_PATH = Path("/home/ubuntu/app_data/ai_outputs/ai_vessel_anomaly_results.parquet")
PRESENCE_PATH = Path("/home/ubuntu/app_data/dashboard_data/vessel_presence_cells.parquet")
SUMMARY_PATH = Path("/home/ubuntu/app_data/dashboard_data/vessel_presence_summary.parquet")
COVERAGE_PATH = Path("/home/ubuntu/app_data/dashboard_data/presence_coverage.json")

ai = pd.read_parquet(AI_PATH)
presence = pd.read_parquet(PRESENCE_PATH)
summary = pd.read_parquet(SUMMARY_PATH)

with open(COVERAGE_PATH) as f:
    coverage = json.load(f)


@app.get("/")
def root():
    return {
        "service": "Maritime Anomaly Detection API",
        "status": "ok",
        "ai_rows": len(ai),
        "ai_vessels": int(ai["vessel_id"].nunique()),
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "ai_rows": len(ai),
        "ai_vessels": int(ai["vessel_id"].nunique()),
        "presence_cells": len(presence),
    }


@app.get("/coverage")
def get_coverage():
    return coverage


@app.get("/vessels")
def vessels(limit: int = 100):
    if limit < 1 or limit > 1000:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 1000")

    cols = [
        c for c in [
            "vessel_id",
            "primary_region",
            "anomaly_score",
            "anomaly_label",
            "model_agreement",
        ]
        if c in summary.columns
    ]

    return summary[cols].head(limit).to_dict(orient="records")


@app.get("/vessels/{vessel_id}")
def vessel(vessel_id: str):
    rows = ai[ai["vessel_id"].astype(str) == str(vessel_id)]

    if rows.empty:
        raise HTTPException(status_code=404, detail="Vessel not found")

    return rows.to_dict(orient="records")


@app.get("/vessels/{vessel_id}/presence")
def vessel_presence(vessel_id: str):
    rows = presence[presence["vessel_id"].astype(str) == str(vessel_id)]

    if rows.empty:
        raise HTTPException(
            status_code=404,
            detail="No AIS-presence records found for vessel",
        )

    return rows.to_dict(orient="records")
