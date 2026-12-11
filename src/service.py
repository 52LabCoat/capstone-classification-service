"""Local inference app. Importing this module performs no training or file writes."""
from html import escape
from pathlib import Path
from typing import Literal
import math
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field

from .config import FEATURES

class EquipmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    temperature_c: float | None = Field(ge=-20, le=160)
    vibration_mm_s: float | None = Field(ge=0, le=60)
    pressure_kpa: float | None = Field(ge=0, le=1000)
    hours_since_service: float | None = Field(ge=0, le=30000)
    load_percent: float | None = Field(ge=0, le=100)
    machine_type: Literal["compressor", "fan", "pump"] | None


def as_row(payload):
    values = payload.model_dump()
    return pd.DataFrame([{k: np.nan if values[k] is None else values[k] for k in FEATURES}], columns=FEATURES)


def dashboard_html(metadata):
    """Escape text at the presentation boundary. All numbers come from the release."""
    summary, test = metadata["training_summary"], metadata["final_test"]
    hist = summary["temperature_histogram"]
    bars = []
    maximum = max(hist["counts"]) or 1
    for i, count in enumerate(hist["counts"]):
        label = f'{hist["edges"][i]:g}–{hist["edges"][i+1]:g}'
        width = 100 * count / maximum
        bars.append(f'<tr><th scope="row">{escape(label)}</th><td><div style="background:#207f91;width:{width:.1f}%;height:18px"></div></td><td>{count}</td></tr>')
    rows = []
    for field, stats in summary["numeric"].items():
        rows.append(f'<tr><th scope="row">{escape(field)}</th><td>{int(stats["count"])}</td><td>{stats["mean"]:.2f}</td><td>{stats["std"]:.2f}</td><td>{stats["min"]:.2f}</td><td>{stats["max"]:.2f}</td></tr>')
    scores = ''.join(f'<tr><th scope="row">{escape(k)}</th><td>{test[k]:.3f}</td></tr>'
                     for k in ["roc_auc", "accuracy", "precision", "recall", "f1", "log_loss"])
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Equipment model evidence</title>
<style>body{{font:17px Arial;max-width:1000px;margin:35px auto;padding:0 20px;color:#173343;line-height:1.55}}table{{border-collapse:collapse;width:100%;margin-bottom:28px}}td,th{{padding:8px;border-bottom:1px solid #c4d2d8;text-align:left}}h1,h2{{color:#175467}}caption{{text-align:left;font-weight:bold}}.note{{background:#eef6f6;padding:16px}}</style>
<h1>Equipment model evidence</h1><p>Version: <strong>{escape(str(metadata["model_version"]))}</strong>. Selected model: {escape(str(metadata["selected_candidate"]))}.</p>
<p class="note">Educational simulation. These are fictional equipment readings and do not support real maintenance or safety decisions.</p>
<h2>Training data</h2><p>{summary["rows"]} rows. Service-needed proportion: {summary["positive_rate"]:.1%}. Source: {escape(str(summary["population"]))}.</p>
<table><caption>Descriptive statistics from training rows</caption><thead><tr><th scope="col">Feature</th><th scope="col">Observed n</th><th scope="col">Mean</th><th scope="col">SD</th><th scope="col">Minimum</th><th scope="col">Maximum</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<table><caption>Temperature distribution in training rows, degrees Celsius</caption><thead><tr><th scope="col">Temperature bin</th><th scope="col">Frequency bar</th><th scope="col">Count</th></tr></thead><tbody>{''.join(bars)}</tbody></table>
<h2>Frozen final-test report</h2><p>{test["n"]} held-out rows, including {test["positive_cases"]} service-needed cases. Classification threshold: {test["threshold"]:.2f}. These aggregate results describe this held-out sample.</p>
<table><caption>Saved metrics, computed before release</caption><thead><tr><th scope="col">Metric</th><th scope="col">Value</th></tr></thead><tbody>{scores}</tbody></table>
<p>The API uses the complete saved preprocessing and model pipeline. The dashboard reads release metadata and performs no model selection or retraining.</p></html>'''


def create_app(artifact_path):
    """Load one locally trusted model bundle once per application creation."""
    path = Path(artifact_path)
    if not path.is_file():
        raise FileNotFoundError("Run the training demonstration before creating the service.")
    bundle = joblib.load(path)
    pipeline, metadata = bundle["pipeline"], bundle["metadata"]
    if metadata["features"] != FEATURES:
        raise ValueError("The saved feature contract does not match this service.")
    if set(pipeline.classes_) != {0, 1}:
        raise ValueError("Expected binary classes 0 and 1.")
    positive = list(pipeline.classes_).index(1)
    app = FastAPI(title="Capstone equipment reference", version="1")
    app.state.pipeline = pipeline
    app.state.metadata = metadata

    @app.exception_handler(RequestValidationError)
    async def safe_validation_error(request, exc):
        # An invalid NaN/Infinity may occur in the error's input field. Make
        # that error JSON-safe without accepting it as a prediction input.
        def clean(value):
            if isinstance(value, float) and not math.isfinite(value):
                return str(value)
            if isinstance(value, dict):
                return {str(k): clean(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [clean(v) for v in value]
            if isinstance(value, (str, int, float, bool)) or value is None:
                return value
            return str(value)
        return JSONResponse(status_code=422, content={"detail": clean(exc.errors())})

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": metadata["model_version"]}

    @app.get("/model-info")
    def model_info():
        return {"model_version": metadata["model_version"], "features": FEATURES,
                "threshold": metadata["threshold"], "positive_class": 1,
                "class_meanings": metadata["class_meanings"], "dataset_sha256": metadata["dataset_sha256"]}

    @app.post("/predict")
    def predict(payload: EquipmentInput):
        probability = float(pipeline.predict_proba(as_row(payload))[0, positive])
        return {"prediction": int(probability >= metadata["threshold"]),
                "probability_needs_service": probability,
                "model_version": metadata["model_version"]}

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard():
        return dashboard_html(metadata)

    return app
