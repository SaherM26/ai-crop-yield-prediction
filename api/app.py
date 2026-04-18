from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS


ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model_service import (
    DEFAULT_FEATURE_COLUMNS,
    get_dashboard_summary,
    load_metrics,
    load_state_summary,
    predict_from_dataframe,
    train_and_persist_model,
)


app = Flask(__name__)
CORS(app)


@app.get("/api/health")
def health() -> tuple[dict[str, str], int]:
    return {"status": "ok", "service": "crop-yield-api"}, 200


@app.get("/api/metrics")
def metrics() -> tuple[dict[str, object], int]:
    return {"metrics": load_metrics()}, 200


@app.get("/api/state-summary")
def state_summary() -> tuple[dict[str, object], int]:
    return {"states": load_state_summary()}, 200


@app.get("/api/dashboard")
def dashboard() -> tuple[object, int]:
    return jsonify(get_dashboard_summary()), 200


@app.post("/api/train")
def train() -> tuple[object, int]:
    return jsonify(train_and_persist_model()), 200


@app.post("/api/predict")
def predict() -> tuple[dict[str, object], int]:
    payload = request.get_json(silent=True)
    if not payload:
        return {"error": "JSON body is required."}, 400

    if isinstance(payload, dict):
        records = [payload]
    elif isinstance(payload, list):
        records = payload
    else:
        return {"error": "Body must be an object or list of objects."}, 400

    frame = pd.DataFrame(records)
    predictions = predict_from_dataframe(frame)
    return {"required_features": DEFAULT_FEATURE_COLUMNS, "predictions": predictions}, 200


@app.post("/api/predict-csv")
def predict_csv() -> tuple[dict[str, object], int]:
    uploaded_file = request.files.get("file")
    if uploaded_file is None:
        return {"error": "Upload a CSV file using form-data key 'file'."}, 400

    content = uploaded_file.read()
    if not content:
        return {"error": "Uploaded file is empty."}, 400

    dataframe = pd.read_csv(io.BytesIO(content))
    predictions = predict_from_dataframe(dataframe)
    return {"rows": len(predictions), "predictions": predictions}, 200


if __name__ == "__main__":
    app.run(debug=True, port=5000)
