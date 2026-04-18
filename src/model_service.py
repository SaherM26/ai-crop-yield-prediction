from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data_preprocessing import (
    DEFAULT_FEATURE_COLUMNS,
    TARGET_COLUMN,
    clean_dataset,
    load_dataset,
    split_features_and_target,
)


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "crop_yield_india_weather_soil.csv"
MODEL_PATH = BASE_DIR / "models" / "gradient_boosting_pipeline.joblib"
METRICS_JSON_PATH = BASE_DIR / "outputs" / "evaluation_metrics.json"
METRICS_TEXT_PATH = BASE_DIR / "outputs" / "evaluation_metrics.txt"
PREDICTIONS_PATH = BASE_DIR / "outputs" / "predictions.csv"
STATE_SUMMARY_PATH = BASE_DIR / "outputs" / "state_summary.json"


def ensure_directories() -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)


def build_pipeline(features: pd.DataFrame) -> Pipeline:
    categorical_columns = features.select_dtypes(include=["object", "string"]).columns.tolist()
    numeric_columns = features.select_dtypes(exclude=["object", "string"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                numeric_columns,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                GradientBoostingRegressor(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=3,
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate_model(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)
    return {"mae": float(mae), "rmse": float(rmse), "r2_score": float(r2)}


def generate_state_summary(dataframe: pd.DataFrame) -> list[dict[str, float | str]]:
    state_frame = (
        dataframe.groupby("state", as_index=False)
        .agg(
            avg_yield=("yield_ton_per_hectare", "mean"),
            avg_rainfall=("rainfall_mm", "mean"),
            avg_temperature=("temperature_c", "mean"),
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
        )
        .sort_values(by="avg_yield", ascending=False)
    )
    return json.loads(state_frame.round(3).to_json(orient="records"))


def save_outputs(
    metrics: dict[str, float],
    cleaned_dataframe: pd.DataFrame,
    actual: pd.Series,
    predicted: np.ndarray,
) -> None:
    ensure_directories()

    METRICS_JSON_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    metrics_text = "\n".join(
        [
            f"MAE: {metrics['mae']:.4f}",
            f"RMSE: {metrics['rmse']:.4f}",
            f"R2 Score: {metrics['r2_score']:.4f}",
        ]
    )
    METRICS_TEXT_PATH.write_text(metrics_text, encoding="utf-8")

    prediction_frame = pd.DataFrame(
        {
            "actual_yield": actual.reset_index(drop=True),
            "predicted_yield": predicted,
        }
    )
    prediction_frame.to_csv(PREDICTIONS_PATH, index=False)

    state_summary = generate_state_summary(cleaned_dataframe)
    STATE_SUMMARY_PATH.write_text(json.dumps(state_summary, indent=2), encoding="utf-8")


def train_and_persist_model() -> dict[str, object]:
    dataframe = load_dataset(DATA_PATH)
    cleaned_dataframe = clean_dataset(dataframe)
    features, target = split_features_and_target(cleaned_dataframe)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )

    pipeline = build_pipeline(features)
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    metrics = evaluate_model(y_test, predictions)

    ensure_directories()
    joblib.dump(pipeline, MODEL_PATH)
    save_outputs(metrics, cleaned_dataframe, y_test, predictions)

    return {
        "metrics": metrics,
        "state_summary": generate_state_summary(cleaned_dataframe),
        "records": len(cleaned_dataframe),
        "features": DEFAULT_FEATURE_COLUMNS,
    }


def load_or_train_model() -> Pipeline:
    if not MODEL_PATH.exists():
        train_and_persist_model()
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict[str, float]:
    if not METRICS_JSON_PATH.exists():
        train_and_persist_model()
    return json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))


def load_state_summary() -> list[dict[str, float | str]]:
    if not STATE_SUMMARY_PATH.exists():
        train_and_persist_model()
    return json.loads(STATE_SUMMARY_PATH.read_text(encoding="utf-8"))


def load_clean_dataset() -> pd.DataFrame:
    return clean_dataset(load_dataset(DATA_PATH))


def predict_from_dataframe(dataframe: pd.DataFrame) -> list[dict[str, object]]:
    model = load_or_train_model()
    input_frame = dataframe.copy()

    for column in DEFAULT_FEATURE_COLUMNS:
        if column not in input_frame.columns:
            input_frame[column] = np.nan

    ordered_frame = input_frame[DEFAULT_FEATURE_COLUMNS]
    predictions = model.predict(ordered_frame)

    result_frame = ordered_frame.copy()
    result_frame["predicted_yield_ton_per_hectare"] = predictions
    return json.loads(result_frame.to_json(orient="records"))


def get_dashboard_summary() -> dict[str, object]:
    cleaned_dataframe = load_clean_dataset()
    metrics = load_metrics()
    state_summary = load_state_summary()

    top_states = state_summary[:5]
    top_crops = (
        cleaned_dataframe.groupby("crop", as_index=False)["yield_ton_per_hectare"]
        .mean()
        .rename(columns={"yield_ton_per_hectare": "avg_yield"})
        .sort_values(by="avg_yield", ascending=False)
    )

    yearly_trend = (
        cleaned_dataframe.groupby("year", as_index=False)["yield_ton_per_hectare"]
        .mean()
        .rename(columns={"yield_ton_per_hectare": "avg_yield"})
        .sort_values(by="year")
    )

    return {
        "metrics": metrics,
        "kpis": {
            "records": int(len(cleaned_dataframe)),
            "states": int(cleaned_dataframe["state"].nunique()),
            "crops": int(cleaned_dataframe["crop"].nunique()),
            "avg_yield": float(cleaned_dataframe[TARGET_COLUMN].mean()),
        },
        "top_states": top_states,
        "top_crops": json.loads(top_crops.round(3).to_json(orient="records")),
        "yearly_trend": json.loads(yearly_trend.round(3).to_json(orient="records")),
    }
