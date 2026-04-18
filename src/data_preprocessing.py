from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype


TARGET_COLUMN = "yield_ton_per_hectare"
DEFAULT_FEATURE_COLUMNS = [
    "state",
    "district",
    "season",
    "crop",
    "soil_type",
    "year",
    "rainfall_mm",
    "temperature_c",
    "humidity_percent",
    "soil_ph",
    "nitrogen",
    "phosphorus",
    "potassium",
    "area_hectare",
    "production_tons",
    "latitude",
    "longitude",
]


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the source CSV into a DataFrame."""
    return pd.read_csv(csv_path)


def clean_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Apply basic cleaning expected in the project brief."""
    df = dataframe.copy()
    df = df.drop_duplicates().reset_index(drop=True)

    for column in df.columns:
        if is_numeric_dtype(df[column]):
            df[column] = df[column].fillna(df[column].median())
        else:
            mode = df[column].mode(dropna=True)
            if not mode.empty:
                df[column] = df[column].fillna(mode.iloc[0])

    return df


def split_features_and_target(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return model features and regression target."""
    if TARGET_COLUMN not in dataframe.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    feature_columns = [column for column in DEFAULT_FEATURE_COLUMNS if column in dataframe.columns]
    features = dataframe[feature_columns].copy()
    target = dataframe[TARGET_COLUMN]
    return features, target
