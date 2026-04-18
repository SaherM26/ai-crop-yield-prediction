# Crop Yield Prediction

This project is a full-stack crop yield prediction platform built with Python, Flask, React, and Scikit-Learn. It forecasts agricultural yield using weather, soil, crop, and regional attributes through an interactive analytics dashboard and prediction API.

## Project Abstract

Crop yield prediction helps estimate agricultural productivity using environmental and soil-related factors. This platform predicts crop yield from features such as rainfall, temperature, humidity, soil type, soil pH, nutrient values, crop type, and regional context. The workflow includes data cleaning, preprocessing, model training, API serving, interactive visualization, and prediction error evaluation. A Gradient Boosting Regressor is used because it performs well on structured tabular data and can model non-linear relationships between agricultural factors and crop yield.

## Features

- Loads India-focused agricultural weather and soil data
- Cleans missing values and duplicate rows
- Encodes categorical features
- Trains a `GradientBoostingRegressor`
- Evaluates error using MAE, RMSE, and R2 score
- Exposes predictions through a Flask API
- Includes a React dashboard with charts, KPI cards, a geographic state view, and CSV upload prediction
- Saves the trained pipeline for reuse

## Project Structure

```text
Crop Yield Prediction/
|-- api/
|   `-- app.py
|-- data/
|   `-- raw/
|       |-- crop_yield_data.csv
|       `-- crop_yield_india_weather_soil.csv
|-- frontend/
|   |-- src/
|   |   |-- App.jsx
|   |   |-- main.jsx
|   |   `-- styles.css
|   |-- index.html
|   `-- package.json
|-- models/
|-- outputs/
|-- src/
|   |-- data_preprocessing.py
|   |-- model_service.py
|   `-- train_model.py
|-- requirements.txt
`-- README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python src/train_model.py
```

## Run the API

```bash
python api/app.py
```

## Run the React Dashboard

```bash
cd frontend
npm install
npm run dev
```

## Run the Notebook

Open `Crop_Yield_Prediction.ipynb` in Jupyter Notebook or VS Code and run the cells from top to bottom.

## Expected Output

The training pipeline saves:

- `models/gradient_boosting_pipeline.joblib`
- `outputs/evaluation_metrics.txt`
- `outputs/evaluation_metrics.json`
- `outputs/predictions.csv`
- `outputs/state_summary.json`

The notebook workflow also saves:

- `outputs/notebook_metrics.csv`
- `outputs/notebook_predictions.csv`

## Dataset Columns

The source dataset includes:

- `crop`
- `region`
- `soil_type`
- `rainfall_mm`
- `temperature_c`
- `humidity_percent`
- `soil_ph`
- `nitrogen`
- `phosphorus`
- `potassium`
- `production_tons`
- `area_hectare`
- `yield_ton_per_hectare`

## Notes

- Use `data/raw/crop_yield_india_weather_soil.csv` as the primary dataset for the application.
- Keep the target column as `yield_ton_per_hectare`.
- Start Flask before opening the React dashboard.
- The dashboard expects the backend at `http://localhost:5000`.
- Use the dashboard, notebook, and API outputs as demo assets, documentation, or portfolio screenshots.
