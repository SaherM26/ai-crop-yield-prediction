import { useEffect, useMemo, useState } from "react";
import Papa from "papaparse";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const API_BASE = "http://localhost:5000/api";

const initialForm = {
  state: "Maharashtra",
  district: "Pune",
  season: "Kharif",
  crop: "Soybean",
  soil_type: "Black",
  year: 2024,
  rainfall_mm: 780,
  temperature_c: 28,
  humidity_percent: 68,
  soil_ph: 6.8,
  nitrogen: 74,
  phosphorus: 30,
  potassium: 31,
  area_hectare: 100,
  production_tons: 315,
  latitude: 18.5204,
  longitude: 73.8567,
};

function IndiaYieldMap({ states }) {
  const points = useMemo(() => {
    if (!states?.length) {
      return [];
    }

    const minLat = 8;
    const maxLat = 34;
    const minLon = 68;
    const maxLon = 90;

    return states.map((state) => ({
      ...state,
      x: ((state.longitude - minLon) / (maxLon - minLon)) * 320 + 20,
      y: 320 - ((state.latitude - minLat) / (maxLat - minLat)) * 260,
      radius: Math.max(6, Math.min(18, state.avg_yield * 2.2)),
    }));
  }, [states]);

  return (
    <div className="map-card">
      <div className="section-heading">
        <h3>India Yield Map</h3>
        <span>Maharashtra-friendly state view</span>
      </div>
      <svg viewBox="0 0 360 320" className="india-map">
        <path
          d="M115 34 L172 22 L223 49 L246 85 L271 110 L260 148 L281 182 L252 230 L221 265 L184 292 L142 286 L121 255 L88 236 L70 210 L61 175 L78 150 L98 132 L93 102 L110 74 Z"
          className="india-outline"
        />
        {points.map((point) => (
          <g key={point.state}>
            <circle cx={point.x} cy={point.y} r={point.radius} className="state-dot" />
            <text x={point.x + 10} y={point.y - 10} className="state-label">
              {point.state}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}

export default function App() {
  const [dashboard, setDashboard] = useState(null);
  const [manualForm, setManualForm] = useState(initialForm);
  const [manualPrediction, setManualPrediction] = useState(null);
  const [csvRows, setCsvRows] = useState([]);
  const [csvPrediction, setCsvPrediction] = useState([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const loadDashboard = async () => {
      try {
        const response = await fetch(`${API_BASE}/dashboard`);
        const data = await response.json();
        setDashboard(data);
      } catch (fetchError) {
        setError("Unable to connect to the Flask API. Start the backend on port 5000.");
      } finally {
        setLoading(false);
      }
    };

    loadDashboard();
  }, []);

  const stateMapData = useMemo(
    () =>
      dashboard?.top_states?.map((item) => ({
        ...item,
        yieldIndex: Number(item.avg_yield.toFixed(2)),
      })) ?? [],
    [dashboard]
  );

  const handleManualChange = (event) => {
    const { name, value } = event.target;
    setManualForm((current) => ({
      ...current,
      [name]: [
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
      ].includes(name)
        ? Number(value)
        : value,
    }));
  };

  const runManualPrediction = async () => {
    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(manualForm),
      });
      const data = await response.json();
      setManualPrediction(data.predictions?.[0] ?? null);
    } catch (fetchError) {
      setError("Prediction request failed.");
    }
  };

  const handleCsvUpload = (event) => {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }

    Papa.parse(file, {
      header: true,
      skipEmptyLines: true,
      complete: (results) => {
        setCsvRows(results.data);
      },
    });
  };

  const runCsvPrediction = async () => {
    if (!csvRows.length) {
      setError("Upload a CSV before running batch prediction.");
      return;
    }

    try {
      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(csvRows),
      });
      const data = await response.json();
      setCsvPrediction(data.predictions ?? []);
    } catch (fetchError) {
      setError("CSV prediction request failed.");
    }
  };

  if (loading) {
    return <div className="page-shell">Loading dashboard...</div>;
  }

  return (
    <div className="page-shell">
      <header className="hero">
        <div>
          <p className="eyebrow">AI-Powered Agriculture Analytics</p>
          <h1>Crop Yield Prediction Dashboard</h1>
          <p className="subtitle">
            A full-stack analytics platform for crop yield forecasting with API-backed predictions,
            state-level insights, and CSV batch scoring workflows.
          </p>
        </div>
        <div className="hero-metrics">
          <div className="metric-card accent">
            <span>R2 Score</span>
            <strong>{dashboard?.metrics?.r2_score?.toFixed(3) ?? "0.000"}</strong>
          </div>
          <div className="metric-card">
            <span>Records</span>
            <strong>{dashboard?.kpis?.records ?? 0}</strong>
          </div>
          <div className="metric-card">
            <span>States</span>
            <strong>{dashboard?.kpis?.states ?? 0}</strong>
          </div>
          <div className="metric-card">
            <span>Avg Yield</span>
            <strong>{dashboard?.kpis?.avg_yield?.toFixed(2) ?? "0.00"}</strong>
          </div>
        </div>
      </header>

      {error ? <div className="error-banner">{error}</div> : null}

      <section className="dashboard-grid">
        <article className="panel">
          <div className="section-heading">
            <h3>Top Performing States</h3>
            <span>Average yield by state</span>
          </div>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={dashboard?.top_states ?? []}>
              <CartesianGrid strokeDasharray="3 3" stroke="#d9ead7" />
              <XAxis dataKey="state" tick={{ fontSize: 12 }} />
              <YAxis />
              <Tooltip />
              <Bar dataKey="avg_yield" fill="#2f7a3e" radius={[8, 8, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </article>

        <article className="panel">
          <div className="section-heading">
            <h3>Yearly Yield Trend</h3>
            <span>Historical trend from the training data</span>
          </div>
          <ResponsiveContainer width="100%" height={280}>
            <LineChart data={dashboard?.yearly_trend ?? []}>
              <CartesianGrid strokeDasharray="3 3" stroke="#d9ead7" />
              <XAxis dataKey="year" />
              <YAxis />
              <Tooltip />
              <Line type="monotone" dataKey="avg_yield" stroke="#dd7a24" strokeWidth={3} />
            </LineChart>
          </ResponsiveContainer>
        </article>

        <IndiaYieldMap states={stateMapData} />

        <article className="panel">
          <div className="section-heading">
            <h3>Top Crops</h3>
            <span>Which crops have stronger modeled yield</span>
          </div>
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={dashboard?.top_crops ?? []} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" stroke="#d9ead7" />
              <XAxis type="number" />
              <YAxis dataKey="crop" type="category" width={100} tick={{ fontSize: 12 }} />
              <Tooltip />
              <Bar dataKey="avg_yield" fill="#88b04b" radius={[0, 8, 8, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </article>
      </section>

      <section className="workspace-grid">
        <article className="panel">
          <div className="section-heading">
            <h3>Manual Prediction</h3>
            <span>Enter farming conditions and estimate yield</span>
          </div>
          <div className="form-grid">
            {Object.entries(manualForm).map(([key, value]) => (
              <label key={key} className="input-group">
                <span>{key.replaceAll("_", " ")}</span>
                <input name={key} value={value} onChange={handleManualChange} />
              </label>
            ))}
          </div>
          <button className="action-button" onClick={runManualPrediction}>
            Predict Yield
          </button>
          {manualPrediction ? (
            <div className="result-card">
              <span>Predicted Yield</span>
              <strong>{manualPrediction.predicted_yield_ton_per_hectare.toFixed(2)} ton/hectare</strong>
            </div>
          ) : null}
        </article>

        <article className="panel">
          <div className="section-heading">
            <h3>CSV Upload Prediction</h3>
            <span>Upload a file of farm records and score them in batch</span>
          </div>
          <input type="file" accept=".csv" onChange={handleCsvUpload} />
          <button className="action-button secondary" onClick={runCsvPrediction}>
            Predict Uploaded CSV
          </button>
          <p className="helper-text">{csvRows.length} rows ready for batch prediction.</p>
          <div className="table-shell">
            <table>
              <thead>
                <tr>
                  <th>State</th>
                  <th>Crop</th>
                  <th>Predicted Yield</th>
                </tr>
              </thead>
              <tbody>
                {csvPrediction.slice(0, 8).map((row, index) => (
                  <tr key={`${row.state}-${row.crop}-${index}`}>
                    <td>{row.state}</td>
                    <td>{row.crop}</td>
                    <td>{row.predicted_yield_ton_per_hectare.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </article>
      </section>

      <section className="panel">
        <div className="section-heading">
          <h3>Prediction Accuracy Lens</h3>
          <span>Compare error metrics from the trained Gradient Boosting model</span>
        </div>
        <ResponsiveContainer width="100%" height={260}>
          <ScatterChart margin={{ top: 20, right: 30, bottom: 20, left: 10 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#d9ead7" />
            <XAxis type="number" dataKey="index" name="Metric Index" />
            <YAxis type="number" dataKey="value" name="Metric Value" />
            <Tooltip cursor={{ strokeDasharray: "3 3" }} />
            <Scatter
              data={[
                { index: 1, label: "MAE", value: dashboard?.metrics?.mae ?? 0 },
                { index: 2, label: "RMSE", value: dashboard?.metrics?.rmse ?? 0 },
                { index: 3, label: "R2", value: dashboard?.metrics?.r2_score ?? 0 },
              ]}
              fill="#d86018"
            />
          </ScatterChart>
        </ResponsiveContainer>
      </section>
    </div>
  );
}
