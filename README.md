# 🚆 RailPulse — Indian Railways Delay Analytics & Prediction

RailPulse is a data-driven railway analytics platform that explores historical Indian Railways delay patterns and predicts destination arrival delays using machine learning.

It combines an interactive React dashboard, a FastAPI backend, PostgreSQL analytics, and an XGBoost-based prediction system.

> **Note:** RailPulse is a historical analytics and prediction project. It does not provide live train tracking or real-time railway updates.

---

## ✨ Features

### 1. Train Analysis
- Explore historical train performance.
- Analyze arrival delays and punctuality.
- View station-wise delay patterns.
- Examine delay distributions and journey statistics.

### 2. Multi-Train Comparison
- Compare multiple trains.
- Analyze differences in punctuality and average delays.
- Identify performance patterns across trains.

### 3. Delay Analytics
- Interactive charts and visualizations.
- Delay distribution analysis.
- Station-wise and time-based analytics.
- Historical delay heatmaps.

### 4. ML-Based Delay Prediction
- Predict destination arrival delay using origin departure delay and train information.
- XGBoost residual regression model.
- Historical train-level delay patterns incorporated into the prediction pipeline.
- Experimental prediction intervals and delay severity classification.

### 5. Prediction History
- Store predictions in PostgreSQL.
- View previous predictions.
- Filter and inspect prediction records.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Frontend | React.js, Vite |
| Styling | CSS |
| Visualizations | Plotly.js |
| Backend | Python, FastAPI |
| Database | PostgreSQL |
| Machine Learning | XGBoost, Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model Persistence | Joblib |
| API Server | Uvicorn |

---

## 🏗️ Architecture

```text
              USER
               |
               v
       REACT FRONTEND
          (Vite)
               |
          REST API
               |
               v
        FASTAPI BACKEND
          /         \
         /           \
        v             v
  PostgreSQL       ML MODEL
   Database       (XGBoost)
        |             |
        v             v
 Historical       Predicted
  Analytics       Destination
                   Delay
```

---

## 🤖 Machine Learning

RailPulse uses an XGBoost residual regression model to estimate destination arrival delay.

The prediction pipeline combines:
- Origin departure delay.
- Train number.
- Train category.
- Month.
- Weekday.
- Scheduled departure hour.
- Historical train-level baseline.

The model predicts destination delay in minutes.

### Model Evaluation

The final residual XGBoost model was evaluated on a chronological holdout test set.

| Metric | Test Result |
|---|---:|
| MAE | 20.61 minutes |
| RMSE | 43.52 minutes |
| R² Score | 0.51 |

**Interpretation:** The model achieved a test MAE of approximately 20.61 minutes. Performance varies across delay conditions, and predictions should be treated as estimates rather than guaranteed arrival times.

Prediction intervals are experimental and have not achieved the intended calibration consistently.

---

## 📊 Dataset

The project uses historical railway delay observations covering a 12-month period.

Dataset source: [Indian Railways Delays — Hugging Face](https://huggingface.co/datasets/pjay-in/indian-railways-delays)

### Dataset Scope
- 300 selected train numbers.
- Historical observations across approximately 12 months.
- Station-level journey observations.
- Journey-level features derived for machine learning.

### Important Data Limitations

- The dataset represents a selected sample of trains, not all Indian Railways services.
- The observations are historical and do not represent live train status.
- Station-level delays are cumulative and do not establish the cause of a delay.
- Missing arrival timestamps and upstream filtering affect the usable dataset.
- Model performance on this dataset does not guarantee performance on unseen real-world railway operations.

---

## ⚙️ Local Setup

### Prerequisites

- Python
- Node.js and npm
- PostgreSQL
- Git

### 1. Clone the repository

```bash
git clone https://github.com/abhijnyan-codes/RailPulse.git
cd RailPulse
```

### 2. Backend Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Database Configuration

Create a PostgreSQL database named:

```sql
CREATE DATABASE railpulse;
```

Set the database connection string.

Git Bash:

```bash
export DATABASE_URL="postgresql://postgres:YOUR_PASSWORD@localhost:5432/railpulse"
```

Replace `YOUR_PASSWORD` with your local PostgreSQL password.

**Important:** The database must also contain the project tables and analytics views, and the historical data must be loaded before the dashboard endpoints can return meaningful results.

Review the SQL scripts in the `sql/` directory before executing them. In particular, `sql/schema.sql` recreates the base schema and should not be run against an existing database without understanding its effects.

### 4. Start the Backend

From the project root:

```bash
python -m uvicorn backend.main:app --reload --port 8000
```

API documentation:

http://127.0.0.1:8000/docs

### 5. Frontend Setup

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open:

http://localhost:5173

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/trains` | Retrieve available trains |
| GET | `/api/stations` | Retrieve train stations |
| GET | `/api/kpis` | Retrieve dashboard KPIs |
| GET | `/api/chart` | Retrieve chart data |
| GET | `/api/histogram` | Retrieve delay distribution |
| GET | `/api/heatmap` | Retrieve delay heatmap data |
| POST | `/api/predict` | Predict destination delay |
| GET | `/api/prediction-history` | Retrieve saved predictions |

Interactive API documentation is available at `/docs`.

---

## 📁 Project Structure

```text
RailPulse/
│
├── app/                    # Legacy Streamlit application
│
├── backend/
│   ├── main.py             # FastAPI application
│   ├── routes/             # API routes
│   ├── schemas/            # Request/response schemas
│   └── services/           # Prediction services
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── Explorer.jsx
│   │   ├── Heatmap.jsx
│   │   ├── Prediction.jsx
│   │   └── PredictionHistory.jsx
│   └── package.json
│
├── ml/
│   ├── experiments/        # Model experiments
│   ├── models/             # Final trained model
│   └── prepare_dataset.py
│
├── sql/                    # SQL scripts
│
├── src/
│   ├── analytics/
│   ├── data_processing/
│   ├── database/
│   └── ui/
│
├── requirements.txt
└── README.md
```

---

## 🚀 Future Improvements

- Live railway data integration.
- Improved prediction accuracy and interval calibration.
- More extensive train coverage.
- Additional model evaluation across train categories.
- Cloud deployment and monitoring.
- Improved handling of missing and irregular railway observations.

---

## 👨‍💻 Author

**Abhijnyan Saikia**

Computer Science & Engineering  
National Institute of Technology Silchar

GitHub: [@abhijnyan-codes](https://github.com/abhijnyan-codes)

---

## 📄 License

License information will be added separately.