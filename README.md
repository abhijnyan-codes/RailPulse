# 🚆 RailPulse — Indian Railways Delay Analytics & Prediction

RailPulse is a data-driven railway analytics platform that explores historical Indian Railways delay patterns and predicts destination arrival delays using machine learning.

It combines an interactive React frontend for individual train analysis, multi-train comparison, and delay prediction, a FastAPI backend, PostgreSQL analytics, and an XGBoost-based prediction system.

> **Note:** RailPulse is a historical analytics and prediction project. It does not provide live train tracking or real-time railway updates.

---

## ✨ Features

### 1. Individual Train Analysis
- Explore historical train performance.
- Analyze arrival delays and punctuality.
- View station-wise delay patterns.
- Examine delay distributions and journey statistics.
- Explore historical performance through interactive visualizations.

### 2. Multi-Train Comparison
- Compare multiple trains.
- Analyze differences in punctuality and average delays.
- Identify performance patterns across trains.
- Compare historical railway performance using interactive charts.

### 3. ML-Based Delay Prediction
- Predict destination arrival delay using origin departure delay and train information.
- XGBoost residual regression model.
- Historical train-level delay patterns incorporated into the prediction pipeline.
- Experimental prediction intervals.
- Delay severity classification.
- Prediction history stored in PostgreSQL.

---

## 📸 Application Screenshots

### Individual Train Analysis

![Individual Train Analysis](screenshots/train-analysis.png)

### Multi-Train Comparison

![Multi-Train Comparison](screenshots/comparison.png)

### Delay Prediction

![Delay Prediction](screenshots/prediction.png)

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

## 🏗️ System Architecture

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
         PostgreSQL        ML MODEL
          Database        (XGBoost)
               |              |
               v              v
       Historical Analytics  Predicted
                              Destination
                                Delay
```

### Application Workflow

1. The user selects a train and provides journey information.
2. The React frontend sends a request to the FastAPI backend.
3. The backend retrieves the required information and processes the prediction request.
4. The trained XGBoost model estimates destination arrival delay.
5. The prediction result is returned to the frontend.
6. Prediction records are stored in PostgreSQL for future reference.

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

**Interpretation:** The model achieved a test Mean Absolute Error of approximately 20.61 minutes. Its performance varies across delay conditions, and predictions should be treated as estimates rather than guaranteed arrival times.

### Prediction Intervals

RailPulse also provides experimental prediction intervals to represent uncertainty around estimated arrival delays.

These intervals have not consistently achieved their intended calibration, so they should not be interpreted as guaranteed confidence bounds.

---

## 📊 Dataset

The project uses historical railway delay observations covering approximately 12 months.

**Dataset source:** [Indian Railways Delays — Hugging Face](https://huggingface.co/datasets/pjay-in/indian-railways-delays)

### Dataset Scope

- 300 selected train numbers.
- Historical observations across approximately 12 months.
- Station-level journey observations.
- Journey-level features derived for machine learning.
- Chronological training, validation, and test partitions.

### Important Data Limitations

- The dataset represents a selected sample of trains, not all Indian Railways services.
- The observations are historical and do not represent live train status.
- Station-level delays are cumulative and do not establish the cause of a delay.
- Missing arrival timestamps and upstream filtering affect the usable dataset.
- Model performance on this dataset does not guarantee performance on unseen real-world railway operations.
- Prediction results depend on the quality and coverage of historical data.

---

## ⚙️ Local Setup

### Prerequisites

Make sure you have installed:

- Python
- Node.js and npm
- PostgreSQL
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/abhijnyan-codes/RailPulse.git

cd RailPulse
```

### 2. Backend Setup

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### 3. Database Configuration

Create a PostgreSQL database named `railpulse`:

```sql
CREATE DATABASE railpulse;
```

Configure the database connection string.

**Git Bash:**

```bash
export DATABASE_URL="postgresql://postgres:YOUR_PASSWORD@localhost:5432/railpulse"
```

Replace `YOUR_PASSWORD` with your local PostgreSQL password.

**Important:** The database must also contain the required tables, analytics views, and historical data before the analytics endpoints can return meaningful results.

The processed dataset and database contents are not included in this repository. You will need to obtain and process the source dataset and load the resulting data into PostgreSQL.

Review the SQL scripts in the `sql/` directory before executing them. In particular, `sql/schema.sql` recreates the base schema and should not be run against an existing database without understanding its effects.

### 4. Start the Backend

From the project root:

```bash
python -m uvicorn backend.main:app --reload --port 8000
```

The backend will run at:

http://127.0.0.1:8000

Interactive API documentation:

http://127.0.0.1:8000/docs

### 5. Frontend Setup

Open another terminal and navigate to the frontend directory:

```bash
cd frontend
```

Install frontend dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Open the application:

http://localhost:5173

---

## 🔌 API Endpoints

RailPulse provides REST API endpoints through FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/trains` | Retrieve available trains |
| GET | `/api/stations` | Retrieve train stations |
| GET | `/api/kpis` | Retrieve analytics KPIs |
| GET | `/api/chart` | Retrieve chart data |
| GET | `/api/histogram` | Retrieve delay distribution |
| GET | `/api/heatmap` | Retrieve heatmap data |
| POST | `/api/predict` | Predict destination arrival delay |
| GET | `/api/prediction-history` | Retrieve saved predictions |

Interactive API documentation is available at:

http://127.0.0.1:8000/docs

---

## 📁 Project Structure

```text
RailPulse/
│
├── app/                       # Legacy Streamlit application
│
├── backend/
│   ├── main.py                # FastAPI application
│   ├── routes/
│   │   └── prediction.py      # Prediction API routes
│   ├── schemas/
│   │   └── prediction.py      # Request and response schemas
│   └── services/
│       └── prediction_service.py
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── Explorer.jsx
│   │   ├── Heatmap.jsx
│   │   ├── Prediction.jsx
│   │   ├── PredictionHistory.jsx
│   │   ├── Views.jsx
│   │   ├── api.js
│   │   └── styles.css
│   ├── package.json
│   └── vite.config.js
│
├── ml/
│   ├── experiments/           # Model experiments
│   ├── models/                # Final trained model
│   ├── prepare_dataset.py
│   ├── benchmark_validation.py
│   └── final_test_evaluation.py
│
├── screenshots/               # Application screenshots
│
├── sql/                        # Database and analytics SQL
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

- Integration with live railway data sources.
- Improved prediction accuracy and interval calibration.
- Expanded coverage of Indian Railways trains.
- Additional model evaluation across train categories.
- Cloud deployment and monitoring.
- Improved handling of missing and irregular railway observations.
- Further optimization of prediction performance.

---

## 👨‍💻 Author

**Abhijnyan Saikia**

Computer Science & Engineering  
National Institute of Technology Silchar

GitHub: [@abhijnyan-codes](https://github.com/abhijnyan-codes)

Project Repository: [RailPulse](https://github.com/abhijnyan-codes/RailPulse)

---

## 📄 License

License information will be added separately.