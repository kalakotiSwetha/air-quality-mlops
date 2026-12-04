# Air Quality PM2.5 Prediction (End-to-End MLOps Pipeline)

An end-to-end Machine Learning and MLOps web application that predicts **PM2.5 air pollution levels** using historical Indian air quality monitoring data. Built with **Scikit-Learn**, **Optuna**, **MLflow**, **Docker**, and **Streamlit**.

**Live Demo:** [https://streamlit.app](https://streamlit.app)

## Key Features
* **End-to-End ML Pipeline:** Automated preprocessing, feature engineering, baseline benchmarking, and hyperparameter tuning with **Optuna**.
* **Experiment Tracking:** Model parameters, metrics (RMSE, MAE, R²), and serialized model artifacts tracked via **MLflow** (`mlruns/` & `mlflow.db`).
* **Interactive Web App:** Real-time PM2.5 inference UI built with **Streamlit**, supporting location, pollutant measurements (RSPM, SO₂, NO₂, SPM), and temporal inputs.
  Containerized Deployment: Ready for reproducible deployment with `Dockerfile` and deployed continuously via **Streamlit Community Cloud**

## Project Structure

text
air-quality-mlops/
├── app/
│   └── streamlit app.py          # Interactive Streamlit prediction dashboard
├── data/
│   └── data.csv                  # Raw air quality dataset
├── mlruns/                       # MLflow experiment runs & logged model artifacts
├── models/
│   ├── final_pm25_model.pkl      # Tuned Random Forest Regressor model
│   ├── final_pm25_pipeline.pkl   # Full inference pipeline
│   └── preprocessor.pkl          # Fitted feature preprocessor
├── notebooks/                    # Exploratory data analysis & prototyping
├── reports/                      # Evaluation plots, model comparisons & prediction logs
├── src/
│   └── indian_air_pollution_complete_pipeline.py
├── train_with_mlflow.py          # Model training & MLflow logging script
├── check_mlflow.py               # Utility script to inspect MLflow runs
├── Dockerfile                    # Docker image configuration
├── requirements.txt              # Python dependencies
└── README.md

## Run Locally

1. **Clone the repository:**
   bash
   git clone https://github.com
   cd air-quality-mlops
   

2. **Create and activate a virtual environment:**
   bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   

3. **Install dependencies:**
    bash
   pip install -r requirements.txt
   

4. **Launch the Streamlit app:**
    bash
   streamlit run "app/streamlit app.py"
   

5. *(Optional)* **View MLflow tracking UI:**
   bash
   mlflow ui
  
## Tech Stack
* **Modeling & Tuning:** Python, Scikit-Learn (Random Forest Regressor), Optuna, Pandas, NumPy
* **MLOps & Tracking:** MLflow, Skops, Joblib
* **Frontend & Deployment:** Streamlit, Streamlit Community Cloud, Docker
