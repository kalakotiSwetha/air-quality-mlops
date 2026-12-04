from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# PROJECT PATHS

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "final_pm25_model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "models" / "preprocessor.pkl"
REFERENCE_PATH = BASE_DIR / "data" / "data.csv"
LOG_PATH = BASE_DIR / "reports" / "production_logs.csv"

MLFLOW_DB = BASE_DIR / "mlflow.db"

MLFLOW_EXPERIMENT_NAME = "Indian_Air_Pollution_PM25"

LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "state",
    "location",
    "agency",
    "type",
    "so2",
    "no2",
    "rspm",
    "spm",
    "year",
    "month",
    "day",
]

# Internal feature names are kept for model compatibility.
# Only generic names are displayed in the user interface.
MEASUREMENT_NAMES = {
    "so2": "Sulphur Dioxide (SO2)",
    "no2": "Nitrogen Dioxide (NO2)",
    "rspm": "Respirable Suspended Particulate Matter (RSPM)",
}

st.set_page_config(
    page_title="Air Pollution MLOps Platform",
    page_icon="🌍",
    layout="wide",
)

# --------------------------------------------------

# CUSTOM DESIGN - PROFESSIONAL DASHBOARD
# --------------------------------------------------

st.markdown(
    """
    <style>

    /* Overall page */
    .stApp {
        background: #f4f7fb;
        color: #172033;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    /* Main title */
    .main-title {
        color: #12304a !important;
        font-size: 2.15rem !important;
        line-height: 1.2;
        font-weight: 800 !important;
        letter-spacing: -0.5px;
        margin-bottom: 0.35rem;
    }

    .intro-text {
        color: #526477 !important;
        font-size: 1.02rem !important;
        font-weight: 500 !important;
        margin-top: 0.25rem;
        margin-bottom: 1.4rem;
    }

    /* Section headers */
    .section-title {
        background: #e8f1f8;
        border-left: 4px solid #168c91;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 1.15rem 0 0.85rem 0;
        color: #12304a !important;
        font-size: 1.08rem;
        font-weight: 750 !important;
    }

    /* Information note */
    .info-text {
        background: #fff8e8;
        border: 1px solid #f1d9a8;
        border-left: 4px solid #d69a2d;
        border-radius: 7px;
        padding: 0.75rem 0.9rem;
        color: #624b20 !important;
        font-size: 0.9rem;
        font-weight: 500 !important;
        margin: 0.65rem 0 1rem 0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #132b40;
        border-right: 1px solid #203e55;
    }

    [data-testid="stSidebar"] * {
        color: #f4f8fb !important;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #ffffff !important;
        font-weight: 750 !important;
    }

    [data-testid="stSidebar"] [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }

    [data-testid="stSidebar"] [data-testid="stMetricLabel"] {
        color: #d3e0e9 !important;
    }

    /* Main headings */
    h1, h2, h3, h4 {
        color: #173650 !important;
        font-weight: 750 !important;
        letter-spacing: -0.2px;
    }

    h2 {
        font-size: 1.45rem !important;
    }

    h3 {
        font-size: 1.15rem !important;
    }

    /* Body text */
    .stApp p,
    .stApp label,
    .stApp [data-testid="stCaptionContainer"] {
        color: #334155;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dce5ee;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        box-shadow: 0 2px 7px rgba(20, 45, 70, 0.045);
    }

    [data-testid="stMetricLabel"] {
        color: #526477 !important;
        font-size: 0.86rem !important;
        font-weight: 650 !important;
    }

    [data-testid="stMetricValue"] {
        color: #123b59 !important;
        font-size: 1.75rem !important;
        font-weight: 800 !important;
    }

    [data-testid="stMetricDelta"] {
        font-weight: 600 !important;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: #526477 !important;
        font-weight: 650 !important;
        padding-top: 0.75rem;
        padding-bottom: 0.75rem;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #087f83 !important;
        border-bottom-color: #087f83 !important;
    }

    /* Input labels */
    .stTextInput label,
    .stNumberInput label,
    .stSelectbox label,
    .stDateInput label,
    .stTextArea label,
    .stMultiSelect label,
    .stRadio label,
    .stCheckbox label {
        color: #18354d !important;
        font-size: 0.96rem !important;
        font-weight: 650 !important;
    }

    /* Input fields */
    .stTextInput input,
    .stNumberInput input,
    .stDateInput input,
    .stTextArea textarea,
    .stSelectbox div[data-baseweb="select"] > div,
    .stMultiSelect div[data-baseweb="select"] > div {
        background: #eaf2f8 !important;
        color: #142b3d !important;
        -webkit-text-fill-color: #142b3d !important;
        border: 1px solid #b8cbd9 !important;
        border-radius: 8px !important;
        min-height: 2.65rem;
        font-size: 0.98rem !important;
        font-weight: 550 !important;
    }

    .stTextInput input::placeholder,
    .stNumberInput input::placeholder,
    .stDateInput input::placeholder,
    .stTextArea textarea::placeholder {
        color: #62788a !important;
        -webkit-text-fill-color: #62788a !important;
        opacity: 1 !important;
    }

    .stSelectbox div[data-baseweb="select"] *,
    .stMultiSelect div[data-baseweb="select"] * {
        color: #142b3d !important;
        -webkit-text-fill-color: #142b3d !important;
    }

    /* Dropdown choices */
    div[data-baseweb="popover"] li,
    div[data-baseweb="menu"] li {
        color: #142b3d !important;
        background: #ffffff !important;
        font-size: 0.95rem !important;
    }

    /* Number input controls */
    .stNumberInput button {
        background: #dce9f2 !important;
        color: #18354d !important;
        border-color: #b8cbd9 !important;
    }

    /* Input focus */
    .stTextInput input:focus,
    .stNumberInput input:focus,
    .stDateInput input:focus,
    .stTextArea textarea:focus {
        border: 1px solid #087f83 !important;
        box-shadow: 0 0 0 2px rgba(8, 127, 131, 0.15) !important;
    }

    /* Buttons */
    .stButton > button {
        background: #087f83;
        color: #ffffff !important;
        border: 1px solid #087f83;
        border-radius: 8px;
        padding: 0.55rem 1rem;
        font-weight: 700 !important;
        transition: background 0.15s ease;
    }

    .stButton > button:hover {
        background: #06696d;
        border-color: #06696d;
        color: #ffffff !important;
    }

    .stButton > button p {
        color: #ffffff !important;
        font-weight: 700 !important;
    }

    /* Prediction result */
    .result-card {
        background: linear-gradient(115deg, #e7f4f5, #edf4fb);
        border: 1px solid #b8d9dc;
        border-left: 5px solid #087f83;
        border-radius: 12px;
        padding: 1.4rem 1.2rem;
        margin-top: 1rem;
        text-align: center;
        color: #12304a !important;
        box-shadow: 0 3px 10px rgba(20, 45, 70, 0.05);
    }

    .result-card h1 {
        color: #087f83 !important;
        font-size: 2.7rem !important;
        font-weight: 850 !important;
        margin: 0.35rem 0;
    }

    .result-card h2 {
        color: #12304a !important;
        font-size: 1.15rem !important;
        font-weight: 750 !important;
    }

    .result-card p {
        color: #526477 !important;
        font-weight: 550 !important;
    }

    /* Dataframes */
    [data-testid="stDataFrame"] {
        border: 1px solid #dce5ee;
        border-radius: 8px;
        overflow: hidden;
    }

    /* Expanders */
    [data-testid="stExpander"] {
        background: #ffffff;
        border: 1px solid #dce5ee;
        border-radius: 8px;
    }

    [data-testid="stExpander"] summary {
        color: #173650 !important;
        font-weight: 650 !important;
    }

    /* Alerts */
    [data-testid="stAlert"] {
        border-radius: 8px;
    }

    /* Dividers */
    hr {
        border-color: #dce5ee !important;
    }

    /* ======================================
       MLflow RUN INFORMATION - LIGHT DESIGN
       ====================================== */

    .mlflow-info-card {
        background: #f8fafc;
        border: 1px solid #dce5ee;
        border-radius: 9px;
        padding: 14px 18px;
        margin: 12px 0 16px 0;
        color: #526477 !important;
        font-size: 0.91rem;
        font-weight: 450;
        line-height: 1.65;
        box-shadow: 0 1px 4px rgba(20, 45, 70, 0.025);
    }

    .mlflow-info-card strong {
        color: #18354d !important;
        font-weight: 650;
    }

    .mlflow-info-card .info-heading {
        color: #18354d !important;
        font-size: 0.96rem;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .mlflow-info-card code {
        background: #edf2f7;
        color: #36536b !important;
        padding: 2px 6px;
        border-radius: 4px;
    }

    /* MLflow run IDs / code display */
    .mlflow-info-card p {
        color: #526477 !important;
    }

    /* Footer */
    .dashboard-footer {
        color: #718096 !important;
        text-align: center;
        font-size: 0.82rem;
        line-height: 1.6;
        padding: 0.75rem 0;
    }

    /* Live Monitoring metric: light card with readable text */
    [data-testid="stSidebar"] [data-testid="stMetric"] {
        background: #F3F5F7 !important;
        border: 1px solid #E0E5EA !important;
        border-radius: 11px !important;
        padding: 15px 17px !important;
        box-shadow: none !important;
    }

    [data-testid="stSidebar"] [data-testid="stMetricLabel"],
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] * {
        color: #596779 !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
    }

    [data-testid="stSidebar"] [data-testid="stMetricValue"],
    [data-testid="stSidebar"] [data-testid="stMetricValue"] * {
        color: #18354D !important;
        font-size: 2rem !important;
        font-weight: 800 !important;
    }

    /* Production model status: soft green, high contrast */
    .production-status {
        background: #EFF7F1;
        border: 1px solid #D4E8D9;
        border-left: 4px solid #68A77A;
        border-radius: 8px;
        padding: 13px 17px;
        margin: 12px 0 16px 0;
        color: #365B40 !important;
        font-size: 0.94rem;
        font-weight: 550;
        line-height: 1.5;
    }

    .production-status strong {
        color: #285638 !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# LOAD MODEL AND PREPROCESSOR
# --------------------------------------------------


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessor file not found: {PREPROCESSOR_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    return model, preprocessor


try:
    model, preprocessor = load_model()
    model_error = None
except Exception as error:
    model = None
    preprocessor = None
    model_error = str(error)

# --------------------------------------------------
# PRODUCTION PREDICTION LOGGING
# --------------------------------------------------


def log_prediction(input_data, prediction):
    log_data = input_data.copy()
    log_data["predicted_pm25"] = float(prediction)
    log_data["prediction_time"] = datetime.now().isoformat()

    if LOG_PATH.exists():
        old_logs = pd.read_csv(LOG_PATH)
        log_data = pd.concat([old_logs, log_data], ignore_index=True)

    log_data.to_csv(LOG_PATH, index=False)


def load_logs():
    if LOG_PATH.exists():
        try:
            return pd.read_csv(LOG_PATH)
        except Exception:
            return pd.DataFrame()

    return pd.DataFrame()


# --------------------------------------------------
# MLFLOW EXPERIMENT TRACKING
# --------------------------------------------------


def find_rmse(metrics):
    """Return the first available RMSE metric, regardless of naming style."""
    preferred_names = [
        "test_rmse",
        "rmse",
        "RMSE",
    ]

    for name in preferred_names:
        if name in metrics:
            return float(metrics[name])

    for name, value in metrics.items():
        normalized_name = name.lower().replace("_", "")
        if normalized_name.endswith("rmse"):
            return float(value)

    return None


def get_run_model_name(run):
    """
    Get the model label from MLflow metadata.
    Prefer explicit model_name, then the MLflow run name.
    """
    params = run.data.params
    tags = run.data.tags

    model_name = params.get("model_name")

    if not model_name:
        model_name = tags.get("mlflow.runName")

    if not model_name:
        model_name = run.info.run_name

    if not model_name:
        model_name = params.get("model_type")

    if not model_name:
        model_name = "Unnamed MLflow Run"

    return str(model_name).replace("_", " ").strip()


@st.cache_data(ttl=30, show_spinner=False)
def load_mlflow_runs():
    """
    Read experiment runs from the project's SQLite MLflow database.

    These are experiment runs, not registered model versions.
    Therefore Version is shown as '—' until a model is registered.
    """
    columns = ["Model Name", "Version", "Status", "RMSE", "Run ID"]

    if not MLFLOW_DB.exists():
        return pd.DataFrame(columns=columns), (
            f"MLflow database was not found: {MLFLOW_DB}"
        )

    try:
        from mlflow.tracking import MlflowClient

        tracking_uri = f"sqlite:///{MLFLOW_DB.as_posix()}"
        client = MlflowClient(tracking_uri=tracking_uri)

        experiment = client.get_experiment_by_name(
            MLFLOW_EXPERIMENT_NAME
        )

        if experiment is None:
            return pd.DataFrame(columns=columns), (
                f"Experiment '{MLFLOW_EXPERIMENT_NAME}' was not found."
            )

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            max_results=1000,
            order_by=["attributes.start_time DESC"],
        )

        records = []

        for run in runs:
            metrics = run.data.metrics

            records.append(
                {
                    "Model Name": get_run_model_name(run),
                    "Version": "—",
                    "Status": run.info.status,
                    "RMSE": find_rmse(metrics),
                    "Run ID": run.info.run_id,
                }
            )

        if not records:
            return pd.DataFrame(columns=columns), None

        result = pd.DataFrame(records, columns=columns)

        # Sort successful runs by RMSE, best (lowest) first.
        # Runs without RMSE remain at the bottom.
        result["_sort_rmse"] = pd.to_numeric(
            result["RMSE"], errors="coerce"
        )
        result = result.sort_values(
            by=["Status", "_sort_rmse"],
            ascending=[True, True],
            na_position="last",
        ).drop(columns=["_sort_rmse"])

        # Put FINISHED runs first, then other statuses.
        result["_status_order"] = result["Status"].map(
            {"FINISHED": 0, "FAILED": 1}
        ).fillna(2)
        result = result.sort_values(
            by=["_status_order", "RMSE"],
            ascending=[True, True],
            na_position="last",
        ).drop(columns=["_status_order"])

        return result.reset_index(drop=True), None

    except Exception as error:
        return pd.DataFrame(columns=columns), str(error)


# --------------------------------------------------
# DATA DRIFT ANALYSIS
# --------------------------------------------------


def analyze_drift(reference_data, production_data):
    from scipy.stats import ks_2samp

    results = []

    numeric_features = [
        "so2",
        "no2",
        "rspm",
        "year",
        "month",
        "day",
    ]

    # Check whether production data is sufficient
    if production_data.empty or len(production_data) < 10:
        return pd.DataFrame([{
            "Feature": "Overall",
            "KS Statistic": None,
            "P-value": None,
            "Status": "INSUFFICIENT DATA"
        }])

    for feature in numeric_features:

        if feature not in reference_data.columns:
            continue

        if feature not in production_data.columns:
            continue

        reference_values = pd.to_numeric(
            reference_data[feature], errors="coerce"
        ).dropna()

        production_values = pd.to_numeric(
            production_data[feature], errors="coerce"
        ).dropna()

        if len(reference_values) < 2:
            status = "INSUFFICIENT REFERENCE DATA"
            statistic = None
            p_value = None

        elif len(production_values) < 10:
            status = "INSUFFICIENT PRODUCTION DATA"
            statistic = None
            p_value = None

        else:
            statistic, p_value = ks_2samp(
                reference_values,
                production_values,
            )

            status = (
                "DRIFT DETECTED"
                if p_value < 0.05
                else "HEALTHY"
            )

        results.append({
            "Feature": MEASUREMENT_NAMES.get(
                feature, feature.title()
            ),
            "KS Statistic": (
                round(float(statistic), 4)
                if statistic is not None else None
            ),
            "P-value": (
                round(float(p_value), 4)
                if p_value is not None else None
            ),
            "Status": status,
        })

    return pd.DataFrame(results)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

logs = load_logs()

with st.sidebar:
    st.title("🌍 Air Quality MLOps")
    st.caption("Production Prediction Platform")
    st.divider()

    st.subheader("🧠 Model Information")
    st.write("**Algorithm:** Random Forest Regressor")
    st.write("**Problem Type:** Regression")
    st.write("**Target:** PM2.5")

    st.divider()
    st.subheader("📡 Live Monitoring")

    st.metric("Total Predictions", len(logs))

    st.caption(
        "Powered by Scikit-learn, MLflow and Streamlit"
    )

    st.divider()

    if model is not None:
        st.success("Model Loaded Successfully")
    else:
        st.error("Model Not Loaded")


# --------------------------------------------------
# MAIN APPLICATION TABS
# --------------------------------------------------

tab_predict, tab_metrics, tab_monitoring = st.tabs(
    [
        "🌍 Live PM2.5 Prediction",
        "📊 Model Lineage & Metrics",
        "🛡️ Data Drift & Monitoring",
    ]
)


# ==================================================
# TAB 1: LIVE PREDICTION
# ==================================================

with tab_predict:
    st.markdown(
        '<div class="main-title">Air Pollution Prediction</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<p class="intro-text">Enter location information and measurement values '
        'to estimate the PM2.5 concentration.</p>',
        unsafe_allow_html=True,
    )

    if model is None:
        st.error(f"Unable to load model: {model_error}")
    else:
        st.markdown(
            '<div class="section-title">📍 Location Information</div>',
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)

        with col1:
            state = st.text_input(
                "State",
                placeholder="Example: Delhi",
            )
            location = st.text_input(
                "Location",
                placeholder="Enter city or area",
            )

        with col2:
            agency = st.text_input(
                "Monitoring Agency",
                placeholder="Enter monitoring agency",
            )
            station_type = st.text_input(
                "Monitoring Station Type",
                placeholder="Enter station type",
            )

        st.markdown(
            '<div class="section-title">📊 Pollution Measurement</div>',
            unsafe_allow_html=True,
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            measurement_1 = st.number_input(
                "Sulphur Dioxide (SO₂)",
                min_value=0.0,
                value=10.08,
                step=0.1,
                help="Enter the measured sulphur dioxide concentration.",
            )

        with col2:
            measurement_2 = st.number_input(
                "Nitrogen Dioxide (NO₂)",
                min_value=0.0,
                value=20.0,
                step=0.1,
                help="Enter the measured nitrogen dioxide concentration.",
            )

        with col3:
            measurement_3 = st.number_input(
                "Respirable Suspended Particulate Matter (RSPM)",
                min_value=0.0,
                value=50.0,
                step=0.1,
                help="Enter the measured RSPM value.",
            )

        st.markdown(
            '<div class="section-title">📅 Date Information</div>',
            unsafe_allow_html=True,
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            year = st.number_input(
                "Year",
                min_value=2000,
                max_value=2100,
                value=2026,
            )

        with col2:
            month = st.number_input(
                "Month",
                min_value=1,
                max_value=12,
                value=7,
            )

        with col3:
            day = st.number_input(
                "Day",
                min_value=1,
                max_value=31,
                value=15,
            )

        if st.button(
            "🔍 Predict PM2.5",
            type="primary",
            width="stretch",
        ):
            if not all(
                [
                    state.strip(),
                    location.strip(),
                    agency.strip(),
                    station_type.strip(),
                ]
            ):
                st.warning(
                    "Please complete all location information."
                )
            else:
                input_data = pd.DataFrame(
                    [
                        {
                            "state": state,
                            "location": location,
                            "agency": agency,
                            "type": station_type,
                            "so2": measurement_1,
                            "no2": measurement_2,
                            "rspm": measurement_3,
                            "spm": np.nan,
                            "year": year,
                            "month": month,
                            "day": day,
                        }
                    ],
                    columns=FEATURES,
                )

                try:
                    processed_data = preprocessor.transform(
                        input_data
                    )

                    prediction = model.predict(
                        processed_data
                    )[0]

                    log_prediction(input_data, prediction)

                    st.markdown(
                        f"""
                        <div class="result-card">
                            <h2>Predicted PM2.5 Concentration</h2>
                            <h1>{prediction:.2f}</h1>
                            <p>Model Prediction Result</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Green success message
                    st.markdown(
                        """
                        <p style="color: #16A34A; font-weight: bold;">
                            ✅ Prediction completed successfully!
                        </p>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.caption(
                        "This is a model estimate, not an official "
                        "air quality measurement or AQI classification."
                    )

                    with st.expander(
                        "View Submitted Information"
                    ):
                        display_data = input_data.drop(
                            columns=["spm"]
                        ).copy()

                        display_data.columns = [
                            "State",
                            "Location",
                            "Agency",
                            "Station Type",
                            "Sulphur Dioxide (SO₂)",
                            "Nitrogen Dioxide (NO₂)",
                            "Respirable Suspended Particulate Matter (RSPM)",
                            "Year",
                            "Month",
                            "Day",
                        ]

                        st.dataframe(
                            display_data,
                            width="stretch",
                        )

                except Exception as error:
                    st.error(f"Prediction failed: {error}")

# TAB 2: MODEL LINEAGE AND METRICS
# ==================================================

with tab_metrics:
    st.header("📊 Model Lineage & Performance")

    st.write(
        "Model information and evaluation results retrieved "
        "from your MLflow experiment."
    )

    if model is not None:
        st.markdown("""
        <div class="production-status">
            ✓ &nbsp; <strong>Production model ready</strong>
            &nbsp; Production prediction model loaded successfully.
        </div>
        """, unsafe_allow_html=True)
        st.metric(
            "Production Prediction Algorithm",
            "Random Forest Regressor",
        )
    else:
        st.error(
            f"Production prediction model is unavailable: {model_error}"
        )

    st.divider()
    st.subheader("MLflow Experiment Tracking")

    st.caption(
        f"Experiment: {MLFLOW_EXPERIMENT_NAME}"
    )

    mlflow_runs, mlflow_error = load_mlflow_runs()

    if mlflow_error:
        st.warning(
            f"Unable to load MLflow experiment runs: {mlflow_error}"
        )

    if mlflow_runs.empty:
        st.info(
            "No experiment runs were found in the configured MLflow experiment."
        )
    else:
        finished_runs = mlflow_runs[
            mlflow_runs["Status"] == "FINISHED"
        ].copy()

        failed_runs = mlflow_runs[
            mlflow_runs["Status"] == "FAILED"
        ].copy()

        # Only successful runs are used for the performance comparison.
        finished_with_rmse = finished_runs.dropna(
            subset=["RMSE"]
        ).copy()

        metric_col1, metric_col2, metric_col3 = st.columns(3)

        with metric_col1:
            st.metric(
                "Successful Runs",
                len(finished_runs),
            )

        with metric_col2:
            st.metric(
                "Failed Runs",
                len(failed_runs),
            )

        with metric_col3:
            if not finished_with_rmse.empty:
                best_row = finished_with_rmse.loc[
                    pd.to_numeric(
                        finished_with_rmse["RMSE"],
                        errors="coerce",
                    ).idxmin()
                ]
                st.metric(
                    "Best RMSE",
                    f"{float(best_row['RMSE']):.4f}",
                )
            else:
                st.metric("Best RMSE", "—")

        st.subheader("Successful Model Runs")

        if finished_runs.empty:
            st.info("There are no successful runs yet.")
        else:
            display_finished = finished_runs[
                ["Model Name", "Version", "Status", "RMSE"]
            ].copy()

            display_finished["RMSE"] = pd.to_numeric(
                display_finished["RMSE"],
                errors="coerce",
            ).round(4)

            st.dataframe(
                display_finished,
                width="stretch",
                hide_index=True,
            )

        if not finished_with_rmse.empty:
            st.subheader("Model RMSE Comparison")

            chart_data = finished_with_rmse[
                ["Model Name", "RMSE"]
            ].copy()

            chart_data["RMSE"] = pd.to_numeric(
                chart_data["RMSE"],
                errors="coerce",
            )

            chart_data = chart_data.dropna(
                subset=["RMSE"]
            )

            # Add a suffix if model names repeat, so chart labels stay unique.
            chart_data["Chart Label"] = chart_data[
                "Model Name"
            ]

            if chart_data["Chart Label"].duplicated().any():
                chart_data["Chart Label"] = [
                    f"{name} ({index + 1})"
                    for index, name in enumerate(
                        chart_data["Model Name"]
                    )
                ]

            st.bar_chart(
                chart_data.set_index("Chart Label")[["RMSE"]]
            )

            st.caption(
                "Lower RMSE indicates lower prediction error. "
                "Only FINISHED runs with an RMSE value are included."
            )

        if not failed_runs.empty:
            with st.expander(
                f"View failed MLflow runs ({len(failed_runs)})"
            ):
                failed_display = failed_runs[
                    ["Model Name", "Version", "Status", "RMSE"]
                ].copy()

                failed_display["RMSE"] = pd.to_numeric(
                    failed_display["RMSE"],
                    errors="coerce",
                ).round(4)

                st.dataframe(
                    failed_display,
                    width="stretch",
                    hide_index=True,
                )

        with st.expander("View MLflow Run IDs"):
            st.write(
                "Run IDs are retained for traceability between "
                "experiment results, parameters and model artifacts."
            )
            st.dataframe(
                mlflow_runs[
                    ["Model Name", "Status", "Run ID"]
                ],
                width="stretch",
                hide_index=True,
            )

        st.markdown("""
        <div class="mlflow-info-card">
            <div class="info-heading">MLflow Version Information</div>
            Version is shown as — because these are MLflow experiment runs,
            not registered model versions. Registering a model in MLflow
            Model Registry is a separate step.
        </div>
        """, unsafe_allow_html=True)

    if st.button(
        "🔄 Refresh MLflow Results",
        width="stretch",
    ):
        load_mlflow_runs.clear()
        st.rerun()


# ==================================================
# TAB 3: DATA DRIFT AND MONITORING
# ==================================================

with tab_monitoring:
    st.header("🛡️ Production Data Drift Monitoring")

    st.write(
        "Monitor production prediction inputs against "
        "the reference training dataset using the "
        "Kolmogorov-Smirnov two-sample test."
    )

    logs = load_logs()

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Total Production Records",
            len(logs),
        )

    with col2:
        st.metric(
            "Reference Dataset Available",
            "Yes" if REFERENCE_PATH.exists() else "No",
        )

    st.divider()

    if not logs.empty:

        st.subheader("Recent Production Predictions")

        st.dataframe(
            logs.tail(10),
            width="stretch",
        )

        if st.button(
            "🔍 Run Drift Check",
            type="primary",
            width="stretch",
        ):

            if not REFERENCE_PATH.exists():

                st.warning(
                    "Reference dataset not found. "
                    "Place your original training dataset "
                    "at data/data.csv to enable drift analysis."
                )

            elif len(logs) < 10:

                st.warning(
                    "At least 10 production records are required "
                    "to perform drift analysis."
                )

            else:

                try:
                    # Load original training dataset
                    reference_data = pd.read_csv(
                        REFERENCE_PATH,
                        encoding="cp1252",
                        low_memory=False,
                    )

                    # Extract date features from reference data
                    reference_dates = pd.to_datetime(
                        reference_data["date"],
                        errors="coerce",
                    )

                    reference_data["year"] = (
                        reference_dates.dt.year
                    )

                    reference_data["month"] = (
                        reference_dates.dt.month
                    )

                    reference_data["day"] = (
                        reference_dates.dt.day
                    )

                    # Perform drift analysis
                    report = analyze_drift(
                        reference_data,
                        logs,
                    )

                    if report.empty:

                        st.warning(
                            "No comparable numeric features "
                            "were found."
                        )

                    else:

                        st.subheader(
                            "Drift Analysis Results"
                        )

                        # Count feature statuses
                        drift_count = (
                            report["Status"] == "DRIFT DETECTED"
                        ).sum()

                        healthy_count = (
                            report["Status"] == "HEALTHY"
                        ).sum()

                        insufficient_count = report[
                            "Status"
                        ].str.contains(
                            "INSUFFICIENT",
                            na=False,
                        ).sum()

                        metric1, metric2, metric3 = st.columns(3)

                        with metric1:
                            st.metric(
                                "Drift Detected",
                                int(drift_count),
                            )

                        with metric2:
                            st.metric(
                                "Healthy Features",
                                int(healthy_count),
                            )

                        with metric3:
                            st.metric(
                                "Insufficient Data",
                                int(insufficient_count),
                            )

                        # Overall status
                        if drift_count > 0:

                            st.error(
                                f"Drift detected in {drift_count} features."
                            )

                        elif insufficient_count > 0:

                            st.warning(
                                "Some features have insufficient data. "
                                "Review the individual results."
                            )

                        else:

                            st.success(
                                "No statistically significant drift detected."
                            )

                        # Display complete report
                        st.dataframe(
                            report,
                            width="stretch",
                            hide_index=True,
                        )

                        st.caption(
                            "KS test significance threshold: 0.05. "
                            "A p-value below 0.05 indicates a "
                            "statistically significant distribution difference."
                        )

                except Exception as error:

                    st.error(
                        f"Drift analysis failed: {error}"
                    )

    else:

        st.info(
            "No production predictions logged yet. "
            "Make a prediction in the Live PM2.5 Prediction tab first."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    '<div class="dashboard-footer">Air Quality MLOps Platform · Powered by Scikit-learn, MLflow and Streamlit</div>',
    unsafe_allow_html=True,
)
