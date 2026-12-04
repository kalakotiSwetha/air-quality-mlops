import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
import optuna
import warnings

from sklearn.base import clone
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "data.csv")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MLFLOW_DIR = os.path.join(BASE_DIR, "mlruns")

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(MLFLOW_DIR, exist_ok=True)

print("\nINDIAN AIR POLLUTION ML PROJECT")
print("=" * 60)

# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------

print("\nSTEP 1: LOADING DATASET")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(
    DATA_PATH,
    encoding="cp1252",
    low_memory=False
)

print("Dataset loaded successfully")
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# ------------------------------------------------------------
# 3. DATA UNDERSTANDING
# ------------------------------------------------------------

print("\nSTEP 2: DATA UNDERSTANDING")

print("\nDataset information:")
print(df.info())

print("\nFirst five rows:")
print(df.head())

print("\nStatistical summary:")
print(df.describe(include="all").T)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

# ------------------------------------------------------------
# 4. DATA CLEANING
# ------------------------------------------------------------

print("\nSTEP 3: DATA CLEANING")

df.columns = df.columns.str.strip().str.lower()

df = df.drop_duplicates().copy()

# Convert sampling date
if "sampling_date" in df.columns:
    df["sampling_date"] = pd.to_datetime(
        df["sampling_date"],
        errors="coerce"
    )

    df["year"] = df["sampling_date"].dt.year
    df["month"] = df["sampling_date"].dt.month
    df["day"] = df["sampling_date"].dt.day

# Convert target and pollution columns to numeric
numeric_candidates = [
    "so2", "no2", "rspm", "spm", "pm2_5"
]

for col in numeric_candidates:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove completely empty columns
df = df.dropna(axis=1, how="all")

df.to_csv(
    os.path.join(REPORT_DIR, "cleaned_dataset.csv"),
    index=False
)

print("Cleaned dataset shape:", df.shape)

# ------------------------------------------------------------
# 5. EXPLORATORY DATA ANALYSIS
# ------------------------------------------------------------

print("\nSTEP 4: EXPLORATORY DATA ANALYSIS")

if "pm2_5" not in df.columns:
    raise ValueError("Target column pm2_5 is missing from dataset.")

plt.figure(figsize=(10, 6))
sns.histplot(df["pm2_5"].dropna(), bins=40, kde=True)
plt.title("PM2.5 Distribution")
plt.xlabel("PM2.5")
plt.tight_layout()
plt.savefig(os.path.join(REPORT_DIR, "pm25_distribution.png"))
plt.close()

numeric_df = df.select_dtypes(include=np.number)

if not numeric_df.empty:
    plt.figure(figsize=(12, 8))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "correlation_heatmap.png"))
    plt.close()

    numeric_df.hist(figsize=(14, 10), bins=30)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "numeric_distributions.png"))
    plt.close()

# ------------------------------------------------------------
# 6. TARGET FILTERING
# ------------------------------------------------------------

print("\nSTEP 5: TARGET FILTERING")

df = df.dropna(subset=["pm2_5"]).copy()

print("Available PM2.5 records:", len(df))

if len(df) < 50:
    raise ValueError("Not enough PM2.5 records to train a model.")

# ------------------------------------------------------------
# 7. FEATURE ENGINEERING
# ------------------------------------------------------------

print("\nSTEP 6: FEATURE ENGINEERING")

# Exclude target, original date and identifiers
drop_columns = [
    "pm2_5",
    "sampling_date",
    "stn_code"
]

X = df.drop(
    columns=[c for c in drop_columns if c in df.columns]
)

y = df["pm2_5"]

# Remove any remaining completely empty feature columns
X = X.dropna(axis=1, how="all")

# Remove rows with missing target (safety check)
valid_rows = y.notna()
X = X.loc[valid_rows].copy()
y = y.loc[valid_rows].copy()

print("Feature shape:", X.shape)
print("Target shape:", y.shape)

# ------------------------------------------------------------
# 8. FEATURE SELECTION
# ------------------------------------------------------------

# Remove columns with only one unique value
constant_columns = [
    col for col in X.columns
    if X[col].nunique(dropna=True) <= 1
]

X = X.drop(columns=constant_columns)

print("Removed constant columns:", constant_columns)
print("Final features:", X.columns.tolist())

# ------------------------------------------------------------

# ============================================================
# STEP 7: TRAIN TEST SPLIT
# ============================================================

print("\nSTEP 7: TRAIN TEST SPLIT")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])


# ============================================================
# STEP 8: PREPROCESSING
# ============================================================

print("\nSTEP 8: PREPROCESSING")

numeric_features = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=np.number
).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ]
)

print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)


# ============================================================
# STEP 9: MLFLOW CONFIGURATION
# ============================================================

print("\nSTEP 9: MLFLOW CONFIGURATION")

# Use ONE tracking database for all five models.
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# All model runs will be stored in this experiment.
mlflow.set_experiment("Indian_Air_Pollution_PM25")

print("MLflow tracking URI:", mlflow.get_tracking_uri())
print("MLflow experiment configured successfully.")


# ============================================================
# STEP 10: BASELINE MODEL TRAINING
# ============================================================

print("\nSTEP 10: BASELINE MODEL TRAINING")

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        random_state=42
    ),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Linear Regression": LinearRegression()
}

baseline_results = []
fitted_pipelines = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    # Store results for later comparison.
    baseline_results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    })

    fitted_pipelines[name] = pipeline

    # Log each baseline model as an independent MLflow run.
    with mlflow.start_run(run_name=name):

        mlflow.log_param("model_name", name)
        mlflow.log_param("target", "pm2_5")
        mlflow.log_param("test_size", 0.20)
        mlflow.log_param("random_state", 42)

        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("MSE", mse)
        mlflow.log_metric("RMSE", rmse)
        mlflow.log_metric("R2", r2)

        mlflow.sklearn.log_model(
         pipeline,
         name="model",
         skops_trusted_types=[
           "numpy.dtype",
           "sklearn.tree._tree.Tree"
    ]
)


    print("MAE:", round(mae, 4))
    print("MSE:", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))

baseline_df = pd.DataFrame(baseline_results)

baseline_df.to_csv(
    os.path.join(REPORT_DIR, "baseline_model_comparison.csv"),
    index=False
)

print("\nAll four baseline models logged in MLflow.")


# ============================================================
# STEP 11: OPTUNA HYPERPARAMETER OPTIMIZATION
# ============================================================

print("\nSTEP 11: OPTUNA HYPERPARAMETER OPTIMIZATION")

def objective(trial):

    n_estimators = trial.suggest_int(
        "n_estimators", 100, 250
    )

    max_depth = trial.suggest_int(
        "max_depth", 5, 30
    )

    min_samples_split = trial.suggest_int(
        "min_samples_split", 2, 10
    )

    min_samples_leaf = trial.suggest_int(
        "min_samples_leaf", 1, 6
    )

    max_features = trial.suggest_float(
        "max_features", 0.5, 1.0
    )

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("model", model)
    ])

    cv = KFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_mean_absolute_error",
        n_jobs=1
    )

    return -scores.mean()


study = optuna.create_study(
    direction="minimize",
    study_name="Indian_Air_Pollution_Optimization"
)

study.optimize(
    objective,
    n_trials=15,
    show_progress_bar=True
)

best_params = study.best_params

print("\nBest Optuna parameters:")
print(best_params)

print("Best CV MAE:", study.best_value)

study.trials_dataframe().to_csv(
    os.path.join(REPORT_DIR, "optuna_trials.csv"),
    index=False
)

pd.DataFrame([best_params]).to_csv(
    os.path.join(REPORT_DIR, "best_hyperparameters.csv"),
    index=False
)


# ============================================================
# STEP 12: TRAIN OPTUNA-TUNED RANDOM FOREST CANDIDATE
# ============================================================

print("\nSTEP 12: OPTUNA-TUNED RANDOM FOREST TRAINING")

optimized_model = RandomForestRegressor(
    **best_params,
    random_state=42,
    n_jobs=-1
)

optimized_pipeline = Pipeline(steps=[
    ("preprocessor", clone(preprocessor)),
    ("model", optimized_model)
])

optimized_pipeline.fit(X_train, y_train)

optimized_train_predictions = optimized_pipeline.predict(X_train)
optimized_test_predictions = optimized_pipeline.predict(X_test)

optimized_train_mae = mean_absolute_error(
    y_train, optimized_train_predictions
)

optimized_mae = mean_absolute_error(
    y_test, optimized_test_predictions
)

optimized_mse = mean_squared_error(
    y_test, optimized_test_predictions
)

optimized_rmse = np.sqrt(optimized_mse)

optimized_r2 = r2_score(
    y_test, optimized_test_predictions
)

print("\nOPTUNA CANDIDATE PERFORMANCE")

print("Train MAE:", round(optimized_train_mae, 4))
print("Test MAE:", round(optimized_mae, 4))
print("Test MSE:", round(optimized_mse, 4))
print("Test RMSE:", round(optimized_rmse, 4))
print("Test R2:", round(optimized_r2, 4))


# ============================================================
# STEP 13: LOG OPTUNA CANDIDATE IN MLFLOW
# ============================================================

print("\nSTEP 13: LOG OPTUNA CANDIDATE IN MLFLOW")

with mlflow.start_run(
    run_name="Optuna_Tuned_Random_Forest"
):

    mlflow.log_param(
        "model_name",
        "Optuna Tuned Random Forest"
    )

    mlflow.log_param("target", "pm2_5")
    mlflow.log_param("test_size", 0.20)
    mlflow.log_param("random_state", 42)
    mlflow.log_param("optuna_trials", 15)

    mlflow.log_params(best_params)

    mlflow.log_metric("Train_MAE", optimized_train_mae)
    mlflow.log_metric("MAE", optimized_mae)
    mlflow.log_metric("MSE", optimized_mse)
    mlflow.log_metric("RMSE", optimized_rmse)
    mlflow.log_metric("R2", optimized_r2)

    mlflow.sklearn.log_model(
    optimized_pipeline,
    name="model",
    skops_trusted_types=[
        "numpy.dtype",
        "sklearn.tree._tree.Tree"
    ]
)

print("Optuna candidate logged successfully.")


# ============================================================
# STEP 14: SAVE TEST PREDICTIONS
# ============================================================

print("\nSTEP 14: SAVE TEST PREDICTIONS")

prediction_df = pd.DataFrame({
    "Actual_PM25": y_test.values,
    "Predicted_PM25": optimized_test_predictions
})

prediction_df.to_csv(
    os.path.join(REPORT_DIR, "optuna_candidate_predictions.csv"),
    index=False
)

print("Candidate predictions saved successfully.")


# ============================================================
# STEP 15: COMPARE ALL FIVE CANDIDATES
# ============================================================

print("\nSTEP 15: MODEL COMPARISON")

optimized_result = pd.DataFrame([{
    "Model": "Optuna Tuned Random Forest",
    "MAE": optimized_mae,
    "MSE": optimized_mse,
    "RMSE": optimized_rmse,
    "R2": optimized_r2
}])

final_comparison = pd.concat(
    [baseline_df, optimized_result],
    ignore_index=True
)

# Save comparison report.
final_comparison.to_csv(
    os.path.join(REPORT_DIR, "all_model_comparison.csv"),
    index=False
)

print("\nALL FIVE MODEL RESULTS:")
print(final_comparison.to_string(index=False))


# ============================================================
# STEP 16: MODEL COMPARISON VISUALIZATION
# ============================================================

print("\nSTEP 16: MODEL COMPARISON VISUALIZATION")

plt.figure(figsize=(11, 6))

sns.barplot(
    data=final_comparison,
    x="Model",
    y="RMSE"
)

plt.xticks(rotation=25)
plt.title("RMSE Comparison - Five Model Candidates")
plt.tight_layout()

plt.savefig(
    os.path.join(REPORT_DIR, "model_rmse_comparison.png")
)

plt.close()


# Actual vs predicted for the Optuna candidate.
plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    optimized_test_predictions,
    alpha=0.5
)

plt.xlabel("Actual PM2.5")
plt.ylabel("Predicted PM2.5")

plt.title("Actual vs Predicted PM2.5 - Optuna Candidate")

limits = [
    min(y_test.min(), optimized_test_predictions.min()),
    max(y_test.max(), optimized_test_predictions.max())
]

plt.plot(
    limits,
    limits,
    linestyle="--"
)

plt.tight_layout()

plt.savefig(
    os.path.join(REPORT_DIR, "actual_vs_predicted.png")
)

plt.close()


# ============================================================
# STEP 17: SAVE COMPARISON REPORTS
# ============================================================

print("\nSTEP 17: SAVE COMPARISON REPORTS")

print("Baseline comparison saved.")
print("Optuna trials saved.")
print("Best Optuna parameters saved.")
print("All five model comparison saved.")
print("Prediction report saved.")
print("Comparison charts saved.")


# ============================================================
# STEP 18: FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("INDIAN AIR POLLUTION PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nMODEL CANDIDATES LOGGED IN MLFLOW:")

for model_name in list(models.keys()):
    print("-", model_name)

print("- Optuna Tuned Random Forest")

print("\nTotal model candidates:", len(final_comparison))

print("\nFinal model has NOT been selected automatically.")

print("\nNEXT STEP:")
print("Open MLflow UI and compare all five model runs.")
print("Manually select the best model after reviewing the metrics.")

print("\nReports folder:", REPORT_DIR)
print("Models folder:", MODEL_DIR)
print("MLflow database: mlflow.db")

print("\nMLFLOW UI COMMAND:")
print("python -m mlflow ui --backend-store-uri sqlite:///mlflow.db")

print("\nPROJECT PIPELINE COMPLETED")
