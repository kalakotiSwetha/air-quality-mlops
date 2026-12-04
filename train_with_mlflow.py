from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.model_selection import RandomizedSearchCV

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

X_TRAIN_PATH = DATA_DIR / "X_train_processed.npz"
X_TEST_PATH = DATA_DIR / "X_test_processed.npz"

Y_TRAIN_PATH = DATA_DIR / "y_train.csv"
Y_TEST_PATH = DATA_DIR / "y_test.csv"

MLFLOW_DB = PROJECT_DIR / "mlflow.db"

mlflow.set_tracking_uri(
    f"sqlite:///{MLFLOW_DB.as_posix()}"
)

mlflow.set_experiment("Air_Pollution_Prediction")


# ============================================================
# 2. LOAD PREPROCESSED DATA
# ============================================================

required_files = [
    X_TRAIN_PATH,
    X_TEST_PATH,
    Y_TRAIN_PATH,
    Y_TEST_PATH
]

for file_path in required_files:
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

X_train = load_npz(X_TRAIN_PATH)
X_test = load_npz(X_TEST_PATH)

y_train = pd.read_csv(Y_TRAIN_PATH).squeeze("columns")
y_test = pd.read_csv(Y_TEST_PATH).squeeze("columns")

print("Data loaded successfully!")

print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Target training shape:", y_train.shape)
print("Target testing shape:", y_test.shape)


# ============================================================
# 3. USE SAME SAMPLE SIZE AS ORIGINAL PROJECT
# ============================================================

X_train_sample = X_train[:10000]
y_train_sample = y_train.iloc[:10000]

X_test_sample = X_test[:3000]
y_test_sample = y_test.iloc[:3000]

print("\nSample data ready!")


# ============================================================
# 4. CREATE REGRESSION MODELS
# ============================================================

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=10,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=50,
        max_depth=3,
        random_state=42
    )
}


# ============================================================
# 5. MODEL REGISTRY NAMES
# ============================================================

registered_names = {
    "Linear Regression": "PM25_Linear_Regression",
    "Decision Tree": "PM25_Decision_Tree",
    "Random Forest": "PM25_Random_Forest",
    "Gradient Boosting": "PM25_Gradient_Boosting"
}


# ============================================================
# 6. TRAIN, EVALUATE AND TRACK EVERY MODEL
# ============================================================

results = []
trained_models = {}

for name, model in models.items():

    print("\n================================")
    print("Training:", name)
    print("================================")

    # Gradient Boosting requires dense input
    if name == "Gradient Boosting":
        X_train_model = X_train_sample.toarray()
        X_test_model = X_test_sample.toarray()
    else:
        X_train_model = X_train_sample
        X_test_model = X_test_sample

    with mlflow.start_run(run_name=name):

        # Train model
        model.fit(X_train_model, y_train_sample)

        # Predictions
        train_predictions = model.predict(X_train_model)
        test_predictions = model.predict(X_test_model)

        # Evaluation metrics
        mae = mean_absolute_error(
            y_test_sample,
            test_predictions
        )

        mse = mean_squared_error(
            y_test_sample,
            test_predictions
        )

        rmse = np.sqrt(mse)

        train_r2 = r2_score(
            y_train_sample,
            train_predictions
        )

        test_r2 = r2_score(
            y_test_sample,
            test_predictions
        )

        # Log model parameters
        mlflow.log_params({
            key: str(value)
            for key, value in model.get_params().items()
        })

        mlflow.log_param("model_name", name)
        mlflow.log_param("target", "PM2.5")
        mlflow.log_param("training_rows", len(y_train_sample))
        mlflow.log_param("testing_rows", len(y_test_sample))

        # Log evaluation metrics
        mlflow.log_metrics({
            "MAE": float(mae),
            "MSE": float(mse),
            "RMSE": float(rmse),
            "Train_R2": float(train_r2),
            "Test_R2": float(test_r2)
        })

        # Log trained model and register it
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=registered_names[name]
        )

        # Save model locally
        file_name = name.lower().replace(" ", "_") + ".pkl"

        joblib.dump(
            model,
            MODEL_DIR / file_name
        )

        # Store model
        trained_models[name] = model

        results.append({
            "Model": name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "Train R2": train_r2,
            "Test R2": test_r2
        })

        print("MAE:", round(mae, 3))
        print("MSE:", round(mse, 3))
        print("RMSE:", round(rmse, 3))
        print("Train R2:", round(train_r2, 3))
        print("Test R2:", round(test_r2, 3))

        print("MLflow tracking completed!")


# ============================================================
# 7. COMPARE ALL BASELINE MODELS
# ============================================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="RMSE",
    ascending=True
)

print("\n========== MODEL COMPARISON ==========")

print(comparison.to_string(index=False))

comparison_path = REPORT_DIR / "sprint2_model_comparison.csv"

comparison.to_csv(
    comparison_path,
    index=False
)


# Log comparison report
with mlflow.start_run(run_name="Baseline_Model_Comparison"):

    mlflow.log_artifact(str(comparison_path))

    mlflow.log_param("comparison_metric", "RMSE")
    mlflow.log_param("models_compared", len(models))


# ============================================================
# 8. SELECT BEST BASELINE MODEL
# ============================================================

best_model_name = comparison.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest baseline model:", best_model_name)


# ============================================================
# 9. PREPARE DATA FOR OPTIMIZATION
# ============================================================

if best_model_name == "Gradient Boosting":

    X_train_model = X_train_sample.toarray()
    X_test_model = X_test_sample.toarray()

else:

    X_train_model = X_train_sample
    X_test_model = X_test_sample


# ============================================================
# 10. EVALUATE BEST BASELINE MODEL
# ============================================================

baseline_predictions = best_model.predict(X_test_model)

baseline_mae = mean_absolute_error(
    y_test_sample,
    baseline_predictions
)

baseline_mse = mean_squared_error(
    y_test_sample,
    baseline_predictions
)

baseline_rmse = np.sqrt(baseline_mse)

baseline_r2 = r2_score(
    y_test_sample,
    baseline_predictions
)


# ============================================================
# 11. SELECT HYPERPARAMETERS
# ============================================================

parameters = None

if best_model_name == "Decision Tree":

    parameters = {
        "max_depth": [5, 10, 15, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    }

elif best_model_name == "Random Forest":

    parameters = {
        "n_estimators": [100, 150, 200],
        "max_depth": [10, 15, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 1.0]
    }

elif best_model_name == "Gradient Boosting":

    parameters = {
        "n_estimators": [50, 100, 150],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [2, 3, 5],
        "min_samples_split": [2, 5, 10]
    }


# ============================================================
# 12. HYPERPARAMETER TUNING + MLFLOW
# ============================================================

if parameters is not None:

    print("\nStarting hyperparameter tuning...")

    with mlflow.start_run(
        run_name=f"{best_model_name}_Optimized"
    ):

        random_search = RandomizedSearchCV(
            estimator=best_model,
            param_distributions=parameters,
            n_iter=6,
            cv=3,
            scoring="neg_mean_absolute_error",
            random_state=42,
            n_jobs=-1,
            verbose=1
        )

        random_search.fit(
            X_train_model,
            y_train_sample
        )

        final_model = random_search.best_estimator_

        # Log tuning parameters
        mlflow.log_params({
            "best_" + key: str(value)
            for key, value in random_search.best_params_.items()
        })

        mlflow.log_param("model_name", best_model_name)
        mlflow.log_param("target", "PM2.5")
        mlflow.log_param("optimization", "RandomizedSearchCV")
        mlflow.log_param("n_iter", 6)
        mlflow.log_param("cv", 3)

        mlflow.log_metric(
            "Best_CV_MAE",
            float(-random_search.best_score_)
        )

        print("\nBest parameters:")
        print(random_search.best_params_)

        print("\nBest CV MAE:")
        print(-random_search.best_score_)

else:

    print("\nBest model is Linear Regression.")
    print("No tree-based hyperparameter tuning applied.")

    final_model = best_model

    with mlflow.start_run(
        run_name="Linear_Regression_Optimized"
    ):
        mlflow.log_param("model_name", "Linear Regression")
        mlflow.log_param("optimization", "No tuning applied")


# ============================================================
# 13. EVALUATE FINAL MODEL
# ============================================================

final_predictions = final_model.predict(X_test_model)

final_mae = mean_absolute_error(
    y_test_sample,
    final_predictions
)

final_mse = mean_squared_error(
    y_test_sample,
    final_predictions
)

final_rmse = np.sqrt(final_mse)

final_r2 = r2_score(
    y_test_sample,
    final_predictions
)

print("\n========== FINAL MODEL PERFORMANCE ==========")

print("MAE:", round(final_mae, 3))
print("MSE:", round(final_mse, 3))
print("RMSE:", round(final_rmse, 3))
print("R2:", round(final_r2, 3))


# ============================================================
# 14. TRACK FINAL OPTIMIZED MODEL
# ============================================================

final_registered_name = (
    "PM25_" +
    best_model_name.lower().replace(" ", "_") +
    "_Optimized"
)

with mlflow.start_run(
    run_name=f"{best_model_name}_Final_Optimized"
):

    mlflow.log_param("model_name", best_model_name)
    mlflow.log_param("target", "PM2.5")
    mlflow.log_param("model_stage", "Final Optimized Model")

    mlflow.log_metrics({
        "MAE": float(final_mae),
        "MSE": float(final_mse),
        "RMSE": float(final_rmse),
        "Test_R2": float(final_r2)
    })

    mlflow.sklearn.log_model(
        sk_model=final_model,
        name="final_model",
        registered_model_name=final_registered_name
    )


# ============================================================
# 15. SAVE FINAL MODEL
# ============================================================

final_model_path = MODEL_DIR / "final_pm25_model.pkl"

joblib.dump(
    final_model,
    final_model_path
)

print("\nFinal model saved:", final_model_path)


# ============================================================
# 16. BASELINE VS OPTIMIZED COMPARISON
# ============================================================

final_comparison = pd.DataFrame({

    "Model": [
        "Baseline Model",
        "Optimized Model"
    ],

    "MAE": [
        baseline_mae,
        final_mae
    ],

    "RMSE": [
        baseline_rmse,
        final_rmse
    ],

    "R2": [
        baseline_r2,
        final_r2
    ]

})

print("\n========== BASELINE VS OPTIMIZED ==========")

print(final_comparison.to_string(index=False))

final_comparison_path = (
    REPORT_DIR / "sprint3_model_comparison.csv"
)

final_comparison.to_csv(
    final_comparison_path,
    index=False
)

# Log comparison report
with mlflow.start_run(run_name="Final_Model_Comparison"):

    mlflow.log_artifact(str(final_comparison_path))


# ============================================================
# 17. FINAL CONFIRMATION
# ============================================================

print("\n============================================")
print("AIR POLLUTION PREDICTION COMPLETED")
print("============================================")

print("MLflow Experiment: Air_Pollution_Prediction")

print("Best Baseline Model:", best_model_name)

print("Final Model:", type(final_model).__name__)

print("\nRegistered Final Model:", final_registered_name)

print("\nSaved files:")
print("- models/final_pm25_model.pkl")
print("- reports/sprint2_model_comparison.csv")
print("- reports/sprint3_model_comparison.csv")
print("- mlflow.db")

print("\nAll model tracking completed!")
