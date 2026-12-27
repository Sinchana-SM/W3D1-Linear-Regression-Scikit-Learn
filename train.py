"""W3D1: OLS, Ridge and Lasso regression practical."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "diabetes_regression.csv"
OUT = ROOT / "outputs"
TARGET = "target"


def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlflow", action="store_true",
                        help="Log metrics and parameters to MLflow (optional).")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    X = data.drop(columns=[TARGET])
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Lasso": make_pipeline(StandardScaler(), Lasso(alpha=1.0, max_iter=20000)),
    }

    rows, predictions, coefficient_rows = [], {}, []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        predictions[name] = pred
        rows.append({"Model": name, **regression_metrics(y_test, pred)})

        if name == "LinearRegression":
            print("\\nOrdinary Least Squares")
            print(f"Intercept: {model.intercept_:.6f}")
            print("Coefficients:")
            for feature, coef in zip(X.columns, model.coef_):
                print(f"  {feature}: {coef:.6f}")
                coefficient_rows.append({"Feature": feature, "Coefficient": coef})
            pd.DataFrame(coefficient_rows).to_csv(
                OUT / "coefficients.csv", index=False
            )

        if args.mlflow:
            try:
                import mlflow
                with mlflow.start_run(run_name=name):
                    mlflow.log_param("model", name)
                    if name in ("Ridge", "Lasso"):
                        mlflow.log_param("alpha", 1.0)
                    for metric, value in regression_metrics(y_test, pred).items():
                        mlflow.log_metric(metric, float(value))
            except ImportError as exc:
                raise SystemExit(
                    "MLflow is optional. Install it with: pip install mlflow"
                ) from exc

    results = pd.DataFrame(rows).sort_values("RMSE")
    results.to_csv(OUT / "model_comparison.csv", index=False)
    print("\\nModel comparison (lower error / higher R² is better):")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Plot OLS predictions.
    ols_pred = predictions["LinearRegression"]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_test, ols_pred, alpha=0.7)
    lo = min(float(y_test.min()), float(ols_pred.min()))
    hi = max(float(y_test.max()), float(ols_pred.max()))
    ax.plot([lo, hi], [lo, hi], linestyle="--")
    ax.set(title="Linear Regression: Actual vs Predicted",
           xlabel="Actual target", ylabel="Predicted target")
    fig.tight_layout()
    fig.savefig(OUT / "predicted_vs_actual.png", dpi=160)
    plt.close(fig)

    residuals = y_test.to_numpy() - ols_pred
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(ols_pred, residuals, alpha=0.7)
    ax.axhline(0, linestyle="--")
    ax.set(title="Linear Regression: Residual Plot",
           xlabel="Predicted target", ylabel="Residual (actual - predicted)")
    fig.tight_layout()
    fig.savefig(OUT / "residuals.png", dpi=160)
    plt.close(fig)

    print(f"\\nSaved outputs to: {OUT}")


if __name__ == "__main__":
    main()
