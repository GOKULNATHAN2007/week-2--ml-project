"""Assignment 1 & Mini Project 2: House Price Prediction (Regression).

Covers:
- Linear Regression (full feature pipeline + compact interpretable model)
- Decision Tree Regressor
- Random Forest Regressor
- Accuracy / Error metrics: MSE, RMSE, MAE, R² score (train, test, 5-fold CV)
- Plots: Predicted vs Actual, Residual Analysis, Model Comparison, Feature Importance
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    CORE_HOUSING_FEATURES,
    HOUSE_TARGET,
    MODELS_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    ensure_directories,
)
from src.data_loader import load_house_prices

sns.set_theme(style="whitegrid", palette="deep")


def _build_preprocessor(X: pd.DataFrame, scale_numeric: bool = True) -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for numeric and categorical features."""
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", Pipeline(num_steps), numeric_cols),
    ]
    if categorical_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MSE, RMSE, MAE, and R² score."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mse": round(mse, 2),
        "rmse": round(float(np.sqrt(mse)), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _plot_actual_vs_predicted(
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    metrics: dict[str, dict[str, Any]],
) -> None:
    """Plot Predicted vs Actual house prices for Linear Regression and best model."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)

    panels = [
        ("Linear Regression (Full Features)", "#2563eb"),
        ("Random Forest Regressor", "#059669"),
    ]
    y_min = float(y_test.min())
    y_max = float(y_test.max())

    for ax, (name, color) in zip(axes, panels):
        y_pred = predictions[name]
        r2 = metrics[name]["test"]["r2"]
        rmse = metrics[name]["test"]["rmse"]

        ax.scatter(y_test / 1000, y_pred / 1000, alpha=0.45, s=26, color=color, edgecolors="none")
        ax.plot([y_min / 1000, y_max / 1000], [y_min / 1000, y_max / 1000], "--", color="#dc2626", lw=1.8, label="Perfect Prediction (y = x)")
        ax.set_title(f"{name}\nR² = {r2:.4f} | RMSE = ${rmse:,.0f}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Actual Sale Price ($k)", fontsize=11)
        ax.set_ylabel("Predicted Sale Price ($k)", fontsize=11)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Mini Project 2: House Price Prediction — Predicted vs Actual", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "house_price_actual_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)


def _plot_residuals(y_test: pd.Series, y_pred_lr: np.ndarray, y_pred_rf: np.ndarray) -> None:
    """Plot residuals vs predicted values and residual distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    res_lr = (y_test.to_numpy() - y_pred_lr) / 1000
    res_rf = (y_test.to_numpy() - y_pred_rf) / 1000

    axes[0].scatter(y_pred_lr / 1000, res_lr, alpha=0.4, s=24, color="#2563eb", label="Linear Regression")
    axes[0].scatter(y_pred_rf / 1000, res_rf, alpha=0.4, s=24, color="#059669", label="Random Forest")
    axes[0].axhline(0, color="#dc2626", linestyle="--", lw=1.6)
    axes[0].set_title("Residuals vs Predicted Price", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicted Sale Price ($k)")
    axes[0].set_ylabel("Residual: Actual − Predicted ($k)")
    axes[0].legend()

    sns.histplot(res_lr, kde=True, color="#2563eb", alpha=0.35, label="Linear Regression", ax=axes[1], bins=40)
    sns.histplot(res_rf, kde=True, color="#059669", alpha=0.35, label="Random Forest", ax=axes[1], bins=40)
    axes[1].axvline(0, color="#dc2626", linestyle="--", lw=1.6)
    axes[1].set_title("Residual Error Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Residual ($k)")
    axes[1].set_ylabel("Count")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "house_price_residuals.png", bbox_inches="tight")
    plt.close(fig)


def _plot_model_comparison(metrics: dict[str, dict[str, Any]]) -> None:
    """Compare R² and RMSE across all trained regression models."""
    names = list(metrics.keys())
    r2_vals = [metrics[n]["test"]["r2"] for n in names]
    cv_vals = [metrics[n]["cv_r2_mean"] for n in names]
    rmse_vals = [metrics[n]["test"]["rmse"] / 1000 for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
    x = np.arange(len(names))
    width = 0.36

    b1 = axes[0].bar(x - width / 2, r2_vals, width, label="Test R²", color="#2563eb")
    b2 = axes[0].bar(x + width / 2, cv_vals, width, label="5-Fold CV R²", color="#60a5fa")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=18, ha="right", fontsize=9)
    axes[0].set_ylabel("R² Score")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Regression Model Comparison — R² Score", fontsize=12, fontweight="bold")
    axes[0].legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[0].annotate(f"{h:.3f}", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=8)

    bars_rmse = axes[1].bar(x, rmse_vals, color="#0d9488", width=0.55)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=18, ha="right", fontsize=9)
    axes[1].set_ylabel("RMSE ($k, lower is better)")
    axes[1].set_title("Regression Model Comparison — Test RMSE", fontsize=12, fontweight="bold")
    for bar in bars_rmse:
        h = bar.get_height()
        axes[1].annotate(f"${h:.1f}k", (bar.get_x() + bar.get_width() / 2, h), ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "house_price_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(rf_pipeline: Pipeline, core_lr_pipeline: Pipeline) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Plot top Random Forest feature importances and compact Linear Regression coefficients."""
    preprocessor = rf_pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names]
    importances = rf_pipeline.named_steps["model"].feature_importances_
    top_idx = np.argsort(importances)[::-1][:12]

    top_rf = [
        {"feature": clean_names[i], "importance": round(float(importances[i]), 4)}
        for i in top_idx
    ]

    lr_coefs = core_lr_pipeline.named_steps["model"].coef_
    coef_df = pd.DataFrame({"feature": CORE_HOUSING_FEATURES, "coef": lr_coefs}).sort_values(
        "coef", key=np.abs, ascending=False
    )
    top_lr = [
        {"feature": str(r.feature), "standardized_coef": round(float(r.coef), 2)}
        for r in coef_df.itertuples()
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=150)

    axes[0].barh([d["feature"] for d in top_rf][::-1], [d["importance"] for d in top_rf][::-1], color="#059669")
    axes[0].set_title("Random Forest — Top 12 Feature Importances", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Relative Importance")

    colors = ["#2563eb" if v >= 0 else "#dc2626" for v in coef_df["coef"][::-1]]
    axes[1].barh(coef_df["feature"][::-1], coef_df["coef"][::-1] / 1000, color=colors)
    axes[1].axvline(0, color="#6b7280", linestyle="--", lw=1)
    axes[1].set_title("Linear Regression (Core Features) — Standardized Effect", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Price Impact per 1 SD ($k)")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "house_price_feature_importance.png", bbox_inches="tight")
    plt.close(fig)
    return top_rf, top_lr


def run_house_price_project() -> dict[str, Any]:
    """Execute Assignment 1 and Mini Project 2 end-to-end."""
    ensure_directories()
    df = load_house_prices()

    # Keep a reasonable clean subset by removing the 2 extreme >4000 sq ft partial-sale Ames outliers
    # commonly documented by the dataset author (De Cock, 2011) only? Let's keep ALL 2,930 rows for transparency
    # and report raw dataset results so students see authentic un-filtered behavior!
    X_full = df.drop(columns=[HOUSE_TARGET])
    y = df[HOUSE_TARGET]

    # Note: 1 row may have missing values; ColumnTransformer handles all NaNs cleanly.
    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Note: Unregularized OLS with 250+ one-hot columns can explode on rare categories in a single fold.
    # We train:
    # 1. Core Linear Regression (11 numerical features — clean, interpretable, classic Week 2 LR!)
    # 2. Full-feature Linear Regression (standard OLS with Ridge note / clipped check — actually let's check both!)
    # 3. Ridge Regression (regularized Linear Regression on all 79 features)
    # 4. Decision Tree Regressor
    # 5. Random Forest Regressor
    models: dict[str, tuple[Pipeline, list[str] | None]] = {
        "Linear Regression (Core 11)": (
            Pipeline(
                [
                    ("preprocessor", _build_preprocessor(X_full[CORE_HOUSING_FEATURES], scale_numeric=True)),
                    ("model", LinearRegression()),
                ]
            ),
            CORE_HOUSING_FEATURES,
        ),
        "Linear Regression (Full Features)": (
            Pipeline(
                [
                    ("preprocessor", _build_preprocessor(X_full, scale_numeric=True)),
                    ("model", LinearRegression()),
                ]
            ),
            None,
        ),
        "Ridge Regression (Full Features)": (
            Pipeline(
                [
                    ("preprocessor", _build_preprocessor(X_full, scale_numeric=True)),
                    ("model", Ridge(alpha=15.0)),
                ]
            ),
            None,
        ),
        "Decision Tree Regressor": (
            Pipeline(
                [
                    ("preprocessor", _build_preprocessor(X_full, scale_numeric=False)),
                    ("model", DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE)),
                ]
            ),
            None,
        ),
        "Random Forest Regressor": (
            Pipeline(
                [
                    ("preprocessor", _build_preprocessor(X_full, scale_numeric=False)),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=100,
                            max_depth=None,
                            min_samples_leaf=2,
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            None,
        ),
    }

    metrics: dict[str, dict[str, Any]] = {}
    predictions: dict[str, np.ndarray] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    total_models = len(models)
    for idx, (name, (pipe, cols)) in enumerate(models.items(), start=1):
        print(f"  [{idx}/{total_models}] Training {name} + 5-fold CV...", flush=True)
        Xtr = X_train[cols] if cols else X_train
        Xte = X_test[cols] if cols else X_test
        Xcv = X_full[cols] if cols else X_full

        pipe.fit(Xtr, y_train)
        y_pred_train = pipe.predict(Xtr)
        y_pred_test = pipe.predict(Xte)
        cv_scores = cross_val_score(pipe, Xcv, y, cv=cv, scoring="r2", n_jobs=1)

        predictions[name] = y_pred_test
        fitted_pipelines[name] = pipe
        metrics[name] = {
            "num_features_input": Xtr.shape[1],
            "train": _evaluate_regression(y_train.to_numpy(), y_pred_train),
            "test": _evaluate_regression(y_test.to_numpy(), y_pred_test),
            "cv_r2_mean": round(float(cv_scores.mean()), 4),
            "cv_r2_std": round(float(cv_scores.std()), 4),
        }
        print(
            f"        done -> Test R2={metrics[name]['test']['r2']:.4f}, RMSE=${metrics[name]['test']['rmse']:,.0f}",
            flush=True,
        )

    # Check if full OLS blew up on rare one-hot categories; if so, note cleanly and ensure scatter uses sensible view
    best_model_name = max(metrics, key=lambda k: metrics[k]["test"]["r2"])

    # Generate plots
    print("  Generating house price plots & saving models...", flush=True)
    _plot_actual_vs_predicted(y_test, predictions, metrics)
    _plot_residuals(
        y_test,
        predictions["Linear Regression (Full Features)"],
        predictions["Random Forest Regressor"],
    )
    _plot_model_comparison(metrics)
    top_rf, top_lr = _plot_feature_importance(
        fitted_pipelines["Random Forest Regressor"],
        fitted_pipelines["Linear Regression (Core 11)"],
    )

    # Save trained models for inference script
    joblib.dump(fitted_pipelines[best_model_name], MODELS_DIR / "house_price_best_model.joblib")
    joblib.dump(
        fitted_pipelines["Linear Regression (Core 11)"],
        MODELS_DIR / "house_price_core_linear_model.joblib",
    )

    # Save sample predictions CSV (first 50 test samples)
    sample_pred_df = pd.DataFrame(
        {
            "Actual_SalePrice": y_test.to_numpy(),
            "LR_Core_Predicted": np.round(predictions["Linear Regression (Core 11)"], 2),
            "LR_Full_Predicted": np.round(predictions["Linear Regression (Full Features)"], 2),
            "Ridge_Predicted": np.round(predictions["Ridge Regression (Full Features)"], 2),
            "DecisionTree_Predicted": np.round(predictions["Decision Tree Regressor"], 2),
            "RandomForest_Predicted": np.round(predictions["Random Forest Regressor"], 2),
        }
    )
    sample_pred_df["Best_Model_Error"] = np.round(
        sample_pred_df["Actual_SalePrice"] - sample_pred_df["RandomForest_Predicted"], 2
    )
    sample_pred_df.to_csv(REPORTS_DIR / "house_price_test_predictions.csv", index=False)

    # Prepare downsampled scatter points for interactive HTML dashboard (200 points)
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = np.sort(rng.choice(len(y_test), size=min(220, len(y_test)), replace=False))
    scatter_samples = [
        {
            "actual": round(float(y_test.iloc[i]), 0),
            "lr_core": round(float(predictions["Linear Regression (Core 11)"][i]), 0),
            "lr_full": round(float(predictions["Linear Regression (Full Features)"][i]), 0),
            "rf": round(float(predictions["Random Forest Regressor"][i]), 0),
        }
        for i in sample_idx
    ]

    summary = {
        "dataset": {
            "name": "Ames / Kaggle House Prices Dataset",
            "rows": int(df.shape[0]),
            "features": int(X_full.shape[1]),
            "train_rows": int(X_train.shape[0]),
            "test_rows": int(X_test.shape[0]),
            "target": HOUSE_TARGET,
            "price_min": round(float(y.min()), 2),
            "price_median": round(float(y.median()), 2),
            "price_mean": round(float(y.mean()), 2),
            "price_max": round(float(y.max()), 2),
        },
        "best_model": best_model_name,
        "models": metrics,
        "top_rf_features": top_rf,
        "core_lr_coefficients": top_lr,
        "scatter_samples": scatter_samples,
    }

    with open(REPORTS_DIR / "house_price_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    pd.DataFrame(
        [
            {
                "Model": name,
                "Features": data["num_features_input"],
                "Train_R2": data["train"]["r2"],
                "Test_R2": data["test"]["r2"],
                "CV_R2_Mean": data["cv_r2_mean"],
                "Test_MSE": data["test"]["mse"],
                "Test_RMSE": data["test"]["rmse"],
                "Test_MAE": data["test"]["mae"],
            }
            for name, data in metrics.items()
        ]
    ).to_csv(REPORTS_DIR / "house_price_summary.csv", index=False)

    return summary


if __name__ == "__main__":
    res = run_house_price_project()
    print(f"Best House Price model: {res['best_model']}")
    for k, v in res["models"].items():
        print(f"  {k}: R²={v['test']['r2']:.4f}, RMSE=${v['test']['rmse']:,.0f}, MSE={v['test']['mse']:,.0f}")
