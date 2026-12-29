"""Assignment 2 & Practice Set: Titanic Survival Prediction (Classification).

Covers every requirement from week 2.pdf and practice set.pdf:
- Q1 / Assignment 2: Train Logistic Regression on Titanic dataset for survival prediction
- Q2: Create Confusion Matrix and Accuracy Score (plus Precision, Recall, F1, ROC-AUC)
- Q3: Compare DecisionTreeClassifier and KNeighborsClassifier accuracy (+ Logistic & Random Forest)
- Q4: Tune max_depth of Decision Tree and record exact train/test/CV difference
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    DECISION_TREE_DEPTHS,
    KNN_NEIGHBORS_GRID,
    MODELS_DIR,
    PLOTS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    TITANIC_CATEGORICAL_FEATURES,
    TITANIC_NUMERIC_FEATURES,
    TITANIC_TARGET,
    ensure_directories,
)
from src.data_loader import load_titanic

sns.set_theme(style="whitegrid", palette="deep")


def engineer_titanic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create clean, domain-meaningful Titanic features without leaking the target."""
    out = df.copy()
    out["FamilySize"] = out["SibSp"].fillna(0) + out["Parch"].fillna(0) + 1
    out["IsAlone"] = (out["FamilySize"] == 1).astype(int)

    # Extract honorific title (Mr, Mrs, Miss, Master, Rare) from passenger name
    if "Name" in out.columns:
        titles = out["Name"].astype(str).str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
        title_map = {
            "Mr": "Mr",
            "Miss": "Miss",
            "Mlle": "Miss",
            "Ms": "Miss",
            "Mrs": "Mrs",
            "Mme": "Mrs",
            "Master": "Master",
        }
        out["Title"] = titles.map(lambda t: title_map.get(t, "Rare"))
    elif "Title" not in out.columns:
        out["Title"] = "Mr"

    out["Pclass"] = out["Pclass"].astype(str)
    out["Sex"] = out["Sex"].astype(str)
    out["Embarked"] = out["Embarked"].fillna("S").astype(str)
    return out[TITANIC_NUMERIC_FEATURES + TITANIC_CATEGORICAL_FEATURES]


def _build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for Titanic features."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), TITANIC_NUMERIC_FEATURES),
            ("cat", cat_pipe, TITANIC_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, and Confusion Matrix."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "report": classification_report(
            y_true, y_pred, target_names=["Did Not Survive", "Survived"], output_dict=True
        ),
    }


def _plot_confusion_matrices(metrics: dict[str, dict[str, Any]]) -> None:
    """Plot a 2x2 grid of confusion matrices for the four main classifiers."""
    selected = [
        "Logistic Regression",
        "Decision Tree (Default)",
        "K-Nearest Neighbors (k=7)",
        "Random Forest Classifier",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), dpi=150)
    cmaps = ["Blues", "Oranges", "Purples", "Greens"]

    for ax, name, cmap in zip(axes.flat, selected, cmaps):
        cm = np.array(metrics[name]["test"]["confusion_matrix"])
        acc = metrics[name]["test"]["accuracy"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            cbar=False,
            xticklabels=["Predicted 0", "Predicted 1"],
            yticklabels=["Actual 0", "Actual 1"],
            annot_kws={"size": 14, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(f"{name}\nAccuracy: {acc:.2%}", fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")

    fig.suptitle("Titanic Classification — Confusion Matrices", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "titanic_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def _plot_model_comparison(metrics: dict[str, dict[str, Any]]) -> None:
    """Compare Test Accuracy, 5-Fold CV Accuracy, F1, and ROC-AUC across models."""
    names = list(metrics.keys())
    acc_vals = [metrics[n]["test"]["accuracy"] for n in names]
    cv_vals = [metrics[n]["cv_accuracy_mean"] for n in names]
    f1_vals = [metrics[n]["test"]["f1"] for n in names]
    auc_vals = [metrics[n]["test"]["roc_auc"] for n in names]

    x = np.arange(len(names))
    w = 0.2

    fig, ax = plt.subplots(figsize=(13, 6), dpi=150)
    b1 = ax.bar(x - 1.5 * w, acc_vals, w, label="Test Accuracy", color="#2563eb")
    b2 = ax.bar(x - 0.5 * w, cv_vals, w, label="5-Fold CV Accuracy", color="#0ea5e9")
    b3 = ax.bar(x + 0.5 * w, f1_vals, w, label="F1 Score", color="#f59e0b")
    b4 = ax.bar(x + 1.5 * w, auc_vals, w, label="ROC-AUC", color="#059669")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                (bar.get_x() + bar.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=16, ha="right", fontsize=9.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Week 2 Classification Models — Titanic Survival Comparison", fontsize=13, fontweight="bold")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "titanic_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def _plot_dt_max_depth_tuning(depth_results: list[dict[str, Any]], best_depth_label: str) -> None:
    """Plot Train vs Test vs CV accuracy across Decision Tree max_depth values."""
    labels = [r["max_depth_label"] for r in depth_results]
    x = np.arange(len(labels))
    train_acc = [r["train_accuracy"] for r in depth_results]
    test_acc = [r["test_accuracy"] for r in depth_results]
    cv_acc = [r["cv_accuracy_mean"] for r in depth_results]

    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)
    ax.plot(x, train_acc, marker="o", lw=2.2, label="Train Accuracy", color="#ef4444")
    ax.plot(x, test_acc, marker="s", lw=2.2, label="Test Accuracy", color="#2563eb")
    ax.plot(x, cv_acc, marker="^", lw=2.2, linestyle="--", label="5-Fold CV Accuracy", color="#059669")

    best_idx = labels.index(best_depth_label)
    ax.axvline(best_idx, color="#059669", linestyle=":", lw=1.8, alpha=0.8)
    ax.annotate(
        f"Best CV depth = {best_depth_label}\n(CV: {cv_acc[best_idx]:.2%}, Test: {test_acc[best_idx]:.2%})",
        xy=(best_idx, cv_acc[best_idx]),
        xytext=(min(best_idx + 1.2, len(labels) - 3.5), max(cv_acc[best_idx] - 0.12, 0.70)),
        arrowprops={"arrowstyle": "->", "color": "#059669"},
        fontsize=9,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#ecfdf5", "ec": "#059669"},
    )

    ax.fill_between(x, test_acc, train_acc, color="#fecaca", alpha=0.25, label="Overfitting Gap")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.68, 1.02)
    ax.set_xlabel("DecisionTreeClassifier max_depth", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("Practice Q4: Decision Tree max_depth Tuning (Bias–Variance Tradeoff)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "titanic_dt_max_depth_tuning.png", bbox_inches="tight")
    plt.close(fig)


def _plot_roc_curves(roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]]) -> None:
    """Plot ROC curves for all classification models."""
    fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=150)
    palette = ["#2563eb", "#f97316", "#059669", "#7c3aed", "#0d9488"]

    for (name, (fpr, tpr, auc)), color in zip(roc_data.items(), palette):
        ax.plot(fpr, tpr, lw=2.0, color=color, label=f"{name} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "--", color="#6b7280", lw=1.4, label="Random Chance (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("Titanic Classification — ROC Curves", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "titanic_roc_curves.png", bbox_inches="tight")
    plt.close(fig)


def run_titanic_project() -> dict[str, Any]:
    """Execute Assignment 2 and Practice Set Questions 1–4 end-to-end."""
    ensure_directories()
    df_raw = load_titanic()
    X = engineer_titanic_features(df_raw)
    y = df_raw[TITANIC_TARGET].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Practice Question 4: Sweep max_depth on DecisionTreeClassifier
    print("  Tuning Decision Tree max_depth (12 values)...", flush=True)
    depth_results: list[dict[str, Any]] = []
    for depth in DECISION_TREE_DEPTHS:
        dt_pipe = Pipeline(
            [
                ("preprocessor", _build_preprocessor(scale_numeric=False)),
                ("model", DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)),
            ]
        )
        dt_pipe.fit(X_train, y_train)
        train_acc = float(accuracy_score(y_train, dt_pipe.predict(X_train)))
        test_acc = float(accuracy_score(y_test, dt_pipe.predict(X_test)))
        cv_scores = cross_val_score(dt_pipe, X, y, cv=cv, scoring="accuracy", n_jobs=1)
        depth_results.append(
            {
                "max_depth": depth,
                "max_depth_label": "None" if depth is None else str(depth),
                "train_accuracy": round(train_acc, 4),
                "test_accuracy": round(test_acc, 4),
                "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
                "cv_accuracy_std": round(float(cv_scores.std()), 4),
                "overfitting_gap": round(train_acc - test_acc, 4),
            }
        )

    best_depth_entry = max(depth_results, key=lambda r: (r["cv_accuracy_mean"], r["test_accuracy"]))
    best_depth = best_depth_entry["max_depth"]
    best_depth_label = best_depth_entry["max_depth_label"]

    # Bonus: Sweep KNN n_neighbors
    print("  Tuning KNN n_neighbors (6 values)...", flush=True)
    knn_results: list[dict[str, Any]] = []
    for k in KNN_NEIGHBORS_GRID:
        knn_pipe = Pipeline(
            [
                ("preprocessor", _build_preprocessor(scale_numeric=True)),
                ("model", KNeighborsClassifier(n_neighbors=k)),
            ]
        )
        knn_pipe.fit(X_train, y_train)
        cv_scores = cross_val_score(knn_pipe, X, y, cv=cv, scoring="accuracy", n_jobs=1)
        knn_results.append(
            {
                "n_neighbors": k,
                "train_accuracy": round(float(accuracy_score(y_train, knn_pipe.predict(X_train))), 4),
                "test_accuracy": round(float(accuracy_score(y_test, knn_pipe.predict(X_test))), 4),
                "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
            }
        )

    # Core Week 2 Classification Models
    models: dict[str, Pipeline] = {
        "Logistic Regression": Pipeline(
            [
                ("preprocessor", _build_preprocessor(scale_numeric=True)),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree (Default)": Pipeline(
            [
                ("preprocessor", _build_preprocessor(scale_numeric=False)),
                ("model", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ]
        ),
        f"Decision Tree (Tuned d={best_depth_label})": Pipeline(
            [
                ("preprocessor", _build_preprocessor(scale_numeric=False)),
                ("model", DecisionTreeClassifier(max_depth=best_depth, random_state=RANDOM_STATE)),
            ]
        ),
        "K-Nearest Neighbors (k=7)": Pipeline(
            [
                ("preprocessor", _build_preprocessor(scale_numeric=True)),
                ("model", KNeighborsClassifier(n_neighbors=7)),
            ]
        ),
        "Random Forest Classifier": Pipeline(
            [
                ("preprocessor", _build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=150, max_depth=8, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=1
                    ),
                ),
            ]
        ),
    }

    metrics: dict[str, dict[str, Any]] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    total_models = len(models)
    for idx, (name, pipe) in enumerate(models.items(), start=1):
        print(f"  [{idx}/{total_models}] Training {name} + 5-fold CV...", flush=True)
        pipe.fit(X_train, y_train)
        y_pred_train = pipe.predict(X_train)
        y_pred_test = pipe.predict(X_test)
        y_proba_test = pipe.predict_proba(X_test)[:, 1]
        cv_acc = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy", n_jobs=1)

        test_metrics = _compute_classification_metrics(y_test, y_pred_test, y_proba_test)
        train_acc = round(float(accuracy_score(y_train, y_pred_train)), 4)
        fpr, tpr, _ = roc_curve(y_test, y_proba_test)
        roc_data[name] = (fpr, tpr, test_metrics["roc_auc"])
        fitted_pipelines[name] = pipe

        metrics[name] = {
            "train_accuracy": train_acc,
            "cv_accuracy_mean": round(float(cv_acc.mean()), 4),
            "cv_accuracy_std": round(float(cv_acc.std()), 4),
            "overfitting_gap": round(train_acc - test_metrics["accuracy"], 4),
            "test": test_metrics,
        }
        print(
            f"        done -> Test Acc={test_metrics['accuracy']:.2%}, CV={cv_acc.mean():.2%}",
            flush=True,
        )

    best_model_name = max(metrics, key=lambda k: (metrics[k]["cv_accuracy_mean"], metrics[k]["test"]["accuracy"]))

    # Save plots
    print("  Generating Titanic plots & saving models...", flush=True)
    _plot_confusion_matrices(metrics)
    _plot_model_comparison(metrics)
    _plot_dt_max_depth_tuning(depth_results, best_depth_label)
    _plot_roc_curves(roc_data)

    # Save trained models
    joblib.dump(fitted_pipelines[best_model_name], MODELS_DIR / "titanic_best_model.joblib")
    joblib.dump(fitted_pipelines["Logistic Regression"], MODELS_DIR / "titanic_logistic_model.joblib")

    # Compare untuned vs tuned Decision Tree clearly for Practice Question 4
    default_dt = next(r for r in depth_results if r["max_depth"] is None)
    dt_tuning_note = (
        f"Untuned Decision Tree (max_depth=None) achieved {default_dt['train_accuracy']:.2%} train "
        f"vs {default_dt['test_accuracy']:.2%} test ({default_dt['cv_accuracy_mean']:.2%} CV), "
        f"showing an overfitting gap of {default_dt['overfitting_gap']:.2%}. "
        f"Tuning max_depth={best_depth_label} changed test accuracy to {best_depth_entry['test_accuracy']:.2%} "
        f"({(best_depth_entry['test_accuracy'] - default_dt['test_accuracy']) * 100:+.2f} pp), "
        f"CV accuracy to {best_depth_entry['cv_accuracy_mean']:.2%} "
        f"({(best_depth_entry['cv_accuracy_mean'] - default_dt['cv_accuracy_mean']) * 100:+.2f} pp), "
        f"and reduced overfitting gap to {best_depth_entry['overfitting_gap']:.2%}."
    )

    summary = {
        "dataset": {
            "name": "Kaggle Titanic Survival Dataset",
            "rows": int(df_raw.shape[0]),
            "raw_columns": int(df_raw.shape[1]),
            "engineered_features": TITANIC_NUMERIC_FEATURES + TITANIC_CATEGORICAL_FEATURES,
            "train_rows": int(X_train.shape[0]),
            "test_rows": int(X_test.shape[0]),
            "survival_rate": round(float(y.mean()), 4),
            "survived_count": int(y.sum()),
            "not_survived_count": int((1 - y).sum()),
        },
        "best_model": best_model_name,
        "models": metrics,
        "decision_tree_depth_tuning": depth_results,
        "best_decision_tree_depth": best_depth_label,
        "decision_tree_tuning_note": dt_tuning_note,
        "knn_k_tuning": knn_results,
    }

    with open(REPORTS_DIR / "titanic_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    pd.DataFrame(depth_results).to_csv(REPORTS_DIR / "titanic_dt_max_depth_tuning.csv", index=False)
    pd.DataFrame(
        [
            {
                "Model": name,
                "Train_Accuracy": d["train_accuracy"],
                "Test_Accuracy": d["test"]["accuracy"],
                "CV_Accuracy_Mean": d["cv_accuracy_mean"],
                "Precision": d["test"]["precision"],
                "Recall": d["test"]["recall"],
                "F1_Score": d["test"]["f1"],
                "ROC_AUC": d["test"]["roc_auc"],
                "TN": d["test"]["tn"],
                "FP": d["test"]["fp"],
                "FN": d["test"]["fn"],
                "TP": d["test"]["tp"],
            }
            for name, d in metrics.items()
        ]
    ).to_csv(REPORTS_DIR / "titanic_summary.csv", index=False)

    return summary


if __name__ == "__main__":
    res = run_titanic_project()
    print(f"Best Titanic model: {res['best_model']}")
    for k, v in res["models"].items():
        print(f"  {k}: Acc={v['test']['accuracy']:.4f}, CV={v['cv_accuracy_mean']:.4f}, F1={v['test']['f1']:.4f}")
    print("\nQ4 Note:", res["decision_tree_tuning_note"])
