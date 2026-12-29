"""Generate a clean Jupyter notebook covering all Week 2 requirements."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            """# Week 2 — Supervised Learning (Regression & Classification)

Complete project fulfilling every requirement from **`week 2.pdf`** and **`practice set.pdf`**:

- **Topics Covered:** Linear Regression, Logistic Regression, Decision Tree, Random Forest, KNN, Accuracy Metrics (`MSE`, `RMSE`, `MAE`, `R²`, Confusion Matrix, ROC-AUC)
- **Assignment 1 & Mini Project 2:** House Price Prediction Model (Ames / Kaggle House Prices dataset)
- **Assignment 2:** Logistic Regression on Titanic dataset for survival prediction
- **Practice Questions 1–4:**
  1. Train a Logistic Regression model on the Titanic dataset.
  2. Create Confusion Matrix and Accuracy Score.
  3. Compare `DecisionTreeClassifier` and `KNeighborsClassifier` accuracy.
  4. Tune `max_depth` of `DecisionTreeClassifier` and note the difference."""
        ),
        nbf.v4.new_code_cell(
            """import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_house_prices, load_titanic
from src.house_price_regression import run_house_price_project
from src.titanic_classification import run_titanic_project

sns.set_theme(style="whitegrid")
print("Project root:", ROOT)"""
        ),
        nbf.v4.new_markdown_cell("## 1. Load & Explore Both Datasets"),
        nbf.v4.new_code_cell(
            """house_df = load_house_prices()
titanic_df = load_titanic()

print(f"House Prices shape: {house_df.shape}")
print(f"Titanic shape     : {titanic_df.shape}")
display(titanic_df.head(5))"""
        ),
        nbf.v4.new_markdown_cell(
            """## 2. Assignment 1 & Mini Project 2 — House Price Prediction Model

Trains **Linear Regression (Core 11 & Full Features)**, **Ridge Regression**, **Decision Tree Regressor**, and **Random Forest Regressor**. Evaluates `MSE`, `RMSE`, `MAE`, `R²`, and 5-fold Cross-Validation `R²`."""
        ),
        nbf.v4.new_code_cell(
            """hp_summary = run_house_price_project()
hp_table = pd.read_csv(ROOT / "outputs" / "reports" / "house_price_summary.csv")
print("Best regression model:", hp_summary["best_model"])
display(hp_table)"""
        ),
        nbf.v4.new_markdown_cell("### Predicted vs Actual Values (Mini Project 2)"),
        nbf.v4.new_code_cell(
            """from IPython.display import Image, display
display(Image(filename=str(ROOT / "outputs" / "plots" / "house_price_actual_vs_predicted.png")))"""
        ),
        nbf.v4.new_markdown_cell(
            """## 3. Assignment 2 & Practice Questions 1–4 — Titanic Survival Classification

- **Q1:** Logistic Regression on Titanic
- **Q2:** Confusion Matrix & Accuracy Score
- **Q3:** Compare `DecisionTreeClassifier` and `KNeighborsClassifier`
- **Q4:** Tune `max_depth` of Decision Tree and note difference"""
        ),
        nbf.v4.new_code_cell(
            """ti_summary = run_titanic_project()
ti_table = pd.read_csv(ROOT / "outputs" / "reports" / "titanic_summary.csv")
print("Best classification model:", ti_summary["best_model"])
display(ti_table)"""
        ),
        nbf.v4.new_markdown_cell("### Confusion Matrices (Practice Question 2)"),
        nbf.v4.new_code_cell(
            """display(Image(filename=str(ROOT / "outputs" / "plots" / "titanic_confusion_matrices.png")))"""
        ),
        nbf.v4.new_markdown_cell("### Decision Tree `max_depth` Tuning (Practice Question 4)"),
        nbf.v4.new_code_cell(
            """depth_df = pd.read_csv(ROOT / "outputs" / "reports" / "titanic_dt_max_depth_tuning.csv")
display(depth_df)
print("\\nKey Finding:", ti_summary["decision_tree_tuning_note"])
display(Image(filename=str(ROOT / "outputs" / "plots" / "titanic_dt_max_depth_tuning.png")))"""
        ),
    ]
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    }

    out_path = Path(__file__).resolve().parent.parent / "notebooks" / "week2_supervised_learning.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated notebook: {out_path}")
    return out_path


if __name__ == "__main__":
    build_notebook()
