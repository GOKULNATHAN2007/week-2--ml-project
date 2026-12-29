# Week 2 — Supervised Learning (Regression & Classification)

Complete, runnable machine learning project built directly from the requirements in `week 2.pdf` and `practice set.pdf`.

## Requirements Coverage

| Source Document | Requirement | Implementation |
| --- | --- | --- |
| `week 2.pdf` | Topics: Linear Regression, Logistic Regression, Decision Tree, Random Forest | `src/house_price_regression.py`, `src/titanic_classification.py` |
| `week 2.pdf` | Metrics: MSE, R², Confusion Matrix (+ RMSE, MAE, F1, ROC-AUC) | Saved in `outputs/reports/*.json` and `*.csv` |
| `week 2.pdf` | Assignment 1: Build Linear Regression model on housing dataset (predict price) | `src/house_price_regression.py` (`Linear Regression (Core 11)` & `Full Features`) |
| `week 2.pdf` | Assignment 2: Train Logistic Regression on Titanic dataset for survival prediction | `src/titanic_classification.py` |
| `week 2.pdf` | Mini Project 2: "House Price Prediction Model" (Kaggle House Prices) — train Linear Regression, predict prices, evaluate R², plot predicted vs actual | `src/house_price_regression.py` + `outputs/plots/house_price_actual_vs_predicted.png` |
| `practice set.pdf` | Q1: Train a Logistic Regression model on Titanic dataset | `src/titanic_classification.py` |
| `practice set.pdf` | Q2: Create confusion matrix and accuracy score | `outputs/plots/titanic_confusion_matrices.png` + `outputs/reports/titanic_summary.csv` |
| `practice set.pdf` | Q3: Compare `DecisionTreeClassifier` and `KNeighborsClassifier` accuracy | `outputs/plots/titanic_model_comparison.png` + `outputs/reports/titanic_summary.csv` |
| `practice set.pdf` | Q4: Tune `max_depth` of Decision Tree and note difference | `outputs/plots/titanic_dt_max_depth_tuning.png` + `outputs/reports/titanic_dt_max_depth_tuning.csv` |

## Project Structure

```text
week2_ml_project/
├── data/
│   ├── house_prices.csv          # Ames / Kaggle House Prices dataset (2,930 rows x 83 cols)
│   └── titanic.csv               # Kaggle Titanic dataset (891 rows x 12 cols)
├── src/
│   ├── config.py                 # Central paths, feature lists, hyperparameters
│   ├── data_loader.py            # CSV loading + auto-download fallback + validation
│   ├── house_price_regression.py # Assignment 1 & Mini Project 2 pipeline
│   ├── titanic_classification.py # Assignment 2 & Practice Questions 1-4 pipeline
│   └── generate_notebook.py      # Builds the Jupyter notebook
├── notebooks/
│   └── week2_supervised_learning.ipynb
├── outputs/
│   ├── models/                   # Saved joblib pipelines
│   ├── plots/                    # Evaluation charts (PNG)
│   └── reports/                  # JSON & CSV metrics reports
├── main.py                       # One-command runner for the full project
├── predict.py                    # CLI inference for House Price & Titanic models
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# 1. Run with the included virtual environment
.venv/bin/python main.py

# 2. Predict a house price
.venv/bin/python predict.py house --overall-qual 8 --living-area 2200 --bsmt-sf 1100 --garage-cars 2 --year-built 2012

# 3. Predict Titanic survival
.venv/bin/python predict.py titanic --pclass 1 --sex female --age 29 --fare 82.0 --embarked C --title Miss
```
