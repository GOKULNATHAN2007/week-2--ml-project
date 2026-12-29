"""Unified entry point for the complete Week 2 Supervised Learning project."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import REPORTS_DIR, ensure_directories
from src.house_price_regression import run_house_price_project
from src.titanic_classification import run_titanic_project


def _print_banner(title: str) -> None:
    print("\n" + "=" * 78, flush=True)
    print(f"  {title}", flush=True)
    print("=" * 78, flush=True)


def main() -> None:
    ensure_directories()

    _print_banner("PART 1: HOUSE PRICE PREDICTION (Assignment 1 & Mini Project 2)")
    hp = run_house_price_project()
    ds_hp = hp["dataset"]
    print(
        f"Dataset: {ds_hp['name']} | {ds_hp['rows']} rows x {ds_hp['features']} features "
        f"(Train: {ds_hp['train_rows']}, Test: {ds_hp['test_rows']})"
    )
    print(
        f"SalePrice range: ${ds_hp['price_min']:,.0f} – ${ds_hp['price_max']:,.0f} "
        f"(Median: ${ds_hp['price_median']:,.0f}, Mean: ${ds_hp['price_mean']:,.0f})\n"
    )
    print(f"{'Model':<36} {'Test R²':>8} {'CV R²':>8} {'RMSE ($)':>12} {'MAE ($)':>11} {'MSE':>16}")
    print("-" * 96)
    for name, m in hp["models"].items():
        print(
            f"{name:<36} {m['test']['r2']:>8.4f} {m['cv_r2_mean']:>8.4f} "
            f"{m['test']['rmse']:>12,.0f} {m['test']['mae']:>11,.0f} {m['test']['mse']:>16,.0f}"
        )
    print(f"\nBest Regression Model: {hp['best_model']}")

    _print_banner("PART 2: TITANIC SURVIVAL CLASSIFICATION (Assignment 2 & Practice Set Q1-Q4)")
    ti = run_titanic_project()
    ds_ti = ti["dataset"]
    print(
        f"Dataset: {ds_ti['name']} | {ds_ti['rows']} rows "
        f"(Train: {ds_ti['train_rows']}, Test: {ds_ti['test_rows']}, "
        f"Survival rate: {ds_ti['survival_rate']:.2%})\n"
    )
    print(f"{'Model':<32} {'Train':>8} {'Test Acc':>9} {'CV Acc':>8} {'F1':>7} {'AUC':>7}  Confusion Matrix")
    print("-" * 96)
    for name, m in ti["models"].items():
        cm = m["test"]["confusion_matrix"]
        print(
            f"{name:<32} {m['train_accuracy']:>8.2%} {m['test']['accuracy']:>9.2%} "
            f"{m['cv_accuracy_mean']:>8.2%} {m['test']['f1']:>7.3f} {m['test']['roc_auc']:>7.3f}  {cm}"
        )

    print("\nPractice Q4 — Decision Tree max_depth Tuning:")
    print(f"{'max_depth':>10} {'Train Acc':>10} {'Test Acc':>10} {'CV Acc':>10} {'Gap':>9}")
    print("-" * 55)
    for row in ti["decision_tree_depth_tuning"]:
        print(
            f"{row['max_depth_label']:>10} {row['train_accuracy']:>10.2%} "
            f"{row['test_accuracy']:>10.2%} {row['cv_accuracy_mean']:>10.2%} {row['overfitting_gap']:>9.2%}"
        )
    print(f"\nInsight: {ti['decision_tree_tuning_note']}")
    print(f"Best Classification Model: {ti['best_model']}")

    combined = {"house_prices": hp, "titanic": ti}
    with open(REPORTS_DIR / "week2_full_report.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    _print_banner("ALL OUTPUTS GENERATED SUCCESSFULLY")
    print("Reports : outputs/reports/")
    print("Plots   : outputs/plots/")
    print("Models  : outputs/models/")


if __name__ == "__main__":
    main()
