"""CLI prediction script using saved Week 2 regression and classification models.

Examples:
    python predict.py house --overall-qual 7 --living-area 1850 --bsmt-sf 950 --garage-cars 2 --year-built 2005
    python predict.py titanic --pclass 1 --sex female --age 29 --fare 82.0 --embarked C --title Miss
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import CORE_HOUSING_FEATURES, MODELS_DIR
from src.titanic_classification import engineer_titanic_features


def predict_house(args: argparse.Namespace) -> None:
    model_path = MODELS_DIR / "house_price_core_linear_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run 'python main.py' first.")

    model = joblib.load(model_path)
    sample = pd.DataFrame(
        [
            {
                "Overall Qual": args.overall_qual,
                "Gr Liv Area": args.living_area,
                "Total Bsmt SF": args.bsmt_sf,
                "Garage Cars": args.garage_cars,
                "Garage Area": args.garage_area,
                "Full Bath": args.full_bath,
                "Year Built": args.year_built,
                "Year Remod/Add": args.year_remod,
                "TotRms AbvGrd": args.total_rooms,
                "Fireplaces": args.fireplaces,
                "Lot Area": args.lot_area,
            }
        ]
    )[CORE_HOUSING_FEATURES]

    predicted_price = float(model.predict(sample)[0])
    print("\nHouse Price Prediction (Linear Regression Core Model)")
    print("-" * 52)
    for k, v in sample.iloc[0].items():
        print(f"  {k:<18}: {v}")
    print("-" * 52)
    print(f"  Predicted SalePrice: ${predicted_price:,.2f}\n")


def predict_titanic(args: argparse.Namespace) -> None:
    model_path = MODELS_DIR / "titanic_best_model.joblib"
    lr_path = MODELS_DIR / "titanic_logistic_model.joblib"
    if not model_path.exists() or not lr_path.exists():
        raise FileNotFoundError("Models not found. Run 'python main.py' first.")

    raw = pd.DataFrame(
        [
            {
                "Pclass": args.pclass,
                "Name": f"Passenger, {args.title}. Sample",
                "Sex": args.sex,
                "Age": args.age,
                "SibSp": args.sibsp,
                "Parch": args.parch,
                "Fare": args.fare,
                "Embarked": args.embarked,
            }
        ]
    )
    features = engineer_titanic_features(raw)

    best_model = joblib.load(model_path)
    lr_model = joblib.load(lr_path)

    best_prob = float(best_model.predict_proba(features)[0][1])
    lr_prob = float(lr_model.predict_proba(features)[0][1])
    label = "SURVIVED (1)" if best_prob >= 0.5 else "DID NOT SURVIVE (0)"

    print("\nTitanic Survival Prediction")
    print("-" * 46)
    print(f"  Passenger Profile      : Class {args.pclass}, {args.sex}, age {args.age}, fare ${args.fare:.2f}")
    print(f"  Family / Port / Title  : SibSp={args.sibsp}, Parch={args.parch}, Embarked={args.embarked}, Title={args.title}")
    print("-" * 46)
    print(f"  Logistic Regression P  : {lr_prob:.2%}")
    print(f"  Best Model P(Survived) : {best_prob:.2%} -> {label}\n")


def _ask_number(prompt: str, default: float, cast=float):
    raw = input(f"  {prompt} [{default}]: ").strip()
    if not raw:
        return cast(default)
    return cast(raw)


def _ask_choice(prompt: str, choices: list[str], default: str) -> str:
    raw = input(f"  {prompt} ({'/'.join(choices)}) [{default}]: ").strip()
    if not raw:
        return default
    for choice in choices:
        if raw.lower() == choice.lower():
            return choice
    print(f"    Invalid choice '{raw}', using default '{default}'.")
    return default


def run_interactive() -> None:
    """Friendly interactive menu for IDLE / double-click runs without CLI flags."""
    print("\nWeek 2 ML Predictor — Interactive Mode")
    print("=" * 42)
    print("  1. Predict House Price (custom input)")
    print("  2. Predict Titanic Survival (custom input)")
    print("  3. Run Quick Demo Predictions (both models)")
    choice = input("Choose an option (1/2/3) [3]: ").strip() or "3"

    if choice == "1":
        print("\nEnter house details (press Enter to use default):")
        ns = argparse.Namespace(
            overall_qual=_ask_number("Overall Quality (1-10)", 7, int),
            living_area=_ask_number("Living Area (sq ft)", 1850, float),
            bsmt_sf=_ask_number("Basement Area (sq ft)", 950, float),
            garage_cars=_ask_number("Garage Cars (0-4)", 2, int),
            garage_area=_ask_number("Garage Area (sq ft)", 520, float),
            full_bath=_ask_number("Full Bathrooms", 2, int),
            year_built=_ask_number("Year Built", 2005, int),
            year_remod=_ask_number("Year Remodeled", 2008, int),
            total_rooms=_ask_number("Total Rooms Above Ground", 7, int),
            fireplaces=_ask_number("Fireplaces", 1, int),
            lot_area=_ask_number("Lot Area (sq ft)", 9800, float),
        )
        predict_house(ns)
    elif choice == "2":
        print("\nEnter passenger details (press Enter to use default):")
        ns = argparse.Namespace(
            pclass=_ask_number("Passenger Class (1/2/3)", 1, int),
            sex=_ask_choice("Sex", ["male", "female"], "female"),
            age=_ask_number("Age", 29, float),
            sibsp=_ask_number("Siblings/Spouses Aboard", 0, int),
            parch=_ask_number("Parents/Children Aboard", 0, int),
            fare=_ask_number("Ticket Fare ($)", 82.0, float),
            embarked=_ask_choice("Embarked Port", ["S", "C", "Q"], "C"),
            title=_ask_choice("Title", ["Mr", "Mrs", "Miss", "Master", "Rare"], "Miss"),
        )
        predict_titanic(ns)
    else:
        print("\nRunning sample demo predictions...")
        predict_house(
            argparse.Namespace(
                overall_qual=8,
                living_area=2200,
                bsmt_sf=1100,
                garage_cars=2,
                garage_area=520,
                full_bath=2,
                year_built=2012,
                year_remod=2008,
                total_rooms=7,
                fireplaces=1,
                lot_area=9800,
            )
        )
        predict_titanic(
            argparse.Namespace(
                pclass=1, sex="female", age=29, sibsp=0, parch=0, fare=82.0, embarked="C", title="Miss"
            )
        )
        predict_titanic(
            argparse.Namespace(
                pclass=3, sex="male", age=34, sibsp=0, parch=0, fare=7.89, embarked="S", title="Mr"
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with Week 2 trained ML models.")
    subparsers = parser.add_subparsers(dest="task", required=False)

    hp = subparsers.add_parser("house", help="Predict house SalePrice.")
    hp.add_argument("--overall-qual", type=int, default=7)
    hp.add_argument("--living-area", type=float, default=1850)
    hp.add_argument("--bsmt-sf", type=float, default=950)
    hp.add_argument("--garage-cars", type=int, default=2)
    hp.add_argument("--garage-area", type=float, default=520)
    hp.add_argument("--full-bath", type=int, default=2)
    hp.add_argument("--year-built", type=int, default=2005)
    hp.add_argument("--year-remod", type=int, default=2008)
    hp.add_argument("--total-rooms", type=int, default=7)
    hp.add_argument("--fireplaces", type=int, default=1)
    hp.add_argument("--lot-area", type=float, default=9800)
    hp.set_defaults(func=predict_house)

    ti = subparsers.add_parser("titanic", help="Predict Titanic passenger survival.")
    ti.add_argument("--pclass", type=int, choices=[1, 2, 3], default=1)
    ti.add_argument("--sex", choices=["male", "female"], default="female")
    ti.add_argument("--age", type=float, default=29)
    ti.add_argument("--sibsp", type=int, default=0)
    ti.add_argument("--parch", type=int, default=0)
    ti.add_argument("--fare", type=float, default=82.0)
    ti.add_argument("--embarked", choices=["S", "C", "Q"], default="C")
    ti.add_argument("--title", choices=["Mr", "Mrs", "Miss", "Master", "Rare"], default="Miss")
    ti.set_defaults(func=predict_titanic)

    args = parser.parse_args()
    if args.task is None:
        run_interactive()
    else:
        args.func(args)


if __name__ == "__main__":
    main()
