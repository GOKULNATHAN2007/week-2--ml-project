"""Central configuration for the Week 2 Supervised Learning project."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "reports"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

HOUSE_PRICES_PATH = DATA_DIR / "house_prices.csv"
TITANIC_PATH = DATA_DIR / "titanic.csv"

HOUSE_PRICES_URL = (
    "https://raw.githubusercontent.com/wblakecannon/ames/master/data/housing.csv"
)
TITANIC_URL = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Compact, human-friendly features used by the interactive house price predictor
CORE_HOUSING_FEATURES = [
    "Overall Qual",
    "Gr Liv Area",
    "Total Bsmt SF",
    "Garage Cars",
    "Garage Area",
    "Full Bath",
    "Year Built",
    "Year Remod/Add",
    "TotRms AbvGrd",
    "Fireplaces",
    "Lot Area",
]

# Columns dropped before modeling House Prices
HOUSE_ID_COLUMNS = ["Unnamed: 0", "Order", "PID"]
HOUSE_TARGET = "SalePrice"

# Titanic target & feature setup
TITANIC_TARGET = "Survived"
TITANIC_NUMERIC_FEATURES = ["Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone"]
TITANIC_CATEGORICAL_FEATURES = ["Pclass", "Sex", "Embarked", "Title"]

# Decision Tree max_depth sweep for Practice Question 4
DECISION_TREE_DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, None]
KNN_NEIGHBORS_GRID = [3, 5, 7, 9, 11, 15]


def ensure_directories() -> None:
    """Create all output directories if they do not exist."""
    for directory in (DATA_DIR, MODELS_DIR, PLOTS_DIR, REPORTS_DIR, NOTEBOOKS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
