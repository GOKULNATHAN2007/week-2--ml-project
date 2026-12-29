"""Dataset download and loading utilities with basic validation."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from src.config import (
    HOUSE_ID_COLUMNS,
    HOUSE_PRICES_PATH,
    HOUSE_PRICES_URL,
    HOUSE_TARGET,
    TITANIC_PATH,
    TITANIC_TARGET,
    TITANIC_URL,
    ensure_directories,
)


def _download_if_missing(path: Path, url: str, label: str) -> Path:
    """Download a CSV dataset from a public URL when not already cached locally."""
    ensure_directories()
    if not path.exists():
        print(f"Downloading {label} dataset from {url} ...")
        urllib.request.urlretrieve(url, path)
        print(f"Saved {label} dataset to {path}")
    return path


def load_house_prices() -> pd.DataFrame:
    """Load the Ames / Kaggle House Prices dataset and remove identifier columns."""
    path = _download_if_missing(HOUSE_PRICES_PATH, HOUSE_PRICES_URL, "House Prices")
    df = pd.read_csv(path)
    drop_cols = [c for c in HOUSE_ID_COLUMNS if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    if HOUSE_TARGET not in df.columns:
        raise ValueError(f"Expected target column '{HOUSE_TARGET}' in {path}")
    df = df.dropna(subset=[HOUSE_TARGET]).reset_index(drop=True)
    return df


def load_titanic() -> pd.DataFrame:
    """Load the Titanic survival dataset."""
    path = _download_if_missing(TITANIC_PATH, TITANIC_URL, "Titanic")
    df = pd.read_csv(path)
    if TITANIC_TARGET not in df.columns:
        raise ValueError(f"Expected target column '{TITANIC_TARGET}' in {path}")
    df = df.dropna(subset=[TITANIC_TARGET]).reset_index(drop=True)
    df[TITANIC_TARGET] = df[TITANIC_TARGET].astype(int)
    return df
