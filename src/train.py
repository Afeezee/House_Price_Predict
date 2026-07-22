"""
Trains the linear regression model (the project's core model) and saves
a timestamped, versioned artifact. Each run appends to models/registry.json
so the API and dashboard can always find the current active model, and so
the monitoring framework has something concrete to swap in on retrain.

Run: python -m src.train
(from the house_price_project/ directory)
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.preprocessing import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    NUMERIC_COLS,
    prepare_training_data,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "nigerian_house_price_datasets.xlsx"
MODELS_DIR = ROOT / "models"
REGISTRY_PATH = MODELS_DIR / "registry.json"
RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS)],
        remainder="passthrough",
    )
    return Pipeline([("prep", pre), ("model", LinearRegression())])


def load_registry() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text())
    return {"versions": [], "active_version": None}


def save_registry(registry: dict) -> None:
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2))


def train(reason: str = "manual") -> dict:
    """Fits a fresh model, saves it, and registers it as the active version.
    Returns the registry entry for the new version."""
    MODELS_DIR.mkdir(exist_ok=True)

    df, known_towns = prepare_training_data(str(DATA_PATH))
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE,
        stratify=df["state"].where(df["state"].map(df["state"].value_counts()) >= 2, "rare"),
    )

    X_train, y_train = train_df[FEATURE_COLS], train_df["log_price"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["log_price"]

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    pred = np.expm1(pipe.predict(X_test))
    actual = np.expm1(y_test)
    metrics = {
        "rmse": float(mean_squared_error(actual, pred) ** 0.5),
        "mae": float(mean_absolute_error(actual, pred)),
        "r2": float(r2_score(actual, pred)),
    }

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version_id = f"v_{timestamp}"
    artifact_path = MODELS_DIR / f"model_{version_id}.pkl"

    joblib.dump(
        {"pipeline": pipe, "known_towns": sorted(known_towns), "feature_cols": FEATURE_COLS},
        artifact_path,
    )

    registry = load_registry()
    entry = {
        "version_id": version_id,
        "artifact_path": str(artifact_path.relative_to(ROOT)),
        "trained_at": timestamp,
        "reason": reason,
        "metrics": metrics,
        "n_train_rows": len(train_df),
        "n_test_rows": len(test_df),
    }
    registry["versions"].append(entry)
    registry["active_version"] = version_id
    save_registry(registry)

    print(f"Trained {version_id} | RMSE=NGN {metrics['rmse']:,.0f} | R2={metrics['r2']:.3f}")
    print(f"Saved to {artifact_path}")
    return entry


if __name__ == "__main__":
    train(reason="manual")
