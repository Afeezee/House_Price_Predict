"""
Simulates continuous monitoring in batches (see caveat below), computes a
drift score (PSI on town distribution) and rolling RMSE per batch, and
ACTUALLY retrains + swaps the active model when a trigger fires — rather
than just printing a flag.

CAVEAT (state this in the report): this dataset has no listing date, so
"continuous" monitoring here means splitting held-out data into
sequential batches to demonstrate the drift-detection and retrain LOGIC,
not real time-based drift. Say so explicitly if presenting this.

Run: python -m src.monitor
"""

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.preprocessing import FEATURE_COLS, prepare_inference_data, prepare_training_data
from src.train import MODELS_DIR, REGISTRY_PATH, load_registry, train

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "nigerian_house_price_datasets.xlsx"
MONITOR_LOG_PATH = ROOT / "monitoring" / "monitoring_log.csv"
RANDOM_STATE = 42

PSI_TRIGGER = 0.2
RMSE_PCT_TRIGGER = 0.20


def psi(expected: pd.Series, actual: pd.Series) -> float:
    all_cats = set(expected.unique()) | set(actual.unique())
    exp_pct = expected.value_counts(normalize=True).reindex(all_cats, fill_value=1e-4)
    act_pct = actual.value_counts(normalize=True).reindex(all_cats, fill_value=1e-4)
    return float(((act_pct - exp_pct) * np.log(act_pct / exp_pct)).sum())


def load_active_model():
    registry = load_registry()
    if registry["active_version"] is None:
        raise RuntimeError("No trained model found — run `python -m src.train` first.")
    entry = next(v for v in registry["versions"] if v["version_id"] == registry["active_version"])
    artifact = joblib.load(ROOT / entry["artifact_path"])
    return artifact, entry


def append_log(row: dict) -> None:
    MONITOR_LOG_PATH.parent.mkdir(exist_ok=True)
    is_new = not MONITOR_LOG_PATH.exists()
    with open(MONITOR_LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def run_monitoring_cycle(n_batches: int = 4):
    df, known_towns = prepare_training_data(str(DATA_PATH))
    # Hold out a chunk to act as "new incoming data" for the simulation
    shuffled = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    batch_indices = np.array_split(np.arange(len(shuffled)), n_batches)

    artifact, active_entry = load_active_model()
    baseline_rmse = active_entry["metrics"]["rmse"]

    for i, idx in enumerate(batch_indices, start=1):
        batch = shuffled.iloc[idx]
        reference_towns = shuffled.drop(index=shuffled.index[idx])["town_grouped"]  # everything but this batch
        X_batch = batch[FEATURE_COLS]
        pred = np.expm1(artifact["pipeline"].predict(X_batch))
        actual = batch["price"]
        rmse = float(mean_squared_error(actual, pred) ** 0.5)
        drift_score = psi(reference_towns, batch["town_grouped"])
        rmse_change = (rmse - baseline_rmse) / baseline_rmse

        retrain_triggered = (drift_score > PSI_TRIGGER) or (rmse_change > RMSE_PCT_TRIGGER)

        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "batch": i,
            "n_rows": len(batch),
            "rmse": round(rmse, 2),
            "psi_town": round(drift_score, 4),
            "rmse_pct_change_vs_baseline": round(rmse_change, 4),
            "retrain_triggered": retrain_triggered,
            "active_model_version": active_entry["version_id"],
        }

        if retrain_triggered:
            print(f"Batch {i}: drift/RMSE threshold exceeded — retraining...")
            new_entry = train(reason=f"auto-retrain triggered at batch {i}")
            artifact, active_entry = load_active_model()
            baseline_rmse = active_entry["metrics"]["rmse"]
            row["new_model_version"] = new_entry["version_id"]
        else:
            row["new_model_version"] = ""

        append_log(row)
        print(f"Batch {i}: RMSE=NGN {rmse:,.0f} | PSI={drift_score:.3f} "
              f"| retrain={retrain_triggered} | active model={active_entry['version_id']}")


if __name__ == "__main__":
    run_monitoring_cycle()
