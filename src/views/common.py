"""
Shared paths and loaders used by more than one page view.

Centralised here so every page reads the SAME monitoring log, registry, and
active-model artifact — the underlying prediction / monitoring / registry
logic is unchanged from the original single-page dashboard.
"""

import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from src.train import load_registry  # noqa: E402  (path set up above)

LOG_PATH = ROOT / "monitoring" / "monitoring_log.csv"
REGISTRY_PATH = ROOT / "models" / "registry.json"


def load_active_model():
    """Return (registry, active_entry, artifact) for the currently active model.

    Mirrors the loading the original dashboard did inline, so behaviour is
    identical — the active model is whatever registry.json points to.
    """
    registry = load_registry()
    active_entry = next(
        v for v in registry["versions"] if v["version_id"] == registry["active_version"]
    )
    artifact = joblib.load(ROOT / active_entry["artifact_path"])
    return registry, active_entry, artifact
