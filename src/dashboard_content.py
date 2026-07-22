"""
Dashboard content — rendered by app.py AFTER a successful login.
Do not run this file directly; run `streamlit run app.py`.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.preprocessing import FEATURE_COLS
from src.train import load_registry as _load_registry

LOG_PATH = ROOT / "monitoring" / "monitoring_log.csv"
REGISTRY_PATH = ROOT / "models" / "registry.json"


def render_dashboard():
    st.title("🏠 House Price Model — Continuous Monitoring Dashboard")
    st.caption(
        "Simulated batches from held-out data (no listing-date field exists in the source "
        "dataset, so this demonstrates the drift-detection logic rather than real-time drift)."
    )

    if not LOG_PATH.exists():
        st.warning("No monitoring log yet. Run `python -m src.monitor` to generate one.")
        return

    log_df = pd.read_csv(LOG_PATH)
    registry = json.loads(REGISTRY_PATH.read_text()) if REGISTRY_PATH.exists() else {"versions": []}

    col1, col2, col3, col4 = st.columns(4)
    latest = log_df.iloc[-1]
    col1.metric("Active model version", latest["active_model_version"])
    col2.metric("Latest batch RMSE", f"NGN {latest['rmse']:,.0f}")
    col3.metric("Latest PSI (town drift)", f"{latest['psi_town']:.3f}")
    col4.metric("Total retrain events", int(log_df["retrain_triggered"].sum()))

    st.divider()

    st.subheader("RMSE per batch")
    fig_rmse = go.Figure()
    fig_rmse.add_trace(go.Scatter(
        x=log_df["batch"], y=log_df["rmse"], mode="lines+markers", name="RMSE (NGN)"
    ))
    retrain_batches = log_df[log_df["retrain_triggered"]]
    if not retrain_batches.empty:
        fig_rmse.add_trace(go.Scatter(
            x=retrain_batches["batch"], y=retrain_batches["rmse"],
            mode="markers", marker=dict(size=14, symbol="star", color="red"),
            name="Retrain triggered",
        ))
    fig_rmse.update_layout(xaxis_title="Batch", yaxis_title="RMSE (NGN)", height=400)
    st.plotly_chart(fig_rmse, use_container_width=True)

    st.subheader("Population Stability Index (town distribution drift)")
    fig_psi = go.Figure()
    fig_psi.add_trace(go.Scatter(
        x=log_df["batch"], y=log_df["psi_town"], mode="lines+markers", name="PSI"
    ))
    fig_psi.add_hline(y=0.2, line_dash="dash", line_color="orange",
                       annotation_text="Retrain threshold (0.2)")
    fig_psi.update_layout(xaxis_title="Batch", yaxis_title="PSI", height=350)
    st.plotly_chart(fig_psi, use_container_width=True)

    with st.expander("Raw monitoring log"):
        st.dataframe(log_df, use_container_width=True)

    with st.expander("Model version history"):
        st.dataframe(pd.DataFrame([
            {
                "version": v["version_id"],
                "trained_at": v["trained_at"],
                "reason": v["reason"],
                "r2": v["metrics"]["r2"],
                "rmse": v["metrics"]["rmse"],
            }
            for v in registry["versions"]
        ]), use_container_width=True)

    st.divider()
    st.subheader("Try a prediction")
    st.caption("Uses the currently active model directly (no API call needed for this demo).")

    _registry = _load_registry()
    _active_entry = next(v for v in _registry["versions"] if v["version_id"] == _registry["active_version"])
    _artifact = joblib.load(ROOT / _active_entry["artifact_path"])

    with st.form("predict_form"):
        c1, c2, c3, c4 = st.columns(4)
        bedrooms = c1.number_input("Bedrooms", 1, 20, 4)
        bathrooms = c2.number_input("Bathrooms", 1, 20, 4)
        toilets = c3.number_input("Toilets", 1, 20, 5)
        parking = c4.number_input("Parking spaces", 0, 20, 2)
        c5, c6, c7 = st.columns(3)
        title = c5.selectbox("Property type", [
            "Detached Duplex", "Terraced Duplexes", "Semi Detached Duplex",
            "Detached Bungalow", "Block of Flats", "Semi Detached Bungalow",
            "Terraced Bungalow",
        ])
        state = c6.selectbox("State", sorted({
            "Abuja", "Lagos", "Edo", "Ogun", "Oyo", "Imo", "Anambara", "Rivers",
            "Enugu", "Kaduna", "Kwara", "Nasarawa", "Abia", "Delta", "Akwa Ibom",
        }))
        town = c7.text_input("Town", "Lekki")
        submitted = st.form_submit_button("Predict price")

    if submitted:
        known_towns = set(_artifact["known_towns"])
        town_bucket = town if town in known_towns else "Other"
        row = pd.DataFrame([{
            "bedrooms": bedrooms, "bathrooms": bathrooms, "toilets": toilets,
            "parking_space": parking, "title": title, "state": state, "town_grouped": town_bucket,
        }])[FEATURE_COLS]
        pred = float(np.expm1(_artifact["pipeline"].predict(row)[0]))
        st.success(f"Predicted price: NGN {pred:,.0f}  (model {_active_entry['version_id']}, town bucket: {town_bucket})")
        if town_bucket == "Other" and town not in known_towns:
            st.info("This town wasn't in the training data — estimate uses the 'Other' bucket and is less reliable.")
