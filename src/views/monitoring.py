"""
Monitoring Dashboard page — RMSE/PSI trends, retrain-threshold view, and the
raw log + model version history tables.

This is the monitoring half of the original single-page dashboard; the
log-reading and registry-reading logic is unchanged.
"""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.views.common import LOG_PATH, REGISTRY_PATH


def render_monitoring():
    st.title("📊 Monitoring Dashboard")
    st.caption(
        "Simulated batches from held-out data (no listing-date field exists in the source "
        "dataset, so this demonstrates the drift-detection logic rather than real-time drift)."
    )

    if not LOG_PATH.exists():
        st.warning("No monitoring log yet. Run `python -m src.monitor` to generate one.")
        return

    log_df = pd.read_csv(LOG_PATH)
    if log_df.empty:
        st.warning("The monitoring log is empty. Run `python -m src.monitor` to generate batches.")
        return

    registry = json.loads(REGISTRY_PATH.read_text()) if REGISTRY_PATH.exists() else {"versions": []}

    col1, col2, col3, col4 = st.columns(4)
    latest = log_df.iloc[-1]
    col1.metric("Active model version", latest["active_model_version"])
    col2.metric("Latest batch RMSE", f"NGN {latest['rmse']:,.0f}")
    col3.metric("Latest PSI (town drift)", f"{latest['psi_town']:.3f}")
    col4.metric("Total retrain events", int(log_df["retrain_triggered"].sum()))

    if len(log_df) < 2:
        st.info(
            "Only one batch is logged, so the trend lines below will show a single "
            "point. Run `python -m src.monitor` again to add more batches."
        )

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
