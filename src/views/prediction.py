"""
Live Prediction page — the prediction form on its own, given room to breathe.

Prediction logic is unchanged from the original dashboard: the currently
active model artifact is loaded, the input row is bucketed against the model's
known towns, and the log-price prediction is inverted with expm1().
"""

import numpy as np
import pandas as pd
import streamlit as st

from src.preprocessing import FEATURE_COLS
from src.views.common import load_active_model


def render_prediction():
    st.title("🔮 Live Prediction")
    st.caption("Uses the currently active model directly (no API call needed for this demo).")

    _registry, active_entry, artifact = load_active_model()
    known_towns = set(artifact["known_towns"])

    st.info(f"Active model: **{active_entry['version_id']}** — enter property details below.")

    with st.form("predict_form"):
        st.markdown("##### Property details")
        c1, c2, c3, c4 = st.columns(4)
        bedrooms = c1.number_input("Bedrooms", 1, 20, 4)
        bathrooms = c2.number_input("Bathrooms", 1, 20, 4)
        toilets = c3.number_input("Toilets", 1, 20, 5)
        parking = c4.number_input("Parking spaces", 0, 20, 2)

        st.markdown("##### Location & type")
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

        submitted = st.form_submit_button("Predict price", type="primary", use_container_width=True)

    if submitted:
        town_bucket = town if town in known_towns else "Other"
        row = pd.DataFrame([{
            "bedrooms": bedrooms, "bathrooms": bathrooms, "toilets": toilets,
            "parking_space": parking, "title": title, "state": state, "town_grouped": town_bucket,
        }])[FEATURE_COLS]
        pred = float(np.expm1(artifact["pipeline"].predict(row)[0]))

        st.divider()
        r1, r2 = st.columns([2, 1])
        with r1:
            st.markdown("##### Predicted price")
            st.markdown(
                f"<div style='font-size:2.4rem; font-weight:700; color:#0b7a3b;'>"
                f"NGN {pred:,.0f}</div>",
                unsafe_allow_html=True,
            )
        with r2:
            st.metric("Model version", active_entry["version_id"])
            st.metric("Town bucket used", town_bucket)

        if town_bucket == "Other" and town not in known_towns:
            st.info(
                "This town wasn't in the training data — the estimate uses the "
                "'Other' bucket and is less reliable."
            )
