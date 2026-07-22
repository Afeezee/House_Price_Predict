"""
Main entry point for the app: landing page -> login -> dashboard.

Run: streamlit run app.py

Default demo login: username "bassey", password "changeme123"
(defined in auth_config.yaml — change before any real deployment or demo)
"""

import sys
from pathlib import Path

import streamlit as st
import streamlit_authenticator as stauth
import yaml
from yaml.loader import SafeLoader

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))
from src.dashboard_content import render_dashboard

st.set_page_config(page_title="House Price Monitor", page_icon="🏠", layout="wide")

with open(ROOT / "auth_config.yaml") as f:
    config = yaml.load(f, Loader=SafeLoader)

authenticator = stauth.Authenticate(
    config["credentials"],
    config["cookie"]["name"],
    config["cookie"]["key"],
    config["cookie"]["expiry_days"],
)


def render_landing():
    st.markdown(
        """
        <div style="text-align:center; padding: 2rem 0 1rem 0;">
            <h1>🏠 Nigerian House Price Prediction</h1>
            <h4 style="font-weight:400; color:#666;">
                with a Continuous Model Monitoring Framework
            </h4>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        st.markdown(
            """
            This system predicts house prices across Nigerian states using a
            linear regression model, and continuously monitors that model for
            data drift and performance degradation — automatically retraining
            when predefined thresholds are crossed.

            **What you'll find inside:**
            - 📊 A live monitoring dashboard (RMSE and drift trends per batch)
            - 🔁 A model version history with retrain events
            - 🔮 A prediction form using the currently active model

            Sign in below to continue.
            """
        )
        st.divider()
        authenticator.login()

        if st.session_state.get("authentication_status") is False:
            st.error("Username or password is incorrect.")
        elif st.session_state.get("authentication_status") is None:
            st.info("Enter your credentials to continue. (Demo: bassey / changeme123)")


def main():
    if st.session_state.get("authentication_status"):
        with st.sidebar:
            st.write(f"Signed in as **{st.session_state.get('name')}**")
            authenticator.logout("Log out", "sidebar")
        render_dashboard()
    else:
        render_landing()


if __name__ == "__main__":
    main()
