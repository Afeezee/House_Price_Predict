"""
Overview page — the presentation-friendly landing/summary shown first.

Goal: a clean, high-signal snapshot of the whole system in the first few
seconds of the demo — project title, one-paragraph description, headline
model metrics, and a data -> model -> monitoring "how this works" strip.
"""

import streamlit as st

from src.views.common import load_active_model


def _step_card(icon: str, title: str, body: str) -> str:
    return f"""
        <div style="background:#f7f9fc; border:1px solid #e6ebf2; border-radius:12px;
                    padding:1.1rem 1.2rem; height:100%;">
            <div style="font-size:1.9rem; line-height:1;">{icon}</div>
            <div style="font-weight:600; margin-top:.5rem;">{title}</div>
            <div style="color:#5a6472; font-size:.9rem; margin-top:.35rem;">{body}</div>
        </div>
    """


def render_overview():
    st.title("🏠 Nigerian House Price Prediction")
    st.markdown(
        "#### with a Continuous Model Monitoring Framework",
        help=None,
    )
    st.write(
        "This system predicts house prices across Nigerian states using a linear "
        "regression model, and continuously monitors that model for data drift and "
        "performance degradation — automatically retraining when predefined "
        "thresholds are crossed. Use the sidebar to move between the live prediction "
        "tool and the monitoring dashboard."
    )

    st.divider()

    registry, active_entry, _ = load_active_model()
    metrics = active_entry["metrics"]

    st.subheader("System at a glance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active model version", active_entry["version_id"])
    c2.metric("R² (test)", f"{metrics['r2']:.3f}")
    c3.metric("RMSE (test)", f"NGN {metrics['rmse']:,.0f}")
    c4.metric("MAE (test)", f"NGN {metrics['mae']:,.0f}")

    st.caption(
        f"Trained on {active_entry['n_train_rows']:,} rows · "
        f"evaluated on {active_entry['n_test_rows']:,} held-out rows · "
        f"{len(registry['versions'])} model version(s) in the registry."
    )

    st.divider()

    st.subheader("How this works")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            _step_card(
                "📥", "1 · Data",
                "Nigerian listings are cleaned, outliers trimmed, and rare towns "
                "bucketed — the same steps at train and inference time.",
            ),
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            _step_card(
                "🧠", "2 · Model",
                "A linear regression pipeline is trained on log-prices and saved "
                "as a versioned, timestamped artifact in the registry.",
            ),
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            _step_card(
                "📈", "3 · Monitoring",
                "Each incoming batch is scored for RMSE and town-distribution "
                "drift (PSI); crossing a threshold triggers an automatic retrain.",
            ),
            unsafe_allow_html=True,
        )
