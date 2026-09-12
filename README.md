# House Price Prediction with Continuous Model Monitoring

Student: Bassey Isaac (U/22/CS/0421) | Supervisor: Miss Sadare | OUI

## Structure

```
house_price_project/
├── data/nigerian_house_price_datasets.xlsx   # source data
├── src/
│   ├── preprocessing.py       # shared cleaning/feature-engineering (train & monitor use the same logic)
│   ├── train.py               # trains + versions + saves a model
│   ├── monitor.py             # simulates batches, checks drift/RMSE, retrains when triggered
│   └── views/                 # multi-page Streamlit UI (rendered only after login)
│       ├── common.py          # shared paths + active-model loader
│       ├── overview.py        # Overview page (summary + headline metrics)
│       ├── prediction.py      # Live Prediction page (the prediction form)
│       └── monitoring.py      # Monitoring Dashboard page (RMSE/PSI charts + tables)
├── models/
│   ├── registry.json          # tracks every trained version + which one is active
│   └── model_*.pkl             # versioned model artifacts
├── monitoring/
│   └── monitoring_log.csv     # per-batch RMSE / PSI / retrain history (created on first run)
├── api.py                     # FastAPI prediction endpoint
├── app.py                     # Streamlit entry point: landing -> login -> 3-page navigation
├── auth_config.yaml           # login credentials (DEMO — change before real use)
└── README.md
```

## Setup

```bash
pip install fastapi uvicorn streamlit streamlit-authenticator joblib plotly scikit-learn pandas openpyxl pyyaml
```

## Run order

1. **Train the first model version**
   ```bash
   python -m src.train
   ```
   Creates `models/model_<version>.pkl` and `models/registry.json`.

2. **Run a monitoring cycle** (simulates incoming data in batches, logs drift/RMSE,
   retrains automatically if a threshold is crossed)
   ```bash
   python -m src.monitor
   ```
   Appends to `monitoring/monitoring_log.csv`. Run this again any time to simulate
   another cycle — each run adds new batches and, if the model has drifted, a new
   registered model version.

3. **Serve predictions**
   ```bash
   uvicorn api:app --reload --port 8000
   ```
   - `POST /predict` — returns a predicted price + which model version served it
   - `GET /model-info` — metadata on the currently active model
   - `POST /reload-model` — call this after step 2 retrains, so the API picks up
     the new version without restarting

4. **View the dashboard**
   ```bash
   streamlit run app.py
   ```
   Shows a landing page first, then a login form. **Demo login: username `bassey`,
   password `changeme123`** (defined in `auth_config.yaml`). After signing in you'll
   see the RMSE trend, PSI (drift) trend with the retrain threshold marked, retrain
   events, model version history, and a live "try a prediction" form. A logout
   button is in the sidebar.

   **Before any real demo or deployment, change the credentials:**
   ```bash
   python -c "import streamlit_authenticator as stauth; print(stauth.Hasher.hash('yournewpassword'))"
   ```
   and paste the resulting hash into `auth_config.yaml`, along with a new random
   `cookie.key` value (used to sign the login session cookie).

## Important caveats (state these in the report — don't gloss over them)

- **The dataset has no listing-date field**, so "continuous" monitoring here means
  splitting held-out data into sequential batches to demonstrate the drift-detection
  and retrain LOGIC — not real time-based drift. This is a legitimate and common
  simplification for an academic project, but it should be stated explicitly, not
  implied to be live production behaviour.
- **R² sits around 0.58–0.61** regardless of model choice (Linear Regression, Ridge,
  Random Forest, Gradient Boosting, XGBoost were all tested) — this is a dataset
  ceiling (weak numeric-feature correlation with price, no square footage/land size
  field), not a modelling failure. Frame this as an investigated finding in the
  methodology/discussion chapters.
- **PSI-based drift detection is noisy on small batches** — fewer, larger batches
  give a more stable signal than many small ones. The default in `monitor.py` is
  4 batches; adjust `n_batches` in `run_monitoring_cycle()` if the trigger fires
  too often or too rarely in a demo.
- **The retrain step retrains on the SAME static dataset** each time (there's no new
  ground-truth data source) — in a real production system, retraining would use
  freshly collected labelled data. This is a known limitation to state plainly.
- **The login is a demo-grade access gate, not production security** — credentials
  live in a plaintext-except-hash YAML file, there's no rate limiting or account
  lockout, and the cookie signing key ships with a placeholder value in this repo.
  Fine for a project demo/defense; state this plainly rather than implying it's
  production-ready, and change the default credentials and cookie key before
  showing it to anyone else.
