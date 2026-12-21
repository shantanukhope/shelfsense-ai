# ShelfSense AI — Store Demand Forecasting & Inventory Intelligence

[![Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Community%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://your-shelfsense-ai-app.streamlit.app)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM 4.7](https://img.shields.io/badge/LightGBM-4.7.0-02569B)](https://lightgbm.readthedocs.io/)

## Problem Statement

Traditional retail forecasting demos output a single point estimate (`mean` sales), which leaves store managers blind to demand volatility and stockout risk. **ShelfSense AI** solves this end-to-end by combining **probabilistic quantile forecasting (P10 / P50 / P90)** with **inventory optimization** (Safety Stock, Reorder Point, Days of Supply) and an interactive **"What-If" scenario simulator** in a cloud-ready Python web application.

## Architecture

```mermaid
flowchart LR
    A["Synthetic Generator / Custom CSV<br/>(data_generator.py)"] --> B["Leak-Free Feature Pipeline<br/>.shift(1) + Lags + Cyclical<br/>(features.py)"]
    B --> C["3x LightGBM Quantile Models<br/>P10 / P50 / P90<br/>(model.py)"]
    C --> D["Inventory Optimization Engine<br/>Safety Stock, ROP, Risk<br/>(inventory.py)"]
    C --> E["Streamlit 5-Tab Dashboard<br/>Plotly + What-If Simulator<br/>(app.py)"]
    D --> E
```

## Key Engineering Decisions

1. **Probabilistic Quantile Regression (P10 / P50 / P90):**
   Instead of a single MSE point forecast, three `LGBMRegressor(objective="quantile")` models (`alpha=0.1, 0.5, 0.9`) predict conservative, expected, and peak-surge demand. The `P90 - P10` spread directly informs Safety Stock under demand uncertainty.
2. **Strict Leakage Prevention & Chronological Validation:**
   All rolling windows (`rolling_mean_7`, `rolling_std_7`, `rolling_mean_14`, `rolling_mean_28`, `rolling_std_28`) are computed on `.shift(1)` before aggregation, and models are evaluated on a strict time-based holdout split (never random shuffling).
3. **WAPE over MAPE for Retail Zero-Sales Days:**
   Retail Store-SKU series contain zero-sales days (stockouts or quiet weekdays) where MAPE divides by zero. Weighted Absolute Percentage Error ($\text{WAPE} = \frac{\sum |y - \hat{y}|}{\sum y}$) weights errors by unit volume and remains finite and interpretable.
4. **Zero-Crash Cloud Boot & Caching:**
   `@st.cache_data` caches dataset loading and batched forecasts, `@st.cache_resource` caches LightGBM model artifacts, and `load_or_train_models()` automatically trains a fast baseline if `models/` does not exist on first boot.

## Project Structure

```text
shelfsense-ai/
├── app.py               # 5-tab Streamlit dashboard
├── data_generator.py    # 2-year synthetic retail dataset + CSV schema validator
├── features.py          # Leak-free lags, shifted rolling stats, cyclical encodings
├── model.py             # P10/P50/P90 LightGBM training, metrics, batched forecasting
├── inventory.py         # Safety Stock, Reorder Point, Days of Supply, Risk status
├── requirements.txt     # Pinned lightweight dependencies for Streamlit Cloud
├── .gitignore
└── README.md
```

## Local Setup

```bash
git clone <your-repo-url>
cd shelfsense-ai
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (make sure `requirements.txt` and `app.py` are at the repository root).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository, branch (`main`), and main file path (`app.py`).
4. Click **Deploy** — ShelfSense AI will auto-generate `sales_data.csv` and train the initial `models/` artifacts on first boot with zero manual setup.
