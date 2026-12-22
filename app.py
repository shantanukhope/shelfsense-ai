"""ShelfSense AI — Store Demand Forecasting & Inventory Intelligence Dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_generator import (
    clean_sales_dataframe,
    generate_sales_data,
    normalize_and_validate_sales_dataframe,
    validate_sales_dataframe,
)
from inventory import calculate_inventory_metrics
from model import (
    forecast_all_pairs_summary,
    forecast_sku_horizon,
    load_or_train_models,
    train_quantile_models,
)

st.set_page_config(
    page_title="ShelfSense AI | Demand Forecasting & Inventory Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path("sales_data.csv")
MODELS_DIR = Path("models")


@st.cache_data(show_spinner=False)
def load_default_data() -> pd.DataFrame:
    """Load local sales_data.csv or auto-generate 2-year synthetic retail dataset."""
    if DATA_PATH.exists():
        raw = pd.read_csv(DATA_PATH)
        ok, _ = validate_sales_dataframe(raw)
        if ok:
            return clean_sales_dataframe(raw)
    return generate_sales_data(output_path=DATA_PATH)


@st.cache_resource(show_spinner=False)
def get_model_artifacts(_df: pd.DataFrame, cache_key: str) -> dict[str, Any]:
    """Load persisted quantile models or run fast initial training."""
    artifacts = load_or_train_models(_df, models_dir=MODELS_DIR)
    levels = artifacts["metadata"]["category_levels"]
    matches_schema = (
        set(_df["store_id"].astype(str).unique()).issubset(set(levels["store_id"]))
        and set(_df["product_id"].astype(str).unique()).issubset(set(levels["product_id"]))
        and set(_df["category"].astype(str).unique()).issubset(set(levels["category"]))
    )
    if not matches_schema:
        artifacts = train_quantile_models(_df, models_dir=MODELS_DIR, fast_mode=True)
    return artifacts


@st.cache_data(show_spinner=False)
def get_cached_summary(
    _df: pd.DataFrame,
    _artifacts: dict[str, Any],
    horizon_days: int,
    cache_key: str,
) -> pd.DataFrame:
    """Compute and cache batched Store-SKU forecasts."""
    return forecast_all_pairs_summary(_df, _artifacts, horizon_days=horizon_days)


def _style_risk(val: str) -> str:
    if val == "Critical":
        return "background-color: #fee2e2; color: #991b1b; font-weight: 600;"
    if val == "Reorder Soon":
        return "background-color: #fef3c7; color: #92400e; font-weight: 600;"
    return "background-color: #dcfce7; color: #166534; font-weight: 600;"


def main() -> None:
    st.title("ShelfSense AI — Store Demand Forecasting & Inventory Intelligence")
    st.caption(
        "Probabilistic LightGBM Quantile Forecasting (P10 / P50 / P90) · "
        "Actionable Inventory Optimization · What-If Scenario Simulator"
    )

    with st.sidebar:
        st.header("Data & Model Controls")
        uploaded_file = st.file_uploader(
            "Upload Custom Sales Data (CSV / Excel)",
            type=["csv", "xlsx", "xls"],
            help="Supports CSV and Excel (.xlsx/.xls) retail datasets. Auto-maps Date, Store, Product/SKU, Sales/Units, Stock/Inventory, Price, Promo, Holiday, and Weather.",
        )

        data_source_key = "synthetic_default"
        if uploaded_file is not None:
            try:
                file_name_lower = uploaded_file.name.lower()
                if file_name_lower.endswith((".xlsx", ".xls")):
                    raw_upload = pd.read_excel(uploaded_file)
                else:
                    raw_upload = pd.read_csv(uploaded_file)
                is_valid, normalized_df, errs, mapping_used = normalize_and_validate_sales_dataframe(raw_upload)

                if not is_valid and len(raw_upload.columns) >= 2:
                    st.warning("Could not auto-detect `date` or `units_sold`. Map them below:")
                    cols_list = list(raw_upload.columns)
                    date_col = st.selectbox("Date Column", cols_list, index=0)
                    sales_col = st.selectbox("Units Sold / Sales Column", cols_list, index=min(1, len(cols_list) - 1))
                    remapped = raw_upload.rename(columns={date_col: "date", sales_col: "units_sold"})
                    is_valid, normalized_df, errs, mapping_used = normalize_and_validate_sales_dataframe(remapped)

                if is_valid:
                    sales_df = normalized_df
                    data_source_key = f"upload_{uploaded_file.name}_{len(sales_df)}"
                    st.success(f"Loaded {len(sales_df):,} rows from {uploaded_file.name}")
                    if mapping_used:
                        with st.expander("Auto-Mapped Columns", expanded=False):
                            for src, dst in mapping_used.items():
                                st.caption(f"`{src}` → `{dst}`")
                else:
                    st.error("Invalid CSV schema:\n" + "\n".join(f"- {e}" for e in errs))
                    sales_df = load_default_data()
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")
                sales_df = load_default_data()
        else:
            sales_df = load_default_data()

        if "retrain_nonce" not in st.session_state:
            st.session_state["retrain_nonce"] = 0

        if st.button("Retrain Quantile Models", use_container_width=True):
            with st.spinner("Training P10 / P50 / P90 LightGBM models..."):
                train_quantile_models(sales_df, models_dir=MODELS_DIR, fast_mode=False)
                st.session_state["retrain_nonce"] += 1
                st.cache_resource.clear()
                st.cache_data.clear()
            st.success("Models retrained and saved to models/.")

        cache_key = f"{data_source_key}_{st.session_state['retrain_nonce']}"

        st.divider()
        st.header("Forecast & Inventory Policy")
        stores = sorted(sales_df["store_id"].unique().tolist())
        selected_store = st.selectbox("Store", stores)

        skus = sorted(
            sales_df[sales_df["store_id"] == selected_store]["product_id"].unique().tolist()
        )
        selected_sku = st.selectbox("Product SKU", skus)

        horizon_days = st.slider("Forecast Horizon (Days)", min_value=7, max_value=60, value=30, step=1)
        lead_time_days = st.slider("Supplier Lead Time (Days)", min_value=1, max_value=21, value=7, step=1)
        service_level = st.selectbox("Target Service Level", ["90%", "95%", "98%", "99%"], index=1)

    with st.spinner("Loading forecasting engine..."):
        artifacts = get_model_artifacts(sales_df, cache_key)
        summary_df = get_cached_summary(sales_df, artifacts, horizon_days, cache_key)
        inventory_df = calculate_inventory_metrics(
            summary_df,
            lead_time_days=lead_time_days,
            service_level=service_level,
        )

    metrics = artifacts["metadata"]["metrics"]

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Executive Overview",
            "SKU Forecast & Confidence Bands",
            "Inventory Action Center",
            "What-If Simulator",
            "Model Metrics & Explainability",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Executive Overview
    # ------------------------------------------------------------------
    with tab1:
        total_demand = float(inventory_df["forecast_p50_total"].sum())
        total_revenue = float(inventory_df["expected_revenue"].sum())
        at_risk_count = int(inventory_df["stockout_risk"].isin(["Critical", "Reorder Soon"]).sum())
        total_pairs = len(inventory_df)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric(f"Forecasted {horizon_days}-Day Demand", f"{total_demand:,.0f} units")
        col2.metric("Expected Revenue (P50)", f"${total_revenue:,.0f}")
        col3.metric("At-Risk Store-SKUs", f"{at_risk_count} / {total_pairs}")
        col4.metric("Validation WAPE", f"{metrics['wape']:.2f}%")

        st.subheader("Store-Level Demand Comparison (P10 / P50 / P90)")
        store_agg = (
            inventory_df.groupby("store_id", as_index=False)[
                ["forecast_p10_total", "forecast_p50_total", "forecast_p90_total", "expected_revenue"]
            ]
            .sum()
            .sort_values("forecast_p50_total", ascending=False)
        )

        fig_store = go.Figure()
        fig_store.add_trace(
            go.Bar(
                name="Conservative (P10)",
                x=store_agg["store_id"],
                y=store_agg["forecast_p10_total"],
                marker_color="#93c5fd",
            )
        )
        fig_store.add_trace(
            go.Bar(
                name="Expected (P50)",
                x=store_agg["store_id"],
                y=store_agg["forecast_p50_total"],
                marker_color="#2563eb",
            )
        )
        fig_store.add_trace(
            go.Bar(
                name="Peak Surge (P90)",
                x=store_agg["store_id"],
                y=store_agg["forecast_p90_total"],
                marker_color="#1e3a8a",
            )
        )
        fig_store.update_layout(
            barmode="group",
            xaxis_title="Store",
            yaxis_title=f"Forecasted Units ({horizon_days} Days)",
            height=420,
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_store, use_container_width=True)

        cat_agg = (
            inventory_df.groupby("category", as_index=False)["expected_revenue"]
            .sum()
            .sort_values("expected_revenue", ascending=True)
        )
        fig_cat = px.bar(
            cat_agg,
            x="expected_revenue",
            y="category",
            orientation="h",
            title=f"Expected {horizon_days}-Day Revenue by Category",
            labels={"expected_revenue": "Expected Revenue ($)", "category": "Category"},
            color_discrete_sequence=["#0f766e"],
        )
        fig_cat.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_cat, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 2: SKU Forecast & Confidence Bands
    # ------------------------------------------------------------------
    with tab2:
        st.subheader(f"Probabilistic Demand Forecast — {selected_store} · {selected_sku}")
        pair_hist = (
            sales_df[(sales_df["store_id"] == selected_store) & (sales_df["product_id"] == selected_sku)]
            .sort_values("date")
            .tail(60)
        )
        sku_forecast = forecast_sku_horizon(
            sales_df,
            artifacts,
            store_id=selected_store,
            product_id=selected_sku,
            horizon_days=horizon_days,
        )

        pair_inv = inventory_df[
            (inventory_df["store_id"] == selected_store) & (inventory_df["product_id"] == selected_sku)
        ].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Current Stock", f"{int(pair_inv['current_stock']):,} units")
        k2.metric("Days of Supply", f"{pair_inv['days_of_supply']:.1f} days")
        k3.metric("Reorder Point (ROP)", f"{int(pair_inv['reorder_point']):,} units")
        k4.metric("Stockout Risk", str(pair_inv["stockout_risk"]))

        fig_sku = go.Figure()
        fig_sku.add_trace(
            go.Scatter(
                x=pair_hist["date"],
                y=pair_hist["units_sold"],
                mode="lines+markers",
                name="Historical Sales",
                line=dict(color="#475569", width=2),
                marker=dict(size=4),
            )
        )
        fig_sku.add_trace(
            go.Scatter(
                x=sku_forecast["date"],
                y=sku_forecast["pred_p90"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_sku.add_trace(
            go.Scatter(
                x=sku_forecast["date"],
                y=sku_forecast["pred_p10"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(37, 99, 235, 0.18)",
                line=dict(width=0),
                name="P10–P90 Uncertainty Band",
            )
        )
        fig_sku.add_trace(
            go.Scatter(
                x=sku_forecast["date"],
                y=sku_forecast["pred_p50"],
                mode="lines+markers",
                name="P50 Expected Forecast",
                line=dict(color="#2563eb", width=3),
                marker=dict(size=5),
            )
        )
        fig_sku.update_layout(
            xaxis_title="Date",
            yaxis_title="Units",
            hovermode="x unified",
            height=460,
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_sku, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 3: Inventory Action Center
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Inventory Optimization & Restock Recommendations")
        risk_filter = st.multiselect(
            "Filter by Stockout Risk",
            options=["Critical", "Reorder Soon", "Healthy"],
            default=["Critical", "Reorder Soon", "Healthy"],
        )
        filtered_inv = inventory_df[inventory_df["stockout_risk"].isin(risk_filter)].copy()

        display_cols = [
            "store_id",
            "product_id",
            "category",
            "current_stock",
            "avg_daily_p50",
            "days_of_supply",
            "safety_stock",
            "reorder_point",
            "recommended_order_qty",
            "stockout_risk",
        ]
        styled_inv = filtered_inv[display_cols].style.map(_style_risk, subset=["stockout_risk"])
        st.dataframe(styled_inv, use_container_width=True, height=460)

        csv_bytes = filtered_inv[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export Restock Plan (CSV)",
            data=csv_bytes,
            file_name="shelfsense_restock_plan.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # Tab 4: What-If Simulator
    # ------------------------------------------------------------------
    with tab4:
        st.subheader(f"What-If Scenario Simulator — {selected_store} · {selected_sku}")
        sim_c1, sim_c2, sim_c3, sim_c4 = st.columns(4)
        discount_pct = sim_c1.slider("Discount %", min_value=0, max_value=40, value=15, step=5)
        temp_delta = sim_c2.slider("Temperature Shift (°C)", min_value=-10.0, max_value=10.0, value=0.0, step=1.0)
        force_promo = sim_c3.toggle("Active Promotion", value=discount_pct >= 10)
        force_holiday = sim_c4.toggle("Festival / Holiday", value=False)

        baseline_fc = forecast_sku_horizon(
            sales_df,
            artifacts,
            store_id=selected_store,
            product_id=selected_sku,
            horizon_days=horizon_days,
        )
        simulated_fc = forecast_sku_horizon(
            sales_df,
            artifacts,
            store_id=selected_store,
            product_id=selected_sku,
            horizon_days=horizon_days,
            discount_pct=float(discount_pct),
            temp_delta=float(temp_delta),
            force_promo=force_promo,
            force_holiday=force_holiday,
        )

        base_units = float(baseline_fc["pred_p50"].sum())
        sim_units = float(simulated_fc["pred_p50"].sum())
        lift_pct = ((sim_units - base_units) / max(base_units, 1e-8)) * 100.0
        base_rev = float((baseline_fc["pred_p50"] * baseline_fc["price"]).sum())
        sim_rev = float((simulated_fc["pred_p50"] * simulated_fc["price"]).sum())

        m1, m2, m3 = st.columns(3)
        m1.metric("Baseline Forecast (P50)", f"{base_units:,.0f} units")
        m2.metric("Simulated Forecast (P50)", f"{sim_units:,.0f} units", delta=f"{lift_pct:+.1f}%")
        m3.metric("Projected Revenue Impact", f"${sim_rev:,.0f}", delta=f"${sim_rev - base_rev:+,.0f}")

        fig_sim = go.Figure()
        fig_sim.add_trace(
            go.Scatter(
                x=baseline_fc["date"],
                y=baseline_fc["pred_p50"],
                mode="lines",
                name="Baseline P50",
                line=dict(color="#64748b", width=2, dash="dash"),
            )
        )
        fig_sim.add_trace(
            go.Scatter(
                x=simulated_fc["date"],
                y=simulated_fc["pred_p50"],
                mode="lines+markers",
                name="Simulated P50",
                line=dict(color="#ea580c", width=3),
                marker=dict(size=5),
            )
        )
        fig_sim.update_layout(
            xaxis_title="Date",
            yaxis_title="Predicted Daily Units",
            hovermode="x unified",
            height=420,
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_sim, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 5: Model Metrics & Explainability
    # ------------------------------------------------------------------
    with tab5:
        st.subheader("Chronological Validation Accuracy & Model Explainability")
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("WAPE (Primary)", f"{metrics['wape']:.2f}%")
        v2.metric("MAE", f"{metrics['mae']:.2f} units")
        v3.metric("RMSE", f"{metrics['rmse']:.2f} units")
        v4.metric("P10–P90 Coverage", f"{metrics.get('coverage_80', 80.0):.1f}%")

        st.info(
            "**Why WAPE instead of MAPE?** Retail SKU-day series frequently contain zero-sales days "
            "(stockouts or quiet weekdays), where MAPE divides by zero and explodes to infinity. "
            "**WAPE** (`sum(|actual - forecast|) / sum(actual)`) weights errors by volume and handles "
            "zero-sales days cleanly."
        )

        c_left, c_right = st.columns(2)

        with c_left:
            fi_df = artifacts["metadata"]["feature_importance"].head(12).sort_values("importance", ascending=True)
            fig_fi = px.bar(
                fi_df,
                x="importance",
                y="feature",
                orientation="h",
                title="Top 12 Demand Drivers (LightGBM P50 Feature Importance %)",
                labels={"importance": "Relative Importance (%)", "feature": "Feature"},
                color_discrete_sequence=["#2563eb"],
            )
            fig_fi.update_layout(height=420, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_fi, use_container_width=True)

        with c_right:
            val_df = artifacts["metadata"]["validation_df"]
            fig_res = px.scatter(
                val_df,
                x="pred_p50",
                y="residual",
                title="Chronological Test Set Residuals (Actual - P50)",
                labels={"pred_p50": "Predicted Units (P50)", "residual": "Residual Error"},
                opacity=0.45,
                color_discrete_sequence=["#0f766e"],
            )
            fig_res.add_hline(y=0, line_dash="dash", line_color="#dc2626")
            fig_res.update_layout(height=420, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_res, use_container_width=True)

        st.caption(
            f"Chronological Split Cutoff: {artifacts['metadata']['cutoff_date']} · "
            f"Train Rows: {artifacts['metadata']['train_rows']:,} · "
            f"Test Rows: {artifacts['metadata']['test_rows']:,} · "
            f"Last Trained: {artifacts['metadata']['trained_at']}"
        )


if __name__ == "__main__":
    main()
