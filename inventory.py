"""Inventory optimization and stockout risk engine for ShelfSense AI."""

from __future__ import annotations

import numpy as np
import pandas as pd

SERVICE_LEVEL_Z: dict[str, float] = {
    "90%": 1.2816,
    "95%": 1.6449,
    "98%": 2.0537,
    "99%": 2.3263,
}


def calculate_inventory_metrics(
    forecast_summary: pd.DataFrame,
    lead_time_days: int = 7,
    service_level: str = "95%",
) -> pd.DataFrame:
    """
    Compute Safety Stock, Reorder Point (ROP), Days of Supply,
    Recommended Order Quantity, and Stockout Risk Status.
    """
    z = SERVICE_LEVEL_Z.get(service_level, 1.6449)
    inv = forecast_summary.copy()

    avg_daily = np.maximum(inv["avg_daily_p50"].to_numpy(dtype=float), 0.1)
    # Approximate daily demand standard deviation from P10-P90 80% interval (2 * 1.2816 sigma)
    interval_width = np.maximum(
        inv["avg_daily_p90"].to_numpy(dtype=float) - inv["avg_daily_p10"].to_numpy(dtype=float),
        0.5,
    )
    daily_std = interval_width / 2.5631

    safety_stock = np.ceil(z * daily_std * np.sqrt(max(1, lead_time_days))).astype(int)
    reorder_point = np.ceil(avg_daily * lead_time_days + safety_stock).astype(int)

    current_stock = inv["current_stock"].to_numpy(dtype=float)
    days_of_supply = np.round(current_stock / avg_daily, 1)

    target_stock = inv["forecast_p50_total"].to_numpy(dtype=float) + safety_stock
    recommended_order = np.maximum(0, np.ceil(target_stock - current_stock)).astype(int)

    risk_status: list[str] = []
    for stock, s_stock, rop, dos in zip(current_stock, safety_stock, reorder_point, days_of_supply):
        if stock <= s_stock or dos < lead_time_days:
            risk_status.append("Critical")
        elif stock <= rop:
            risk_status.append("Reorder Soon")
        else:
            risk_status.append("Healthy")

    inv["safety_stock"] = safety_stock
    inv["reorder_point"] = reorder_point
    inv["days_of_supply"] = days_of_supply
    inv["recommended_order_qty"] = recommended_order
    inv["stockout_risk"] = risk_status

    risk_order = {"Critical": 0, "Reorder Soon": 1, "Healthy": 2}
    inv["_risk_rank"] = inv["stockout_risk"].map(risk_order)
    inv = inv.sort_values(["_risk_rank", "days_of_supply"]).drop(columns=["_risk_rank"]).reset_index(drop=True)
    return inv
