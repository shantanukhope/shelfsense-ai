"""Leak-free feature engineering pipeline for ShelfSense AI."""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL_COLUMNS: list[str] = ["store_id", "product_id", "category"]

NUMERIC_FEATURE_COLUMNS: list[str] = [
    "price",
    "promotion",
    "is_holiday",
    "temperature",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "is_payday",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "promo_holiday_interaction",
    "temp_promo_interaction",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_28",
]

FEATURE_COLUMNS: list[str] = CATEGORICAL_COLUMNS + NUMERIC_FEATURE_COLUMNS


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic calendar, payday, and cyclical time encodings."""
    out = df.copy()
    dt = pd.to_datetime(out["date"])
    out["day_of_week"] = dt.dt.dayofweek
    out["day_of_month"] = dt.dt.day
    out["month"] = dt.dt.month
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_payday"] = (
        ((out["day_of_month"] >= 1) & (out["day_of_month"] <= 3))
        | ((out["day_of_month"] >= 15) & (out["day_of_month"] <= 17))
    ).astype(int)

    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0)
    out["month_sin"] = np.sin(2 * np.pi * (out["month"] - 1) / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * (out["month"] - 1) / 12.0)

    out["promo_holiday_interaction"] = out["promotion"] * out["is_holiday"]
    out["temp_promo_interaction"] = out["temperature"] * out["promotion"]
    return out


def build_features(
    df: pd.DataFrame,
    category_levels: dict[str, list[str]] | None = None,
    drop_na_lags: bool = True,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """
    Build leak-free lag and rolling features.

    All rolling windows are computed on `.shift(1)` so target `units_sold`
    at time t never leaks into features at time t.
    """
    work = df.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    work = add_calendar_features(work)

    grouped = work.groupby(["store_id", "product_id"], sort=False)["units_sold"]

    # Direct seasonal lags
    work["lag_7"] = grouped.shift(7)
    work["lag_14"] = grouped.shift(14)
    work["lag_28"] = grouped.shift(28)

    # Shift by 1 day BEFORE rolling to strictly prevent target leakage
    shifted = grouped.shift(1)
    work["rolling_mean_7"] = shifted.groupby([work["store_id"], work["product_id"]]).transform(
        lambda s: s.rolling(window=7, min_periods=1).mean()
    )
    work["rolling_std_7"] = shifted.groupby([work["store_id"], work["product_id"]]).transform(
        lambda s: s.rolling(window=7, min_periods=1).std()
    ).fillna(0.0)
    work["rolling_mean_14"] = shifted.groupby([work["store_id"], work["product_id"]]).transform(
        lambda s: s.rolling(window=14, min_periods=1).mean()
    )
    work["rolling_mean_28"] = shifted.groupby([work["store_id"], work["product_id"]]).transform(
        lambda s: s.rolling(window=28, min_periods=1).mean()
    )
    work["rolling_std_28"] = shifted.groupby([work["store_id"], work["product_id"]]).transform(
        lambda s: s.rolling(window=28, min_periods=1).std()
    ).fillna(0.0)

    if drop_na_lags:
        work = work.dropna(subset=["lag_7", "lag_14", "lag_28"]).reset_index(drop=True)

    resolved_levels: dict[str, list[str]] = {}
    for col in CATEGORICAL_COLUMNS:
        if category_levels and col in category_levels:
            levels = category_levels[col]
        else:
            levels = sorted(work[col].astype(str).unique().tolist())
        resolved_levels[col] = levels
        work[col] = pd.Categorical(work[col].astype(str), categories=levels)

    return work, resolved_levels


def build_single_future_row(
    history_units: list[float],
    future_date: pd.Timestamp,
    store_id: str,
    product_id: str,
    category: str,
    price: float,
    promotion: int,
    is_holiday: int,
    temperature: float,
    category_levels: dict[str, list[str]],
) -> pd.DataFrame:
    """Construct a single-row feature DataFrame for recursive multi-horizon forecasting."""
    n = len(history_units)
    lag_7 = history_units[-7] if n >= 7 else float(np.mean(history_units))
    lag_14 = history_units[-14] if n >= 14 else lag_7
    lag_28 = history_units[-28] if n >= 28 else lag_14

    w7 = history_units[-7:] if n >= 1 else [0.0]
    w14 = history_units[-14:] if n >= 1 else [0.0]
    w28 = history_units[-28:] if n >= 1 else [0.0]

    row = pd.DataFrame(
        [
            {
                "date": future_date,
                "store_id": store_id,
                "product_id": product_id,
                "category": category,
                "price": float(price),
                "promotion": int(promotion),
                "is_holiday": int(is_holiday),
                "temperature": float(temperature),
                "lag_7": float(lag_7),
                "lag_14": float(lag_14),
                "lag_28": float(lag_28),
                "rolling_mean_7": float(np.mean(w7)),
                "rolling_std_7": float(np.std(w7, ddof=1)) if len(w7) > 1 else 0.0,
                "rolling_mean_14": float(np.mean(w14)),
                "rolling_mean_28": float(np.mean(w28)),
                "rolling_std_28": float(np.std(w28, ddof=1)) if len(w28) > 1 else 0.0,
            }
        ]
    )
    row = add_calendar_features(row)
    for col in CATEGORICAL_COLUMNS:
        row[col] = pd.Categorical(row[col].astype(str), categories=category_levels[col])

    return row[FEATURE_COLUMNS]
