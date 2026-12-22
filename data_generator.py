"""Synthetic retail demand dataset generator and CSV schema validator for ShelfSense AI."""

from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "date",
    "store_id",
    "product_id",
    "category",
    "price",
    "promotion",
    "is_holiday",
    "temperature",
    "units_sold",
    "current_stock",
]

COLUMN_ALIASES: dict[str, list[str]] = {
    "date": [
        "date", "ds", "timestamp", "order_date", "sales_date",
        "transaction_date", "day", "datetime", "period",
    ],
    "store_id": [
        "store_id", "store", "store_nbr", "store_code", "shop_id",
        "shop", "branch", "branch_id", "location", "outlet", "outlet_id",
    ],
    "product_id": [
        "product_id", "sku", "sku_id", "item_id", "item", "product",
        "product_code", "product_name", "item_code", "upc", "article_id",
    ],
    "category": [
        "category", "product_category", "dept", "dept_id", "department",
        "sub_category", "subcategory", "group", "family", "segment",
    ],
    "units_sold": [
        "units_sold", "sales", "units", "qty", "quantity", "demand",
        "sold", "volume", "y", "weekly_sales", "daily_sales", "quantity_sold",
        "total_sales", "item_outlet_sales", "sales_units", "order_quantity",
        "units_ordered", "revenue",
    ],
    "current_stock": [
        "current_stock", "inventory_level", "inventory", "stock",
        "stock_on_hand", "on_hand", "qty_on_hand", "available_stock",
        "ending_inventory", "stock_level",
    ],
    "price": [
        "price", "unit_price", "selling_price", "retail_price",
        "item_price", "mrp", "sale_price", "avg_price",
    ],
    "promotion": [
        "promotion", "promo", "is_promo", "on_promotion", "onpromotion",
        "holiday_promotion", "promo_flag", "is_promotion",
    ],
    "is_holiday": [
        "is_holiday", "holiday", "holiday_flag", "state_holiday",
        "school_holiday", "holiday_promotion", "is_festival",
    ],
    "temperature": [
        "temperature", "temp", "temp_c", "avg_temp", "temperature_c", "temp_f",
    ],
}

WEATHER_TEMP_MAP: dict[str, float] = {
    "sunny": 28.0,
    "clear": 26.0,
    "hot": 33.0,
    "warm": 25.0,
    "cloudy": 21.0,
    "overcast": 19.0,
    "rainy": 17.0,
    "rain": 17.0,
    "storm": 15.0,
    "windy": 18.0,
    "cold": 8.0,
    "snowy": 1.0,
    "snow": 1.0,
}

STORE_PROFILES: dict[str, dict[str, float]] = {
    "STORE_01": {"multiplier": 1.35, "temp_offset": 1.0},
    "STORE_02": {"multiplier": 1.15, "temp_offset": -0.5},
    "STORE_03": {"multiplier": 1.00, "temp_offset": 0.0},
    "STORE_04": {"multiplier": 0.85, "temp_offset": 1.5},
    "STORE_05": {"multiplier": 0.72, "temp_offset": -1.2},
}

SKU_CATALOG: list[dict[str, object]] = [
    {"product_id": "SKU_001", "category": "Beverages", "price": 2.49, "base_demand": 38.0, "temp_sens": 0.65},
    {"product_id": "SKU_002", "category": "Beverages", "price": 3.99, "base_demand": 26.0, "temp_sens": 0.50},
    {"product_id": "SKU_003", "category": "Snacks", "price": 3.49, "base_demand": 32.0, "temp_sens": 0.10},
    {"product_id": "SKU_004", "category": "Snacks", "price": 4.99, "base_demand": 22.0, "temp_sens": 0.05},
    {"product_id": "SKU_005", "category": "Dairy", "price": 4.29, "base_demand": 29.0, "temp_sens": -0.05},
    {"product_id": "SKU_006", "category": "Dairy", "price": 5.49, "base_demand": 18.0, "temp_sens": -0.08},
    {"product_id": "SKU_007", "category": "Bakery", "price": 3.79, "base_demand": 24.0, "temp_sens": -0.15},
    {"product_id": "SKU_008", "category": "Bakery", "price": 6.29, "base_demand": 14.0, "temp_sens": -0.12},
    {"product_id": "SKU_009", "category": "Personal Care", "price": 7.99, "base_demand": 11.0, "temp_sens": 0.02},
    {"product_id": "SKU_010", "category": "Personal Care", "price": 11.49, "base_demand": 8.0, "temp_sens": 0.00},
]

# Fixed annual retail holiday month-day pairs
HOLIDAY_MONTH_DAYS: set[tuple[int, int]] = {
    (1, 1),
    (1, 26),
    (2, 14),
    (5, 1),
    (7, 4),
    (8, 15),
    (10, 31),
    (11, 24),
    (11, 25),
    (12, 24),
    (12, 25),
    (12, 31),
}


def _canonical_col_name(col: str) -> str:
    """Normalize column names to lowercase snake_case for alias matching."""
    return re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")


def _coerce_binary_flag(series: pd.Series) -> pd.Series:
    """Convert numeric, boolean, or string flags ('Yes'/'No', 'a'/'b') into 0/1."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    numeric = pd.to_numeric(series, errors="coerce")
    if not numeric.isna().all():
        return (numeric.fillna(0) > 0).astype(int)
    lowered = series.astype(str).str.strip().str.lower()
    false_vals = {"", "0", "false", "no", "n", "none", "nan", "null"}
    return (~lowered.isin(false_vals)).astype(int)


def normalize_and_validate_sales_dataframe(
    df: pd.DataFrame,
) -> tuple[bool, pd.DataFrame, list[str], dict[str, str]]:
    """
    Auto-map common retail CSV schemas to ShelfSense AI's canonical format,
    fill missing optional columns with sensible defaults, and validate.

    Returns: (is_valid, normalized_df, errors, mapping_used)
    """
    if df.empty:
        return False, pd.DataFrame(), ["Dataset is empty."], {}

    canon_to_orig: dict[str, str] = {}
    for orig in df.columns:
        c = _canonical_col_name(orig)
        if c not in canon_to_orig:
            canon_to_orig[c] = orig

    out = pd.DataFrame(index=df.index)
    mapping_used: dict[str, str] = {}

    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in canon_to_orig:
                orig_col = canon_to_orig[alias]
                out[target] = df[orig_col]
                mapping_used[orig_col] = target
                break

    if "units_sold" not in out.columns:
        return (
            False,
            pd.DataFrame(),
            [
                "Could not find a 'units_sold' (or sales/quantity/demand) column. "
                f"Detected columns: {', '.join(map(str, df.columns[:12]))}"
            ],
            mapping_used,
        )

    out["units_sold"] = pd.to_numeric(out["units_sold"], errors="coerce")
    valid_sales_mask = out["units_sold"].notna() & (out["units_sold"] >= 0)

    # Fill missing optional identifiers before date synthesis so dates can be grouped per pair
    if "store_id" not in out.columns:
        out["store_id"] = "STORE_01"
    else:
        out["store_id"] = out["store_id"].fillna("STORE_01").astype(str).str.strip()

    if "product_id" not in out.columns:
        out["product_id"] = "SKU_001"
    else:
        out["product_id"] = out["product_id"].fillna("SKU_001").astype(str).str.strip()

    if "date" not in out.columns:
        # Synthesize a chronological daily sequence per (store_id, product_id) for snapshot datasets
        end_dt = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
        group_sizes = out.groupby(["store_id", "product_id"]).cumcount()
        group_totals = out.groupby(["store_id", "product_id"])["store_id"].transform("count")
        out["date"] = end_dt - pd.to_timedelta(group_totals - 1 - group_sizes, unit="D")
        mapping_used["<row order>"] = "date (synthesized daily sequence)"
        valid_date_mask = pd.Series(True, index=out.index)
    else:
        parsed_dates = pd.to_datetime(out["date"], errors="coerce")
        valid_date_mask = parsed_dates.notna()
        if not valid_date_mask.any():
            return False, pd.DataFrame(), ["Column 'date' contains no parseable dates."], mapping_used
        out["date"] = parsed_dates

    out = out[valid_date_mask & valid_sales_mask].copy()
    if out.empty:
        return False, pd.DataFrame(), ["No valid rows with non-negative 'units_sold' and valid dates."], mapping_used
    out["units_sold"] = np.round(out["units_sold"]).astype(int)

    if "category" not in out.columns:
        out["category"] = "General"
    else:
        out["category"] = out["category"].fillna("General").astype(str).str.strip()

    if "price" not in out.columns:
        out["price"] = 10.0
    else:
        out["price"] = pd.to_numeric(out["price"], errors="coerce").fillna(10.0).clip(lower=0.01)

    # Infer promotion from Discount if promotion column wasn't present
    if "promotion" not in out.columns:
        if "discount" in canon_to_orig:
            disc = pd.to_numeric(df.loc[out.index, canon_to_orig["discount"]], errors="coerce").fillna(0)
            out["promotion"] = (disc > 0).astype(int)
            mapping_used[canon_to_orig["discount"]] = "promotion (from discount > 0)"
        else:
            out["promotion"] = 0
    else:
        out["promotion"] = _coerce_binary_flag(out["promotion"])

    # Infer is_holiday from calendar dates if not present
    if "is_holiday" not in out.columns:
        out["is_holiday"] = [
            1 if (d.month, d.day) in HOLIDAY_MONTH_DAYS else 0 for d in out["date"]
        ]
    else:
        out["is_holiday"] = _coerce_binary_flag(out["is_holiday"])

    # Infer temperature from Weather Condition or seasonal curve if not present
    if "temperature" not in out.columns:
        weather_col = canon_to_orig.get("weather_condition") or canon_to_orig.get("weather")
        if weather_col is not None:
            w_series = df.loc[out.index, weather_col].astype(str).str.strip().str.lower()
            out["temperature"] = w_series.map(WEATHER_TEMP_MAP).fillna(21.0).astype(float)
            mapping_used[weather_col] = "temperature (from weather)"
        else:
            doy = out["date"].dt.dayofyear.to_numpy()
            out["temperature"] = np.round(21.0 + 10.0 * np.sin(2 * np.pi * (doy - 105) / 365.25), 1)
    else:
        out["temperature"] = pd.to_numeric(out["temperature"], errors="coerce").fillna(21.0).astype(float)

    # Estimate current_stock if missing
    if "current_stock" not in out.columns:
        avg_by_pair = out.groupby(["store_id", "product_id"])["units_sold"].transform("mean")
        out["current_stock"] = np.maximum(1, np.round(avg_by_pair * 10.0)).astype(int)
    else:
        out["current_stock"] = pd.to_numeric(out["current_stock"], errors="coerce").fillna(0).clip(lower=0).astype(int)

    # Aggregate duplicate (date, store_id, product_id) rows (e.g. transaction-level logs)
    if out.duplicated(subset=["date", "store_id", "product_id"]).any():
        out = (
            out.groupby(["date", "store_id", "product_id"], as_index=False)
            .agg(
                {
                    "category": "first",
                    "price": "mean",
                    "promotion": "max",
                    "is_holiday": "max",
                    "temperature": "mean",
                    "units_sold": "sum",
                    "current_stock": "last",
                }
            )
        )

    out = out[REQUIRED_COLUMNS].sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    return True, out, [], mapping_used


def validate_sales_dataframe(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Validate uploaded or generated sales DataFrame against required schema."""
    ok, _, errors, _ = normalize_and_validate_sales_dataframe(df)
    return ok, errors


def clean_sales_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize types and sort chronologically by store, product, and date."""
    ok, normalized, _, _ = normalize_and_validate_sales_dataframe(df)
    if ok:
        return normalized
    cleaned = df.copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"])
    cleaned = cleaned.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    return cleaned


def generate_sales_data(
    output_path: str | Path | None = "sales_data.csv",
    n_days: int = 730,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate 2 years of realistic daily store-SKU sales data (5 stores x 10 SKUs)."""
    rng = np.random.default_rng(seed)
    end_date = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    dates = pd.date_range(end=end_date, periods=n_days, freq="D")

    day_of_year = dates.dayofyear.to_numpy()
    day_of_week = dates.dayofweek.to_numpy()
    day_of_month = dates.day.to_numpy()

    is_weekend = (day_of_week >= 5).astype(int)
    is_payday = (((day_of_month >= 1) & (day_of_month <= 3)) | ((day_of_month >= 15) & (day_of_month <= 17))).astype(int)
    is_holiday_arr = np.array([(d.month, d.day) in HOLIDAY_MONTH_DAYS for d in dates], dtype=int)

    # Seasonal temperature curve (10 C to 32 C)
    base_temp = 21.0 + 10.5 * np.sin(2 * np.pi * (day_of_year - 105) / 365.25)

    records: list[pd.DataFrame] = []
    stock_ratios = [0.25, 0.55, 0.85, 1.15, 1.55, 2.0, 0.35, 0.70, 1.35, 1.80]

    for store_idx, (store_id, s_prof) in enumerate(STORE_PROFILES.items()):
        store_temp = base_temp + s_prof["temp_offset"] + rng.normal(0.0, 2.2, size=n_days)

        for sku_idx, sku in enumerate(SKU_CATALOG):
            promo_prob = 0.14 + 0.04 * is_weekend + 0.08 * is_holiday_arr
            promotion = (rng.random(n_days) < promo_prob).astype(int)

            # Price drops slightly on promotional days
            base_price = float(sku["price"])
            effective_price = np.where(promotion == 1, np.round(base_price * 0.85, 2), base_price)

            seasonal_wave = 1.0 + 0.18 * np.sin(2 * np.pi * (day_of_year - 80 + sku_idx * 12) / 365.25)
            weekend_boost = 1.0 + 0.24 * is_weekend
            payday_boost = 1.0 + 0.14 * is_payday
            promo_boost = 1.0 + 0.42 * promotion
            holiday_boost = 1.0 + 0.48 * is_holiday_arr
            temp_effect = 1.0 + float(sku["temp_sens"]) * ((store_temp - 20.0) / 15.0)
            temp_effect = np.clip(temp_effect, 0.65, 1.55)

            expected_demand = (
                float(sku["base_demand"])
                * s_prof["multiplier"]
                * seasonal_wave
                * weekend_boost
                * payday_boost
                * promo_boost
                * holiday_boost
                * temp_effect
            )

            # Poisson-like overdispersed demand + occasional zero-sales stockout/quiet days
            noise = rng.normal(1.0, 0.16, size=n_days)
            lam = np.maximum(0.2, expected_demand * noise)
            units_sold = rng.poisson(lam)
            quiet_mask = rng.random(n_days) < 0.025
            units_sold = np.where(quiet_mask, 0, units_sold)

            # Assign realistic current_stock levels across Store-SKU pairs
            avg_daily = max(1.0, float(np.mean(units_sold[-30:])))
            ratio = stock_ratios[(store_idx * 3 + sku_idx) % len(stock_ratios)]
            latest_stock = max(0, int(round(avg_daily * 10.0 * ratio)))
            stock_series = np.maximum(0, latest_stock + rng.integers(-5, 8, size=n_days))
            stock_series[-1] = latest_stock

            df_pair = pd.DataFrame(
                {
                    "date": dates,
                    "store_id": store_id,
                    "product_id": str(sku["product_id"]),
                    "category": str(sku["category"]),
                    "price": effective_price,
                    "promotion": promotion,
                    "is_holiday": is_holiday_arr,
                    "temperature": np.round(store_temp, 1),
                    "units_sold": units_sold.astype(int),
                    "current_stock": stock_series.astype(int),
                }
            )
            records.append(df_pair)

    full_df = pd.concat(records, ignore_index=True)
    full_df = clean_sales_dataframe(full_df)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        full_df.to_csv(out, index=False)

    return full_df


if __name__ == "__main__":
    generated = generate_sales_data("sales_data.csv")
    print(f"Generated {len(generated):,} rows across {generated['store_id'].nunique()} stores and {generated['product_id'].nunique()} SKUs.")
