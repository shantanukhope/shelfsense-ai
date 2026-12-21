"""Synthetic retail demand dataset generator and CSV schema validator for ShelfSense AI."""

from __future__ import annotations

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


def validate_sales_dataframe(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Validate uploaded or generated sales DataFrame against required schema."""
    errors: list[str] = []
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {', '.join(missing)}")
        return False, errors

    if df.empty:
        errors.append("Dataset is empty.")
        return False, errors

    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    if parsed_dates.isna().any():
        bad_count = int(parsed_dates.isna().sum())
        errors.append(f"Column 'date' contains {bad_count} unparseable date value(s).")

    numeric_cols = ["price", "promotion", "is_holiday", "temperature", "units_sold", "current_stock"]
    for col in numeric_cols:
        coerced = pd.to_numeric(df[col], errors="coerce")
        if coerced.isna().any():
            errors.append(f"Column '{col}' contains non-numeric or missing values.")

    if (pd.to_numeric(df["units_sold"], errors="coerce") < 0).any():
        errors.append("Column 'units_sold' cannot contain negative values.")

    return len(errors) == 0, errors


def clean_sales_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize types and sort chronologically by store, product, and date."""
    cleaned = df.copy()
    cleaned["date"] = pd.to_datetime(cleaned["date"])
    cleaned["store_id"] = cleaned["store_id"].astype(str)
    cleaned["product_id"] = cleaned["product_id"].astype(str)
    cleaned["category"] = cleaned["category"].astype(str)
    for col in ["price", "temperature"]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype(float)
    for col in ["promotion", "is_holiday", "units_sold", "current_stock"]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(0).astype(int)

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
