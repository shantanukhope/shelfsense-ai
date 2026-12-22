"""LightGBM quantile regression training, evaluation, and forecasting for ShelfSense AI."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from data_generator import HOLIDAY_MONTH_DAYS
from features import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    add_calendar_features,
    build_features,
    build_single_future_row,
)

QUANTILES: dict[str, float] = {"p10": 0.1, "p50": 0.5, "p90": 0.9}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute WAPE (%), MAE, and RMSE on non-negative demand predictions."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.maximum(0.0, np.asarray(y_pred, dtype=float))

    abs_err = np.abs(y_true_arr - y_pred_arr)
    total_actual = float(np.sum(y_true_arr))
    wape = (float(np.sum(abs_err)) / max(total_actual, 1e-8)) * 100.0
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y_true_arr - y_pred_arr) ** 2)))
    return {"wape": round(wape, 2), "mae": round(mae, 2), "rmse": round(rmse, 2)}


def _artifact_paths(models_dir: Path) -> dict[str, Path]:
    return {
        "p10": models_dir / "lgbm_p10.joblib",
        "p50": models_dir / "lgbm_p50.joblib",
        "p90": models_dir / "lgbm_p90.joblib",
        "meta": models_dir / "metadata.joblib",
    }


def train_quantile_models(
    df: pd.DataFrame,
    models_dir: str | Path = "models",
    test_days: int = 30,
    fast_mode: bool = False,
) -> dict[str, Any]:
    """Train P10/P50/P90 LightGBM quantile models on a strict chronological split."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    featured, category_levels = build_features(df, drop_na_lags=True)
    if len(featured) < 30:
        featured, category_levels = build_features(df, drop_na_lags=False)
        for lag_col in ("lag_7", "lag_14", "lag_28"):
            featured[lag_col] = featured[lag_col].fillna(featured["rolling_mean_7"]).fillna(0.0)
    max_date = featured["date"].max()
    cutoff_date = max_date - pd.Timedelta(days=test_days - 1)

    train_df = featured[featured["date"] < cutoff_date].copy()
    test_df = featured[featured["date"] >= cutoff_date].copy()

    if train_df.empty or test_df.empty:
        unique_dates = sorted(featured["date"].unique())
        split_idx = max(1, int(len(unique_dates) * 0.8))
        split_date = unique_dates[min(split_idx, len(unique_dates) - 1)]
        train_df = featured[featured["date"] < split_date].copy()
        test_df = featured[featured["date"] >= split_date].copy()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["units_sold"].to_numpy(dtype=float)
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["units_sold"].to_numpy(dtype=float)

    n_estimators = 120 if fast_mode else 220
    models: dict[str, lgb.LGBMRegressor] = {}
    preds_test: dict[str, np.ndarray] = {}

    for label, alpha in QUANTILES.items():
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            n_estimators=n_estimators,
            learning_rate=0.06,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(X_train, y_train, categorical_feature=CATEGORICAL_COLUMNS)
        models[label] = model
        preds_test[label] = np.maximum(0.0, model.predict(X_test))

    metrics = compute_metrics(y_test, preds_test["p50"])

    # Pinball loss coverage check: empirical fraction of actuals inside [P10, P90]
    p10_adj = np.minimum(preds_test["p10"], preds_test["p50"])
    p90_adj = np.maximum(preds_test["p90"], preds_test["p50"])
    interval_coverage = float(np.mean((y_test >= p10_adj) & (y_test <= p90_adj)) * 100.0)
    metrics["coverage_80"] = round(interval_coverage, 1)

    importance_raw = models["p50"].feature_importances_.astype(float)
    importance_pct = (importance_raw / max(float(np.sum(importance_raw)), 1.0)) * 100.0
    feature_importance = (
        pd.DataFrame({"feature": FEATURE_COLUMNS, "importance": np.round(importance_pct, 2)})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    validation_df = test_df[["date", "store_id", "product_id", "units_sold"]].copy()
    validation_df["store_id"] = validation_df["store_id"].astype(str)
    validation_df["product_id"] = validation_df["product_id"].astype(str)
    validation_df["pred_p10"] = np.round(p10_adj, 2)
    validation_df["pred_p50"] = np.round(preds_test["p50"], 2)
    validation_df["pred_p90"] = np.round(p90_adj, 2)
    validation_df["residual"] = np.round(validation_df["units_sold"] - validation_df["pred_p50"], 2)

    if len(validation_df) > 2500:
        validation_df = validation_df.sample(n=2500, random_state=42).sort_values("date")

    metadata: dict[str, Any] = {
        "category_levels": category_levels,
        "metrics": metrics,
        "feature_importance": feature_importance,
        "validation_df": validation_df.reset_index(drop=True),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "cutoff_date": str(pd.Timestamp(cutoff_date).date()),
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }

    paths = _artifact_paths(out_dir)
    joblib.dump(models["p10"], paths["p10"])
    joblib.dump(models["p50"], paths["p50"])
    joblib.dump(models["p90"], paths["p90"])
    joblib.dump(metadata, paths["meta"])

    return {"models": models, "metadata": metadata}


def load_or_train_models(
    df: pd.DataFrame,
    models_dir: str | Path = "models",
    force_retrain: bool = False,
) -> dict[str, Any]:
    """Load persisted model artifacts or automatically train a fast baseline on first boot."""
    out_dir = Path(models_dir)
    paths = _artifact_paths(out_dir)

    if not force_retrain and all(p.exists() for p in paths.values()):
        models = {
            "p10": joblib.load(paths["p10"]),
            "p50": joblib.load(paths["p50"]),
            "p90": joblib.load(paths["p90"]),
        }
        metadata = joblib.load(paths["meta"])
        return {"models": models, "metadata": metadata}

    return train_quantile_models(df, models_dir=out_dir, fast_mode=True)


def forecast_sku_horizon(
    df: pd.DataFrame,
    artifacts: dict[str, Any],
    store_id: str,
    product_id: str,
    horizon_days: int = 30,
    discount_pct: float = 0.0,
    temp_delta: float = 0.0,
    force_promo: bool = False,
    force_holiday: bool = False,
) -> pd.DataFrame:
    """Autoregressively forecast P10/P50/P90 demand for one Store-SKU pair."""
    models = artifacts["models"]
    category_levels = artifacts["metadata"]["category_levels"]

    pair_df = (
        df[(df["store_id"] == store_id) & (df["product_id"] == product_id)]
        .sort_values("date")
        .copy()
    )
    if pair_df.empty:
        return pd.DataFrame()

    category = str(pair_df["category"].iloc[-1])
    base_price = float(pair_df["price"].median())
    last_temp = float(pair_df["temperature"].iloc[-7:].mean())
    last_date = pd.Timestamp(pair_df["date"].max())
    history_units = pair_df["units_sold"].astype(float).tolist()

    effective_price = round(base_price * (1.0 - discount_pct / 100.0), 2)
    # Price elasticity supplement for smooth What-If response
    elasticity_mult = 1.0 + 0.40 * (discount_pct / 100.0)

    rows: list[dict[str, Any]] = []
    for step in range(1, horizon_days + 1):
        f_date = last_date + pd.Timedelta(days=step)
        is_hol = 1 if (force_holiday or (f_date.month, f_date.day) in HOLIDAY_MONTH_DAYS) else 0
        is_promo = 1 if (force_promo or discount_pct >= 10.0) else 0
        sim_temp = last_temp + temp_delta

        X_step = build_single_future_row(
            history_units=history_units,
            future_date=f_date,
            store_id=store_id,
            product_id=product_id,
            category=category,
            price=effective_price,
            promotion=is_promo,
            is_holiday=is_hol,
            temperature=sim_temp,
            category_levels=category_levels,
        )

        p10 = max(0.0, float(models["p10"].predict(X_step)[0]) * elasticity_mult)
        p50 = max(0.0, float(models["p50"].predict(X_step)[0]) * elasticity_mult)
        p90 = max(0.0, float(models["p90"].predict(X_step)[0]) * elasticity_mult)

        p10 = min(p10, p50)
        p90 = max(p90, p50)

        history_units.append(p50)
        rows.append(
            {
                "date": f_date,
                "store_id": store_id,
                "product_id": product_id,
                "category": category,
                "pred_p10": round(p10, 1),
                "pred_p50": round(p50, 1),
                "pred_p90": round(p90, 1),
                "price": effective_price,
            }
        )

    return pd.DataFrame(rows)


def forecast_all_pairs_summary(
    df: pd.DataFrame,
    artifacts: dict[str, Any],
    horizon_days: int = 30,
) -> pd.DataFrame:
    """
    Batched multi-step forecast across all Store-SKU pairs.

    Predicts one day at a time across all pairs in a single vectorized LightGBM call
    per day so executive dashboards and inventory tables render in sub-second time.
    """
    models = artifacts["models"]
    category_levels = artifacts["metadata"]["category_levels"]

    sorted_df = df.sort_values(["store_id", "product_id", "date"])
    latest_meta = sorted_df.groupby(["store_id", "product_id"], as_index=False).last()
    last_date = pd.Timestamp(sorted_df["date"].max())

    # Build per-pair rolling histories (last 28 days)
    histories: dict[tuple[str, str], list[float]] = {}
    for (s_id, p_id), grp in sorted_df.groupby(["store_id", "product_id"], sort=False):
        histories[(str(s_id), str(p_id))] = grp["units_sold"].tail(28).astype(float).tolist()

    pair_keys = [
        (str(r.store_id), str(r.product_id))
        for r in latest_meta.itertuples(index=False)
    ]

    p10_totals = np.zeros(len(pair_keys), dtype=float)
    p50_totals = np.zeros(len(pair_keys), dtype=float)
    p90_totals = np.zeros(len(pair_keys), dtype=float)
    p10_daily_list: list[np.ndarray] = []
    p50_daily_list: list[np.ndarray] = []
    p90_daily_list: list[np.ndarray] = []

    for step in range(1, horizon_days + 1):
        f_date = last_date + pd.Timedelta(days=step)
        is_hol = 1 if (f_date.month, f_date.day) in HOLIDAY_MONTH_DAYS else 0

        batch_rows = []
        for idx, (s_id, p_id) in enumerate(pair_keys):
            hist = histories[(s_id, p_id)]
            n = len(hist)
            lag_7 = hist[-7] if n >= 7 else float(np.mean(hist))
            lag_14 = hist[-14] if n >= 14 else lag_7
            lag_28 = hist[-28] if n >= 28 else lag_14
            w7 = hist[-7:]
            w14 = hist[-14:]
            w28 = hist[-28:]
            meta_row = latest_meta.iloc[idx]

            batch_rows.append(
                {
                    "date": f_date,
                    "store_id": s_id,
                    "product_id": p_id,
                    "category": str(meta_row["category"]),
                    "price": float(meta_row["price"]),
                    "promotion": 0,
                    "is_holiday": is_hol,
                    "temperature": float(meta_row["temperature"]),
                    "lag_7": float(lag_7),
                    "lag_14": float(lag_14),
                    "lag_28": float(lag_28),
                    "rolling_mean_7": float(np.mean(w7)),
                    "rolling_std_7": float(np.std(w7, ddof=1)) if len(w7) > 1 else 0.0,
                    "rolling_mean_14": float(np.mean(w14)),
                    "rolling_mean_28": float(np.mean(w28)),
                    "rolling_std_28": float(np.std(w28, ddof=1)) if len(w28) > 1 else 0.0,
                }
            )

        batch_df = pd.DataFrame(batch_rows)
        batch_df = add_calendar_features(batch_df)
        for col in CATEGORICAL_COLUMNS:
            batch_df[col] = pd.Categorical(
                batch_df[col].astype(str), categories=category_levels[col]
            )

        X_batch = batch_df[FEATURE_COLUMNS]
        pred_10 = np.maximum(0.0, models["p10"].predict(X_batch))
        pred_50 = np.maximum(0.0, models["p50"].predict(X_batch))
        pred_90 = np.maximum(0.0, models["p90"].predict(X_batch))

        pred_10 = np.minimum(pred_10, pred_50)
        pred_90 = np.maximum(pred_90, pred_50)

        p10_totals += pred_10
        p50_totals += pred_50
        p90_totals += pred_90
        p10_daily_list.append(pred_10)
        p50_daily_list.append(pred_50)
        p90_daily_list.append(pred_90)

        for idx, key in enumerate(pair_keys):
            histories[key].append(float(pred_50[idx]))

    summary = latest_meta[["store_id", "product_id", "category", "price", "current_stock"]].copy()
    summary["forecast_p10_total"] = np.round(p10_totals, 1)
    summary["forecast_p50_total"] = np.round(p50_totals, 1)
    summary["forecast_p90_total"] = np.round(p90_totals, 1)
    summary["avg_daily_p50"] = np.round(p50_totals / horizon_days, 2)
    summary["avg_daily_p10"] = np.round(p10_totals / horizon_days, 2)
    summary["avg_daily_p90"] = np.round(p90_totals / horizon_days, 2)
    summary["expected_revenue"] = np.round(summary["forecast_p50_total"] * summary["price"], 2)
    return summary
