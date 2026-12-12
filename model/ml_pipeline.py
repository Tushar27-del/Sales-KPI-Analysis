import hashlib
import logging
import time
import json
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from model.__amount_normalization__ import normalize_amount_series


logger = logging.getLogger(__name__)


@dataclass
class MLPipelineResult:
    success: bool
    status: str
    message: str
    data: Dict

    def as_dict(self) -> Dict:
        return {
            "success": self.success,
            "status": self.status,
            "message": self.message,
            "data": self.data,
        }


def dataframe_signature(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "empty"
    digest = hashlib.sha256()
    digest.update(json.dumps(
        [(str(column), str(dtype)) for column, dtype in zip(df.columns, df.dtypes)],
        ensure_ascii=True,
    ).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(df, index=False, categorize=True).values.tobytes())
    digest.update(str(len(df)).encode("ascii"))
    payload = digest.digest()
    return hashlib.sha256(payload).hexdigest()


def validate_sales_dataframe(df: pd.DataFrame, max_rows: int = 250000) -> Dict:
    if df is None or not isinstance(df, pd.DataFrame):
        return {"valid": False, "error": "A tabular dataset is required."}
    if df.empty:
        return {"valid": False, "error": "The uploaded dataset is empty."}
    if len(df) > max_rows:
        return {
            "valid": False,
            "error": f"Dataset exceeds the configured limit of {max_rows:,} rows.",
        }
    if len(df) < 2:
        return {"valid": False, "error": "At least 2 valid records are required."}

    missing_required = [col for col in ("amount", "date") if col not in df.columns]
    if missing_required:
        return {
            "valid": False,
            "error": "Missing required ML columns: " + ", ".join(missing_required),
        }
    return {"valid": True, "error": None}


def preprocess_sales_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    if "amount" in working.columns:
        working["amount"] = normalize_amount_series(working["amount"], fillna_value=np.nan)
    if "profit" in working.columns:
        working["profit"] = normalize_amount_series(working["profit"], fillna_value=np.nan)
    if "quantity" in working.columns:
        working["quantity"] = pd.to_numeric(working["quantity"], errors="coerce")

    if "date" in working.columns:
        working["date"] = pd.to_datetime(working["date"], errors="coerce")

    for col in ("customer_name", "product", "region", "category"):
        if col in working.columns:
            working[col] = working[col].astype("string").str.strip()
            working[col] = working[col].fillna("Unknown")

    working = working.replace([np.inf, -np.inf], np.nan)
    working = working[working["date"].notna()] if "date" in working.columns else working
    if "amount" in working.columns:
        working = working[working["amount"].notna()]
    if len(working):
        working = working.drop_duplicates().reset_index(drop=True)
    return working


def _safe_mape(actual: np.ndarray, predicted: np.ndarray) -> Optional[float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mask = np.abs(actual) > 1e-9
    if not mask.any():
        return None
    return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)


def train_sales_forecast(
    df: pd.DataFrame,
    horizon: int = 30,
    preprocessed: bool = False,
) -> Dict:
    start_time = time.perf_counter()
    working = df if preprocessed else preprocess_sales_dataframe(df)
    if working.empty or len(working) < 7:
        return {
            "available": False,
            "reason": "At least 7 valid dated sales records are required.",
        }

    daily = (
        working.groupby("date", sort=True)
        .agg(
            revenue=("amount", "sum"),
            orders=("amount", "count"),
            profit=("profit", "sum") if "profit" in working.columns else ("amount", "sum"),
        )
        .reset_index()
    )
    daily = daily.sort_values("date").reset_index(drop=True)
    if len(daily) < 7:
        return {"available": False, "reason": "At least 7 distinct sales dates are required."}

    feature_start = time.perf_counter()
    daily["day_index"] = np.arange(len(daily), dtype=float)
    daily["day_of_week"] = daily["date"].dt.day_of_week.astype(float)
    daily["month"] = daily["date"].dt.month.astype(float)
    # Transaction count for a target day is derived from the same sales records,
    # so it is unavailable in advance and leaks information into holdout scoring.
    features = ["day_index", "day_of_week", "month"]

    X = daily[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = daily["revenue"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    feature_engineering_seconds = time.perf_counter() - feature_start
    if y.nunique() < 2:
        return {"available": False, "reason": "Sales revenue is constant; forecasting is not meaningful."}

    test_size = 1 if len(daily) < 20 else max(1, int(round(len(daily) * 0.2)))
    test_size = min(test_size, len(daily) - 3)
    X_train, X_test = X.iloc[:-test_size], X.iloc[-test_size:]
    y_train, y_test = y.iloc[:-test_size], y.iloc[-test_size:]

    training_start = time.perf_counter()
    model = LinearRegression()
    model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - training_start
    prediction_start = time.perf_counter()
    predicted = model.predict(X_test)
    predicted = np.clip(predicted, 0.0, None)
    mae = mean_absolute_error(y_test, predicted)
    rmse = float(np.sqrt(mean_squared_error(y_test, predicted)))
    r2 = float(r2_score(y_test, predicted)) if len(y_test) >= 2 else None
    mape = _safe_mape(y_test.to_numpy(), predicted)

    last_date = daily["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    last_index = float(daily["day_index"].max())
    future = pd.DataFrame({
        "day_index": np.arange(last_index + 1, last_index + horizon + 1, dtype=float),
        "day_of_week": future_dates.day_of_week.astype(float),
        "orders": np.repeat(float(daily["orders"].median()), horizon),
        "month": future_dates.month.astype(float),
    })
    forecast = np.clip(model.predict(future[features]), 0.0, None)
    prediction_seconds = time.perf_counter() - prediction_start

    profit_available = "profit" in working.columns and working["profit"].notna().any()
    profit_forecast = []
    if profit_available:
        profit_daily = working.groupby("date", sort=True)["profit"].sum()
        if len(profit_daily) >= 7 and profit_daily.nunique() >= 2:
            profit_model = LinearRegression()
            profit_X = np.arange(len(profit_daily), dtype=float).reshape(-1, 1)
            profit_model.fit(profit_X, profit_daily.to_numpy(dtype=float))
            future_index = np.arange(len(profit_daily), len(profit_daily) + horizon, dtype=float).reshape(-1, 1)
            profit_forecast = profit_model.predict(future_index).tolist()

    actual_vs_predicted = [
        {"actual": float(actual), "predicted": float(pred), "date": str(date)}
        for date, actual, pred in zip(
            daily["date"].iloc[-test_size:].dt.strftime("%Y-%m-%d"),
            y_test.to_numpy(),
            predicted,
        )
    ]
    return {
        "available": True,
        "model": "Linear Regression",
        "metrics": {
            "MAE": round(float(mae), 2),
            "RMSE": round(rmse, 2),
            "R2": round(r2, 4) if r2 is not None else None,
            "MAPE": round(mape, 2) if mape is not None else None,
        },
        "forecast": [
            {
                "date": date.strftime("%Y-%m-%d"),
                "predicted_revenue": round(float(value), 2),
                "predicted_profit": round(float(profit_forecast[i]), 2) if i < len(profit_forecast) else None,
            }
            for i, (date, value) in enumerate(zip(future_dates, forecast))
        ],
        "actual_vs_predicted": actual_vs_predicted,
        "daily_trend": [
            {"date": date.strftime("%Y-%m-%d"), "revenue": round(float(value), 2)}
            for date, value in zip(daily["date"], daily["revenue"])
        ],
        "execution_seconds": round(time.perf_counter() - start_time, 4),
        "timings": {
            "feature_engineering_seconds": round(feature_engineering_seconds, 4),
            "training_seconds": round(training_seconds, 4),
            "prediction_seconds": round(prediction_seconds, 4),
        },
    }


def build_customer_segments(df: pd.DataFrame, max_customers: int = 200, preprocessed: bool = False) -> Dict:
    start_time = time.perf_counter()
    working = df if preprocessed else preprocess_sales_dataframe(df)
    if "customer_name" not in working.columns or "amount" not in working.columns:
        return {"available": False, "reason": "Customer name and amount columns are required."}
    if len(working) < 3:
        return {"available": False, "reason": "At least 3 valid customer records are required."}

    customers = working.groupby("customer_name", observed=True).agg(
        total_amount=("amount", "sum"),
        frequency=("amount", "count"),
    ).reset_index()
    customers = customers.replace([np.inf, -np.inf], np.nan).dropna()
    if len(customers) < 3:
        return {"available": False, "reason": "At least 3 distinct customers are required."}

    features = customers[["total_amount", "frequency"]].astype(float)
    if features.nunique().max() < 2:
        return {"available": False, "reason": "Customer features are constant."}

    scaled = StandardScaler().fit_transform(features)
    if len(customers) > 10000:
        from sklearn.cluster import MiniBatchKMeans

        model = MiniBatchKMeans(
            n_clusters=3,
            random_state=42,
            batch_size=1024,
            n_init=3,
        )
        model_name = "MiniBatch K-Means"
    else:
        from sklearn.cluster import KMeans

        model = KMeans(n_clusters=3, random_state=42, n_init=10)
        model_name = "K-Means"
    clusters = model.fit_predict(scaled)
    customers["cluster"] = clusters
    means = customers.groupby("cluster")["total_amount"].mean().sort_values()
    labels = {
        int(means.index[0]): "Low Value",
        int(means.index[1]): "Medium Value",
        int(means.index[2]): "High Value",
    }
    customers["segment"] = customers["cluster"].map(labels)

    summary = customers.groupby("segment").agg(
        customer_count=("customer_name", "count"),
        average_spend=("total_amount", "mean"),
    ).reset_index()
    display_customers = customers.sort_values("total_amount", ascending=False).head(max_customers)
    return {
        "available": True,
        "model": model_name,
        "customers": display_customers.drop(columns=["cluster"]).to_dict(orient="records"),
        "summary": summary.to_dict(orient="records"),
        "total_customers": int(len(customers)),
        "execution_seconds": round(time.perf_counter() - start_time, 4),
    }


def build_anomaly_detection(df: pd.DataFrame, contamination: float = 0.08, preprocessed: bool = False) -> Dict:
    start_time = time.perf_counter()
    working = df if preprocessed else preprocess_sales_dataframe(df)
    if len(working) < 10:
        return {"available": False, "reason": "At least 10 valid sales records are required."}

    daily = working.groupby("date", sort=True).agg(
        revenue=("amount", "sum"),
        orders=("amount", "count"),
    ).reset_index()
    if len(daily) < 10:
        return {"available": False, "reason": "At least 10 distinct sales dates are required."}

    features = daily[["revenue", "orders"]].replace([np.inf, -np.inf], np.nan).dropna()
    if features.nunique().max() < 2:
        return {"available": False, "reason": "Daily revenue and order features are constant."}

    from sklearn.ensemble import IsolationForest

    scaled = StandardScaler().fit_transform(features)
    model = IsolationForest(
        n_estimators=100,
        contamination=min(contamination, 0.49),
        random_state=42,
    )
    predictions = model.fit_predict(scaled)
    anomaly_indexes = np.flatnonzero(predictions == -1)
    anomalies = [
        {
            "date": str(daily.iloc[index]["date"].strftime("%Y-%m-%d")),
            "revenue": round(float(daily.iloc[index]["revenue"]), 2),
            "orders": int(daily.iloc[index]["orders"]),
        }
        for index in anomaly_indexes
    ]
    return {
        "available": True,
        "model": "Isolation Forest",
        "anomaly_count": len(anomalies),
        "anomalies": anomalies,
        "execution_seconds": round(time.perf_counter() - start_time, 4),
    }


def build_ml_visualizations(df: pd.DataFrame) -> Dict:
    visualizations = {}
    if "date" in df.columns and "amount" in df.columns:
        dated = df.loc[df["date"].notna(), ["date", "amount"]].copy()
        if not dated.empty:
            dated["month"] = dated["date"].dt.to_period("M").astype(str)
            monthly = dated.groupby("month", sort=True)["amount"].sum()
            visualizations["monthly_revenue"] = [
                {"label": str(label), "value": round(float(value), 2)}
                for label, value in monthly.items()
            ]

            dated["weekday"] = dated["date"].dt.day_name()
            weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            weekdays = dated.groupby("weekday")["amount"].sum().reindex(weekday_order).dropna()
            visualizations["weekday_revenue"] = [
                {"label": str(label), "value": round(float(value), 2)}
                for label, value in weekdays.items()
            ]

    for column, key in (("product", "product_revenue"), ("region", "region_revenue")):
        if column in df.columns:
            totals = (
                df.groupby(column, dropna=False)["amount"]
                .sum()
                .sort_values(ascending=False)
                .head(10)
            )
            visualizations[key] = [
                {"label": str(label) if pd.notna(label) else "Unknown", "value": round(float(value), 2)}
                for label, value in totals.items()
            ]
    return visualizations


def build_ml_insights(
    df: pd.DataFrame,
    horizon: int = 30,
    mode: str = "fast",
    preprocessed_df: Optional[pd.DataFrame] = None,
    baseline_data: Optional[Dict] = None,
) -> MLPipelineResult:
    pipeline_start = time.perf_counter()
    validation = validate_sales_dataframe(df)
    if not validation["valid"]:
        return MLPipelineResult(False, "validation_error", validation["error"], {})

    preprocessing_start = time.perf_counter()
    clean = preprocessed_df if preprocessed_df is not None else preprocess_sales_dataframe(df)
    preprocessing_seconds = time.perf_counter() - preprocessing_start if preprocessed_df is None else 0.0
    if clean.empty:
        return MLPipelineResult(False, "validation_error", "No valid sales rows remain after preprocessing.", {})

    forecast = (
        baseline_data.get("forecast", {})
        if mode == "advanced" and baseline_data
        else train_sales_forecast(clean, horizon=horizon, preprocessed=True)
    )
    segments = {"available": False, "reason": "Run advanced analysis to generate customer segments."}
    anomalies = {"available": False, "reason": "Run advanced analysis to detect daily anomalies."}
    if mode == "advanced":
        segments = build_customer_segments(clean, preprocessed=True)
        anomalies = build_anomaly_detection(clean, preprocessed=True)

    recommendations = []
    if forecast.get("available"):
        metrics = forecast["metrics"]
        recommendations.append("Monitor the forecast's test-set MAE and RMSE before using it for operational commitments.")
    if mode == "advanced" and segments.get("available"):
        summary = {row["segment"]: row["customer_count"] for row in segments["summary"]}
        recommendations.append(
            f"Prioritize retention campaigns for {summary.get('High Value', 0)} high-value customers."
        )
        recommendations.append("Create targeted reactivation campaigns for low-value customer groups.")
    if "profit" in clean.columns and clean["profit"].notna().any():
        recommendations.append("Use profit forecasts alongside revenue to avoid promoting low-margin products.")

    data = {
        "row_count": int(len(clean)),
        "duplicate_rows_removed": int(len(df) - len(clean)),
        "forecast": forecast,
        "customer_segments": segments,
        "anomaly_detection": anomalies,
        "visualizations": build_ml_visualizations(clean),
        "recommendations": recommendations,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "timings": {
            "preprocessing_seconds": round(preprocessing_seconds, 4),
            "feature_engineering_seconds": forecast.get("timings", {}).get("feature_engineering_seconds", 0.0),
            "model_training_seconds": forecast.get("timings", {}).get("training_seconds", 0.0),
            "prediction_seconds": forecast.get("timings", {}).get("prediction_seconds", 0.0),
            "pipeline_seconds": round(time.perf_counter() - pipeline_start, 4),
        },
        "mode": mode,
    }
    return MLPipelineResult(True, "completed", "ML insights generated successfully.", data)
