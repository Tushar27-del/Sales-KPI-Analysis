import pandas as pd
import numpy as np

from model.ml_pipeline import build_customer_segments, build_ml_insights, validate_sales_dataframe


def test_ml_pipeline_missing_values_duplicates_and_forecast():
    dates = pd.date_range("2024-01-01", periods=14, freq="D")
    df = pd.DataFrame({
        "customer_name": ["A"] * 7 + ["B"] * 7,
        "product": ["Laptop"] * 14,
        "amount": [100, 120, None, 130, 125, 140, 150,
                   160, 155, 170, 180, np.nan, 190, 200],
        "profit": [20, 22, 25, 30, 25, 35, 40,
                   45, 38, 42, 50, 45, 55, 60],
        "quantity": [1, 2, 1, 3, 2, 3, 4, 4, 3, 5, 5, 4, 6, 7],
        "date": list(dates.strftime("%Y-%m-%d")),
        "region": ["North"] * 14,
    })
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    validation = validate_sales_dataframe(df)
    assert validation["valid"]

    result = build_ml_insights(df, horizon=7)
    assert result.success
    assert result.data["forecast"]["available"]
    assert len(result.data["forecast"]["forecast"]) == 7
    assert "available" in result.data["customer_segments"]
    assert "available" in result.data["anomaly_detection"]
    assert result.data["visualizations"]["monthly_revenue"]
    assert result.data["visualizations"]["product_revenue"][0]["label"] == "Laptop"
    assert result.data["visualizations"]["region_revenue"][0]["label"] == "North"


def test_ml_pipeline_invalid_dataset():
    result = build_ml_insights(pd.DataFrame({"foo": [1, 2, 3]}))
    assert not result.success
    assert result.status == "validation_error"


def test_ml_pipeline_constant_revenue():
    df = pd.DataFrame({
        "customer_name": ["A", "B", "C"],
        "amount": [100.0, 100.0, 100.0],
        "date": ["2024-01-01", "2024-01-02", "2024-01-03"],
    })
    result = build_ml_insights(df)
    assert result.success
    assert not result.data["forecast"]["available"]


def test_single_holdout_forecast_reports_r2_as_unavailable():
    df = pd.DataFrame({
        "amount": [10, 15, 13, 18, 20, 17, 24],
        "date": pd.date_range("2024-01-01", periods=7).strftime("%Y-%m-%d"),
    })

    result = build_ml_insights(df)

    assert result.success
    assert result.data["forecast"]["metrics"]["R2"] is None


def test_large_customer_segmentation_uses_all_customers_and_reports_full_summary():
    customer_count = 10001
    df = pd.DataFrame({
        "customer_name": [f"Customer {index}" for index in range(customer_count)],
        "amount": np.arange(1, customer_count + 1, dtype=float),
    })

    result = build_customer_segments(df, preprocessed=True)

    assert result["available"]
    assert result["model"] == "MiniBatch K-Means"
    assert result["total_customers"] == customer_count
    assert len(result["customers"]) == 200
    assert sum(row["customer_count"] for row in result["summary"]) == customer_count
