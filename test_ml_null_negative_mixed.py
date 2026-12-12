import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import UndefinedMetricWarning

from model.kmeans_model import run_kmeans
from model.logistic_regression_model import train_logistic_regression
from model.random_forest_model import train_random_forest


def _make_df():
    # Minimal but non-trivial dataset
    dates = pd.date_range('2024-01-01', periods=9, freq='D')
    rows = []
    customers = ["A", "B", "C", "D"]
    amounts = ["$1,200.50", "(300.00)", None, "1000", -50.0, "null", "N/A", "250", 0]

    # build rows: repeat customers across dates
    for i, d in enumerate(dates):
        cust = customers[i % len(customers)]
        amt = amounts[i]
        rows.append({"customer_name": cust, "product": "P", "amount": amt, "date": d.strftime('%Y-%m-%d'), "region": "R"})

    return pd.DataFrame(rows)


def test_kmeans_and_logistic_and_rf_do_not_crash_on_null_negative_mixed():
    df = _make_df()

    # KMeans expects columns customer_name, amount
    clusters = run_kmeans(df[["customer_name", "amount"]], compute_metrics=False, max_customers=50)
    assert isinstance(clusters, list)

    # Logistic regression expects customer_name, amount, date
    with warnings.catch_warnings(record=True) as metric_warnings:
        warnings.simplefilter("always", UndefinedMetricWarning)
        lr = train_logistic_regression(df[["customer_name", "amount", "date"]])
        rf = train_random_forest(df[["customer_name", "amount"]])

    assert 'accuracy' in lr
    assert 'nan' in lr['classification_report'].lower()
    assert not any(issubclass(warning.category, UndefinedMetricWarning) for warning in metric_warnings)

    # Random forest expects customer_name, amount
    assert 'accuracy' in rf
    assert 'nan' in rf['classification_report'].lower()

