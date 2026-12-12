import numpy as np
import pandas as pd

from model.__amount_normalization__ import normalize_amount_series
from app import map_columns


def test_normalize_amount_series_mixed_types():
    s = pd.Series(["100", 200.5, None, "", "null", "N/A", np.nan, "(300)", "-50", "$1,234.56", "₹2,000"])
    out = normalize_amount_series(s, fillna_value=0.0)
    assert isinstance(out, pd.Series)
    assert out.dtype == float
    # spot checks
    assert out.iloc[0] == 100.0
    assert out.iloc[1] == 200.5
    assert out.iloc[2] == 0.0
    assert out.iloc[7] == -300.0
    assert out.iloc[8] == -50.0
    assert abs(out.iloc[9] - 1234.56) < 1e-9
    assert abs(out.iloc[10] - 2000.0) < 1e-9


def test_normalize_amount_series_scalar():
    out = normalize_amount_series("(1,234.56)")
    assert isinstance(out, pd.Series)
    assert len(out) == 1
    assert abs(out.iloc[0] + 1234.56) < 1e-9


def test_superstore_style_headers_map_without_duplicate_canonical_columns():
    df = pd.DataFrame([{
        'Row ID': 1,
        'Customer ID': 'DP-13000',
        'Customer Name': 'Darren Powers',
        'Product Name': 'Message Book',
        'Sales': 16.448,
        'Order Date': '1/3/2023',
        'Region': 'Central',
    }])

    mapped, missing, mapping = map_columns(df)

    assert missing == []
    assert mapped.columns.tolist().count('customer_name') == 1
    assert mapped.columns.tolist().count('region') == 1
    assert mapped['customer_name'].iloc[0] == 'Darren Powers'
    assert mapped['amount'].iloc[0] == 16.448
    assert mapped['product'].iloc[0] == 'Message Book'
    assert mapped['region'].iloc[0] == 'Central'

