import re
from typing import Union

import numpy as np
import pandas as pd


def normalize_amount_series(amount: Union[pd.Series, object], *, fillna_value: float = 0.0) -> pd.Series:
    """Normalize an 'amount' column to float.

    Robust against:
      - nulls / NaN / empty strings / common null markers
      - currency symbols ($, ₹, ฿)
      - commas as thousands separators
      - parentheses negatives: (1,234.56) -> -1234.56
      - mixed inputs (str + float + None)

    Output:
      - pandas Series of dtype float
      - unparseable values -> fillna_value
    """
    s = amount
    if not isinstance(s, pd.Series):
        s = pd.Series(s)

    # Convert to string for safe regex + stripping; keep shape.
    str_s = s.astype(str).str.strip()

    # Normalize common null markers to NaN (so to_numeric => NaN => fill).
    null_markers = {"", "none", "null", "nan", "n/a", "na"}
    is_null = str_s.str.lower().isin(null_markers)
    str_s = str_s.mask(is_null)

    # Handle parentheses negatives: (123.45) -> -123.45
    str_s = str_s.str.replace(r"^\(\s*(.*)\s*\)$", r"-\1", regex=True)

    # Remove currency symbols + thousands separators/spaces
    str_s = (
        str_s
        .str.replace(r"\$", "", regex=True)
        .str.replace(r"₹", "", regex=True)
        .str.replace(r"฿", "", regex=True)
        .str.replace(r",", "", regex=True)
        .str.replace(r"\s+", "", regex=True)
    )

    numeric = pd.to_numeric(str_s, errors="coerce")
    numeric = numeric.fillna(fillna_value).astype(float)
    return numeric


