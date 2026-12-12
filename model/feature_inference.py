import re
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd

from model.__amount_normalization__ import normalize_amount_series





_CANONICAL_FIELDS = ["customer_name", "product", "amount", "date", "region"]


def _normalize_header(s: str) -> str:
    s = str(s)
    s = s.strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9_]+", "_", s)
    return s


def _header_has_any(header: str, needles) -> bool:
    h = header.lower()
    return any(n in h for n in needles)


def _parseable_datetime_ratio(series: pd.Series, sample_size: int = 500) -> float:
    s = series
    if s is None:
        return 0.0
    if isinstance(s, pd.DataFrame):
        if s.shape[1] == 0:
            return 0.0
        s = s.iloc[:, 0]
    if not isinstance(s, pd.Series):
        s = pd.Series(s)
    # sample for speed
    if len(s) > sample_size:
        s = s.sample(sample_size, random_state=42)
    parsed = pd.to_datetime(s, errors="coerce", utc=False, infer_datetime_format=True)
    ok = parsed.notna().mean() if len(parsed) else 0.0
    return float(ok)


def _numericish_ratio(series: pd.Series, sample_size: int = 500) -> float:
    """Return fraction of values that can be coerced into numbers.

    Defensive against unexpected dtypes (e.g., already numeric, or numpy arrays).
    The error this fixes: "AttributeError: 'DataFrame' object has no attribute 'str'".
    """
    s = series
    if s is None:
        return 0.0

    # If a DataFrame is accidentally passed, take its first column (best-effort)
    # so downstream .str usage doesn't crash.
    if isinstance(s, pd.DataFrame):
        if s.shape[1] == 0:
            return 0.0
        s = s.iloc[:, 0]

    # If it's not a Series after that, try coercing to Series
    if not isinstance(s, pd.Series):
        s = pd.Series(s)

    if len(s) == 0:
        return 0.0

    if len(s) > sample_size:
        s = s.sample(sample_size, random_state=42)

    # Convert common money formats: remove commas/spaces but keep digits/dot/minus
    str_s = s.astype(str)
    # use .astype(str) instead of relying on string dtype; ensure we still have a Series
    str_s = str_s.str.strip()
    cleaned = (
        str_s
        .str.replace(r"\$", "", regex=True)
        .str.replace(r",", "", regex=True)
        .str.replace(r"\s+", "", regex=True)
    )
    numeric = pd.to_numeric(cleaned, errors="coerce")
    ok = numeric.notna().mean() if len(numeric) else 0.0
    return float(ok)



def _currency_detect(df: pd.DataFrame, amount_col: str) -> Tuple[bool, str]:
    """Detect if amount is likely USD-based.

    Returns: (is_usd, reason)
    """
    try:
        if amount_col not in df.columns:
            return False, "amount_col_missing"
        col = amount_col
        header = _normalize_header(col)
        if _header_has_any(header, ["usd", "dollar", "us$"]):
            return True, "header_currency"

        # value-level detection for '$'
        s = df[col].astype(str)
        sample = s.sample(min(len(s), 500), random_state=42)
        has_dollar = sample.str.contains(r"\$", regex=True).any()
        if has_dollar:
            return True, "value_has_dollar_sign"

    except Exception:
        pass
    return False, "not_usd"


def infer_sales_roles(df: pd.DataFrame) -> Dict[str, Dict[str, object]]:
    """Infer which columns correspond to our canonical schema.

    Output format:
      {
        "customer_name": {"column": <col or None>, "confidence": float, "reason": str},
        ...
        "amount": {...},
      }

    The function is defensive: it may return None for optional roles.
    """
    if df is None or df.empty:
        return {
            "customer_name": {"column": None, "confidence": 0.0, "reason": "empty_df"},
            "product": {"column": None, "confidence": 0.0, "reason": "empty_df"},
            "amount": {"column": None, "confidence": 0.0, "reason": "empty_df"},
            "date": {"column": None, "confidence": 0.0, "reason": "empty_df"},
            "region": {"column": None, "confidence": 0.0, "reason": "empty_df"},
        }

    # Defensive: if CSV header normalization creates duplicate columns, df[c] will return a DataFrame
    # which later breaks `.str` usage. Keep only the first occurrence of each column label.
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()

    cols = list(df.columns)
    norm_headers = {_c: _normalize_header(_c) for _c in cols}

    # Score each column for each role
    role_scores = {r: [] for r in _CANONICAL_FIELDS}

    for c in cols:
        h = norm_headers[c]


        # amount score
        amount_keywords = [
            "rev", "revenue", "sales", "sale", "spend", "cost", "value", "total", "amount", "price",
            "net", "gross", "invoice", "order", "transaction"
        ]
        amount_kw = 0.0
        if _header_has_any(h, amount_keywords):
            amount_kw = 0.6
        num_ratio = _numericish_ratio(df[c])
        amount_score = amount_kw + 0.4 * num_ratio
        role_scores["amount"].append((c, amount_score, {"num_ratio": num_ratio, "header_kw": amount_kw}))

        # date score
        date_keywords = [
            "date", "order_date", "sale_date", "transaction_date", "purchase_date", "invoice_date",
            "created_at", "timestamp", "time"
        ]
        date_kw = 0.0
        if _header_has_any(h, [k.split("_")[0] for k in date_keywords]) or _header_has_any(h, ["order", "invoice", "transaction", "created", "timestamp"]):
            # mild boost, keywords alone aren't enough
            date_kw = 0.25
        dt_ratio = _parseable_datetime_ratio(df[c])
        date_score = date_kw + 0.75 * dt_ratio
        role_scores["date"].append((c, date_score, {"dt_ratio": dt_ratio, "header_kw": date_kw}))

        # customer/entity score
        customer_keywords = [
            "customer", "client", "buyer", "account", "cust", "user", "shopper",
            "partner", "merchant", "store", "account_name"
        ]
        cust_kw = 0.0
        if _header_has_any(h, customer_keywords):
            cust_kw = 0.45
        # heuristic: entity columns usually have higher cardinality than region/product
        # and are often non-numeric.
        series = df[c]
        # compute cardinality on sample
        sample = series
        if len(sample) > 800:
            sample = sample.sample(800, random_state=42)
        nunique = sample.astype(str).nunique(dropna=True)
        cardinality_ratio = nunique / max(len(sample), 1)
        # avoid numeric columns by checking numericish ratio
        numericish = _numericish_ratio(series)
        card_score = max(0.0, min(1.0, cardinality_ratio * (1.0 - numericish)))
        customer_score = cust_kw + 0.55 * card_score
        role_scores["customer_name"].append((c, customer_score, {"card_ratio": cardinality_ratio, "numericish": numericish, "cust_kw": cust_kw}))

        # product score
        product_keywords = ["product", "item", "sku", "category", "type", "goods", "service", "variant", "model", "code"]
        prod_kw = 0.0
        if _header_has_any(h, product_keywords):
            prod_kw = 0.5
        # product often has moderate cardinality
        nunique = df[c].astype(str).nunique(dropna=True)
        card = nunique / max(len(df), 1)
        prod_card_score = max(0.0, min(1.0, 1.0 - abs(card - 0.05) / 0.05))  # peak around 5% cardinality
        prod_numericish = _numericish_ratio(df[c])
        product_score = prod_kw + 0.5 * (prod_card_score * (1.0 - prod_numericish))
        role_scores["product"].append((c, product_score, {"card": card, "prod_kw": prod_kw}))

        # region score
        region_keywords = ["region", "area", "zone", "location", "city", "state", "country", "territory", "market", "branch", "office", "district", "sector"]
        reg_kw = 0.0
        if _header_has_any(h, region_keywords):
            reg_kw = 0.55
        # region usually has low/moderate cardinality and is non-numeric
        nunique = df[c].astype(str).nunique(dropna=True)
        card = nunique / max(len(df), 1)
        reg_card_score = max(0.0, min(1.0, 1.0 - card * 8.0))  # penalize too many unique values
        numericish = _numericish_ratio(df[c])
        region_score = reg_kw + 0.45 * (reg_card_score * (1.0 - numericish))
        role_scores["region"].append((c, region_score, {"card": card, "reg_kw": reg_kw}))

    def best(role: str) -> Tuple[Optional[str], float, str]:
        candidates = sorted(role_scores[role], key=lambda x: x[1], reverse=True)
        if not candidates:
            return None, 0.0, "no_candidates"
        c, score, extra = candidates[0]
        reason_parts = []
        if isinstance(extra, dict):
            # include key metrics
            for k in ["num_ratio", "dt_ratio", "header_kw", "cust_kw", "reg_kw", "prod_kw", "card_ratio", "numericish"]:
                if k in extra:
                    reason_parts.append(f"{k}={extra[k]:.3f}" if isinstance(extra[k], (float, int)) else f"{k}={extra[k]}")
        reason = ",".join(reason_parts) if reason_parts else "heuristic_best"
        return c, float(score), reason

    roles: Dict[str, Dict[str, object]] = {}
    for r in _CANONICAL_FIELDS:
        col, conf, reason = best(r)
        roles[r] = {"column": col, "confidence": conf, "reason": reason}

    # If confidence too low, treat as missing
    # Keep amount/date/customer_name as required-ish; product/region optional.
    # These thresholds are conservative.
    for required in ["amount", "date", "customer_name"]:
        if roles[required]["column"] is None or roles[required]["confidence"] < 0.35:
            roles[required]["column"] = None
            roles[required]["confidence"] = float(roles[required]["confidence"])

    # product/region can be optional; no hard threshold.
    return roles


def apply_canonical_transform(
    df: pd.DataFrame,
    roles: Dict[str, Dict[str, object]],
    *,
    amount_fx_rate_to_inr: Optional[float] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Rename/infer and coerce into canonical schema.

    Returns:
      (canonical_df, info)

    Canonical columns always: customer_name, product, amount, date, region
    Missing optional columns are filled with defaults.
    """
    info = {"roles": roles, "fx": {"applied": False, "rate": None}}

    missing_required = [k for k in ["amount", "date", "customer_name"] if roles[k].get("column") is None]
    if missing_required:
        raise ValueError("Missing required roles: " + ",".join(missing_required))

    canon = pd.DataFrame()

    for canon_field in _CANONICAL_FIELDS:
        src = roles[canon_field].get("column")
        if src is None:
            # optional
            if canon_field == "product":
                canon[canon_field] = "Unknown"
            elif canon_field == "region":
                canon[canon_field] = "Unknown"
            else:
                # shouldn't happen for required due to checks above
                canon[canon_field] = None
        else:
            source_data = df[src]
            if isinstance(source_data, pd.DataFrame):
                if source_data.shape[1] == 0:
                    source_data = pd.Series([None] * len(df), index=df.index)
                else:
                    source_data = source_data.iloc[:, 0]
            canon[canon_field] = source_data

    # Coerce date
    canon["date"] = pd.to_datetime(canon["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    if canon["date"].isna().all():
        raise ValueError("Could not parse date column into YYYY-MM-DD")
    canon = canon[canon["date"].notna()].copy()

    # Coerce amount (supports nulls, currency symbols, commas, parentheses negatives)
    canon["amount"] = normalize_amount_series(canon["amount"])



    # FX conversion to INR if requested
    if amount_fx_rate_to_inr is not None:
        try:
            canon["amount"] = canon["amount"].astype(float) * float(amount_fx_rate_to_inr)
            info["fx"] = {"applied": True, "rate": float(amount_fx_rate_to_inr)}
        except Exception:
            # don't hard fail; keep original amounts
            info["fx"] = {"applied": False, "rate": None}

    # Clean categorical text
    for c in ["customer_name", "product", "region"]:
        canon[c] = canon[c].astype(str).str.strip()

    return canon, info

