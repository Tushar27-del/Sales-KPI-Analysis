import os, sqlite3, sys, datetime, logging, time, threading, copy, json, uuid
import io
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, g, send_file, jsonify, session


from werkzeug.utils import secure_filename

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'model'))
from feature_inference import infer_sales_roles, apply_canonical_transform


sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'model'))
from kmeans_model import run_kmeans
from logistic_regression_model import train_logistic_regression
from random_forest_model import train_random_forest
from model.ml_pipeline import build_ml_insights, dataframe_signature, preprocess_sales_dataframe

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'sales_kpi_secret')
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024
DATABASE = os.path.join(os.path.dirname(__file__), 'sales_kpi.db')


@app.errorhandler(413)
def file_too_large(error):
    flash('The uploaded file exceeds the 50 MB limit.', 'error')
    return redirect(url_for('upload'))

# ── Column aliases: accept many common column name variations ──
COLUMN_ALIASES = {
    'customer_name': [
        'customer_name', 'customer', 'name', 'client', 'client_name', 'buyer',
        'sales_rep', 'rep', 'salesperson', 'sales_person', 'agent', 'employee',
        'customer_id', 'cust_name', 'cust'
    ],
    'product': [
        # common variants
        'product', 'product_name', 'item', 'item_name', 'goods', 'service',
        'product_category', 'category', 'product_type', 'type',
        # identifiers / codes
        'sku', 'product_id', 'prod', 'prod_name',
        'product_code', 'item_code', 'sku_code',
        'upc', 'ean', 'barcode',
        # manufacturing / catalog terms
        'material', 'part', 'model', 'variant'
    ],
    'amount': [
        'amount', 'sales', 'sale', 'price', 'revenue', 'total', 'value', 'cost',
        'sales_amount', 'sale_amount', 'total_amount', 'total_sales',
        'unit_price', 'selling_price', 'net_amount', 'gross_amount',
        'invoice_amount', 'order_amount', 'transaction_amount'
    ],
    'date': [
        'date', 'order_date', 'sale_date', 'transaction_date', 'purchase_date',
        'invoice_date', 'billing_date', 'created_date', 'created_at', 'timestamp'
    ],
    'region': [
        'region', 'area', 'zone', 'location', 'city', 'state', 'country', 'territory',
        'region_and_sales_rep', 'market', 'branch', 'office', 'district', 'sector'
    ],
}


def _normalize_header_series(cols: pd.Index) -> pd.Index:
    return (
        cols.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
        .str.replace(r"[^a-z0-9_]+", "_", regex=True)
    )


def _keyword_semantic_map(header: str):
    h = header.lower()

    # amount-like
    amount_roots = [
        "rev", "revenue", "sales", "sale", "spend", "cost", "value", "total", "amount", "price",
        "net", "gross", "order_amount", "transaction_amount", "invoice_amount"
    ]
    if any(r in h for r in amount_roots):
        return "amount"

    # customer-like
    customer_roots = ["cust", "customer", "client", "buyer", "patron", "shopper", "account", "user"]
    if any(r in h for r in customer_roots):
        return "customer_name"

    # date-like
    date_roots = [
        "date", "order_date", "sale_date", "transaction_date", "purchase_date", "invoice_date",
        "created_at", "timestamp", "time"
    ]
    if any(r in h for r in date_roots):
        return "date"

    # product-like
    product_roots = [
        "product", "item", "sku", "service", "goods",
        "category", "type",
        # codes / identifiers
        "code", "product_code", "item_code", "sku_code", "upc", "ean", "barcode",
        # catalog / catalog terms
        "material", "part", "model", "variant"
    ]
    if any(r in h for r in product_roots):
        return "product"

    # region-like
    region_roots = [
        "region", "area", "zone", "location", "city", "state", "country", "territory", "market",
        "district", "sector", "branch", "office"
    ]
    if any(r in h for r in region_roots):
        return "region"

    return None


def map_columns(df):
    """Semantic mapping of CSV headers to our 5 canonical fields.

    Returns:
      (renamed_df, missing_fields, mapping_dict)
    """
    original_cols = df.columns.copy()
    df = df.copy()
    df.columns = _normalize_header_series(df.columns)
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()

    priority_aliases = {
        'customer_name': [
            'customer_name', 'customer', 'name', 'client_name', 'client', 'buyer',
            'customer_id', 'cust_name', 'cust'
        ],
        'amount': [
            'amount', 'sales', 'sale', 'revenue', 'sales_amount', 'sale_amount',
            'total_sales', 'total_amount', 'gross_amount', 'net_amount',
            'invoice_amount', 'order_amount', 'transaction_amount', 'price', 'value', 'total', 'cost'
        ],
        'date': [
            'date', 'order_date', 'sale_date', 'transaction_date', 'purchase_date',
            'invoice_date', 'billing_date', 'created_date', 'created_at', 'timestamp'
        ],
        'product': [
            'product_name', 'product', 'item_name', 'item', 'sku', 'product_category',
            'sub_category', 'service', 'goods', 'product_type', 'type',
            'product_id', 'sku_code', 'product_code', 'item_code'
        ],
        'category': ['category', 'product_category', 'category_name'],
        'profit': ['profit', 'net_profit', 'gross_profit', 'profit_amount', 'profit_margin'],
        'quantity': ['quantity', 'qty', 'units', 'units_sold', 'order_quantity', 'items_sold'],
        'region': [
            'region', 'territory', 'market', 'zone', 'area', 'location', 'district',
            'sector', 'branch', 'office', 'state', 'state_province', 'city', 'country', 'country_region'
        ],
    }

    rename_map = {}
    used_targets = set()

    # Exact, ordered matching is intentionally more reliable than keyword matching.
    for standard, aliases in priority_aliases.items():
        if standard in df.columns:
            used_targets.add(standard)
            continue
        for candidate in aliases:
            if candidate in df.columns:
                rename_map[candidate] = standard
                used_targets.add(standard)
                break

    # Semantic fallback for less common or human-written headers.
    for col in df.columns:
        if col in rename_map:
            continue
        target = _keyword_semantic_map(col)
        if target and target not in used_targets:
            rename_map[col] = target
            used_targets.add(target)

    df = df.rename(columns=rename_map)
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()
    missing = [c for c in COLUMN_ALIASES if c not in df.columns]

    # Provide mapping from canonical field -> original header (best-effort)
    canonical_to_original = {}
    for original in _normalize_header_series(original_cols):
        if original in rename_map:
            canonical_to_original[rename_map[original]] = original

    return df, missing, canonical_to_original


# ── DB helpers ────────────────────────────────────────────────

DB_QUERIES_FILE = os.path.join(os.path.dirname(__file__), 'database_queries.sql')


def _sql_literal(v):
    """Best-effort literal formatting for logging only."""
    if v is None:
        return 'NULL'
    if isinstance(v, (int, float)):
        return str(v)
    # keep it simple for sqlite: quote strings, escape single quotes
    s = str(v).replace("'", "''")
    return "'" + s + "'"


def log_sql_execution(sql: str, params=None):
    """Append executed SQL into database_queries.sql (logging only)."""
    try:
        import datetime
        ts = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        params = params or []
        params_line = ', '.join(_sql_literal(p) for p in params)

        with open(DB_QUERIES_FILE, 'a', encoding='utf-8') as f:
            f.write('\n-- ============================================\n')
            f.write(f"-- Executed: {ts}\n")
            f.write('-- SQL:\n')
            f.write(sql.strip() + ('\n' if not sql.strip().endswith(';') else '') )
            f.write(f"-- Params: {params_line}\n")
    except Exception:
        # Logging should never break the app
        pass


class LoggedCursor(sqlite3.Cursor):
    def execute(self, sql, parameters=()):
        log_sql_execution(sql, parameters)
        return super().execute(sql, parameters)

    def executemany(self, sql, seq_of_parameters):
        # Log only the first few to avoid huge lines
        try:
            first = list(seq_of_parameters)[:5]
            log_sql_execution(sql, first[0] if first else ())
        except Exception:
            log_sql_execution(sql, ())
        return super().executemany(sql, seq_of_parameters)


class LoggedConnection(sqlite3.Connection):
    def cursor(self, factory=LoggedCursor):
        return super().cursor(factory=factory)


def get_db():
    if '_db' not in g:
        g._db = sqlite3.connect(DATABASE, factory=LoggedConnection)
        g._db.row_factory = sqlite3.Row
    return g._db



@app.teardown_appcontext
def close_db(e=None):
    db = g.pop('_db', None)
    if db:
        db.close()


def _dashboard_kpi_context(db, where: str, params: list, start_date: str = '', end_date: str = ''):
    kpi = dict(db.execute(
        "SELECT COUNT(*) total_orders, COUNT(amount) amount_rows, SUM(amount) total_sales, "
        "COUNT(DISTINCT customer_name) total_customers, "
        "COUNT(profit) profit_rows, SUM(profit) total_profit, "
        "COUNT(quantity) quantity_rows, SUM(quantity) total_quantity "
        "FROM sales_data " + where, params
    ).fetchone())
    kpi['revenue_available'] = (
        kpi['total_orders'] > 0 and kpi['amount_rows'] == kpi['total_orders']
    )
    kpi['profit_available'] = (
        kpi['total_orders'] > 0 and kpi['profit_rows'] == kpi['total_orders']
    )
    kpi['quantity_available'] = (
        kpi['total_orders'] > 0 and kpi['quantity_rows'] == kpi['total_orders']
    )
    kpi['total_sales'] = float(kpi['total_sales'] or 0)
    kpi['total_profit'] = float(kpi['total_profit'] or 0)
    kpi['total_quantity'] = float(kpi['total_quantity'] or 0)
    kpi['avg_order_value'] = round(kpi['total_sales'] / kpi['total_orders'], 2) if kpi['total_orders'] else 0
    kpi['profit_margin'] = (
        round(kpi['total_profit'] / kpi['total_sales'] * 100, 2)
        if kpi['profit_available'] and kpi['total_sales'] else None
    )
    kpi.update({
        'total_revenue': kpi['total_sales'],
        'sales_growth': None,
        'revenue_growth': None,
        'profit_growth': None,
        'revenue_growth_note': 'Insufficient dated history for a prior-period comparison',
    })

    if start_date and end_date:
        try:
            current_start = datetime.date.fromisoformat(start_date)
            current_end = datetime.date.fromisoformat(end_date)
            if current_end < current_start:
                return kpi
            period_days = (current_end - current_start).days + 1
            kpi['revenue_growth_note'] = f'Selected period vs previous {period_days}-day period'
        except ValueError:
            logger.info("Skipping dashboard growth comparison because a date filter is invalid")
            return kpi
    else:
        date_filters = []
        date_params = []
        if start_date:
            date_filters.append("date(date) >= date(?)")
            date_params.append(start_date)
        if end_date:
            date_filters.append("date(date) <= date(?)")
            date_params.append(end_date)
        bounds_sql = "SELECT MIN(date(date)) first_date, MAX(date(date)) last_date FROM sales_data WHERE date(date) IS NOT NULL"
        if date_filters:
            bounds_sql += " AND " + " AND ".join(date_filters)
        bounds = db.execute(bounds_sql, date_params).fetchone()
        try:
            if not bounds or not bounds['first_date'] or not bounds['last_date']:
                return kpi
            first_date = datetime.date.fromisoformat(bounds['first_date'])
            current_end = datetime.date.fromisoformat(bounds['last_date'])
            available_days = (current_end - first_date).days + 1
            period_days = min(30, available_days // 2)
            if period_days < 1:
                return kpi
            current_start = current_end - datetime.timedelta(days=period_days - 1)
            kpi['revenue_growth_note'] = (
                f'Latest {period_days} days vs previous {period_days} days; dated sales only'
            )
        except (TypeError, ValueError):
            logger.info("Skipping dashboard growth comparison because dataset dates are invalid")
            return kpi

    previous_end = current_start - datetime.timedelta(days=1)
    previous_start = current_start - datetime.timedelta(days=period_days)
    period_sql = (
        "SELECT COUNT(*) orders, COUNT(amount) amount_rows, COUNT(profit) profit_rows, "
        "COALESCE(SUM(amount),0) revenue, COALESCE(SUM(profit),0) profit "
        "FROM sales_data WHERE date(date) >= date(?) AND date(date) <= date(?)"
    )
    current = db.execute(period_sql, (current_start.isoformat(), current_end.isoformat())).fetchone()
    previous = db.execute(period_sql, (previous_start.isoformat(), previous_end.isoformat())).fetchone()
    current_revenue = float(current['revenue'] or 0)
    previous_revenue = float(previous['revenue'] or 0)
    if (
        current['orders']
        and current['amount_rows'] == current['orders']
        and previous['orders']
        and previous['amount_rows'] == previous['orders']
        and previous_revenue
    ):
        growth = round((current_revenue - previous_revenue) / abs(previous_revenue) * 100, 2)
        kpi['revenue_growth'] = growth
        kpi['sales_growth'] = growth

    current_profit = float(current['profit'] or 0)
    previous_profit = float(previous['profit'] or 0)
    if (
        current['orders']
        and current['profit_rows'] == current['orders']
        and previous['orders']
        and previous['profit_rows'] == previous['orders']
        and previous_profit
    ):
        kpi['profit_growth'] = round(
            (current_profit - previous_profit) / abs(previous_profit) * 100, 2
        )
    return kpi


def _ensure_uploaded_graph_tables(conn):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS uploaded_graph_rows (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            row_json TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS uploaded_graph_columns (
            name TEXT PRIMARY KEY,
            is_numeric INTEGER NOT NULL
        )
        """
    )
    conn.commit()


def init_db():
    conn = sqlite3.connect(DATABASE)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sales_data (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_name TEXT,
            product       TEXT,
            category      TEXT,
            amount        REAL,
            profit        REAL,
            quantity      REAL,
            date          TEXT,
            region        TEXT
        )
        """
    )
    existing_columns = {row[1] for row in conn.execute("PRAGMA table_info(sales_data)").fetchall()}
    for column, column_type in (
        ("category", "TEXT"),
        ("profit", "REAL"),
        ("quantity", "REAL"),
    ):
        if column not in existing_columns:
            conn.execute(f"ALTER TABLE sales_data ADD COLUMN {column} {column_type}")
    # Stores last upload’s column mapping (source->canonical) so the app can be
    # transparent and future-proof across arbitrary sales dataset headers.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS dataset_schema (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uploaded_at TEXT NOT NULL,
            source_filename TEXT,
            column_mapping_json TEXT,
            missing_fields_json TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ml_source_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_name TEXT,
            product TEXT,
            category TEXT,
            amount REAL,
            profit REAL,
            quantity REAL,
            date TEXT,
            region TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS dataset_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uploaded_at TEXT NOT NULL,
            source_filename TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            column_count INTEGER NOT NULL,
            missing_count INTEGER NOT NULL DEFAULT 0,
            duplicate_count INTEGER NOT NULL DEFAULT 0
        )
        """
    )
    _ensure_uploaded_graph_tables(conn)
    conn.commit()
    conn.close()
    _invalidate_ml_cache()


def _coerce_graph_numeric(series):
    values = pd.to_numeric(series, errors='coerce').astype('float64')
    text = series.astype('string').str.strip()
    parenthetical_negative = text.str.match(r'^\(.*\)$', na=False)
    cleaned = text.str.replace(r'[^\d.+-]', '', regex=True)
    cleaned = cleaned.where(
        ~parenthetical_negative,
        '-' + cleaned.str.lstrip('-'),
    )
    fallback = pd.to_numeric(cleaned, errors='coerce').astype('float64')
    return values.where(values.notna(), fallback)



def save_df(df, *, schema_meta: dict | None = None, graph_df=None):
    """Delete old data and insert new dataframe into DB.

    schema_meta (optional): persisted mapping info for debugging/auditing.
    """
    conn = sqlite3.connect(DATABASE)
    _ensure_uploaded_graph_tables(conn)
    conn.execute("DELETE FROM sales_data")

    canonical = df[[c for c in [
        'customer_name', 'product', 'category', 'amount', 'profit',
        'quantity', 'date', 'region'
    ] if c in df.columns]].copy()
    canonical.to_sql('sales_data', conn, if_exists='append', index=False)

    conn.execute("DELETE FROM ml_source_data")
    source = canonical.copy()
    for col in ('category', 'profit', 'quantity'):
        if col in df.columns:
            source[col] = df[col]
    for col in ('category', 'profit', 'quantity'):
        if col not in source.columns:
            source[col] = None
    source = source[[c for c in [
        'customer_name', 'product', 'category', 'amount',
        'profit', 'quantity', 'date', 'region'
    ] if c in source.columns]]
    source.to_sql('ml_source_data', conn, if_exists='append', index=False)

    graph_source = (graph_df if graph_df is not None else df).copy()
    graph_source.columns = [str(column) for column in graph_source.columns]
    graph_source = graph_source.loc[:, ~graph_source.columns.duplicated()]
    conn.execute("DELETE FROM uploaded_graph_rows")
    conn.execute("DELETE FROM uploaded_graph_columns")
    for column in graph_source.columns:
        values = _coerce_graph_numeric(graph_source[column])
        non_null_count = int(graph_source[column].notna().sum())
        is_numeric = (
            non_null_count > 0
            and int(values.notna().sum()) >= max(1, int(non_null_count * 0.8))
            and str(column).strip().lower() != 'date'
        )
        conn.execute(
            "INSERT INTO uploaded_graph_columns (name, is_numeric) VALUES (?, ?)",
            (column, int(is_numeric)),
        )
    if not graph_source.empty:
        graph_rows = json.loads(
            graph_source.to_json(orient='records', date_format='iso', default_handler=str)
        )
        conn.executemany(
            "INSERT INTO uploaded_graph_rows (row_json) VALUES (?)",
            [(json.dumps(row, ensure_ascii=False),) for row in graph_rows],
        )

    if schema_meta is not None:
        import datetime
        conn.execute(
            """INSERT INTO dataset_schema (uploaded_at, source_filename, column_mapping_json, missing_fields_json)
               VALUES (?, ?, ?, ?)""",
            (
                datetime.datetime.now().isoformat(timespec='seconds'),
                schema_meta.get('source_filename'),
                json.dumps(schema_meta.get('column_mapping') or {}),
                json.dumps(schema_meta.get('missing_fields') or []),
            ),
        )

        missing_count = int(df.isna().sum().sum()) if hasattr(df, 'isna') else 0
        duplicate_count = int(df.duplicated().sum()) if hasattr(df, 'duplicated') else 0
        conn.execute(
            """INSERT INTO dataset_history
               (uploaded_at, source_filename, row_count, column_count, missing_count, duplicate_count)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                datetime.datetime.now().isoformat(timespec='seconds'),
                schema_meta.get('source_filename'),
                len(df),
                len(df.columns),
                missing_count,
                duplicate_count,
            ),
        )

    conn.commit()
    conn.close()
    _invalidate_ml_cache()




# ── ML Models - cache results ───────────────────────────────────
_kmeans_cache = None
_kmeans_cache_signature = None


def _compute_signature(df):
    """Create a lightweight signature to know whether cached ML outputs are still valid."""
    return (
        len(df),
        float(df['amount'].min()) if not df.empty else 0.0,
        float(df['amount'].max()) if not df.empty else 0.0,
        str(df['date'].min()) if 'date' in df.columns and not df.empty else '',
        str(df['date'].max()) if 'date' in df.columns and not df.empty else ''
    )


_lr_results = None
_lr_cache_signature = None
_rf_results = None
_rf_cache_signature = None
_ml_insights_cache = None
_ml_insights_signature = None
_ml_results_cache = {}
_ml_preprocessed_signature = None
_ml_preprocessed_data = None
_ml_cache_lock = threading.RLock()
_ml_jobs_lock = threading.Lock()
_ml_jobs = {}
_active_ml_job_id = None
_ml_job_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='sales-ml')


def _invalidate_ml_cache():
    global _ml_insights_cache, _ml_insights_signature, _ml_preprocessed_signature, _ml_preprocessed_data
    lock = globals().get('_ml_cache_lock')
    if lock is None:
        return
    with lock:
        _ml_results_cache.clear()
        _ml_preprocessed_signature = None
        _ml_preprocessed_data = None
        _ml_insights_cache = None
        _ml_insights_signature = None


# ── ROUTES ──────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')





@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            flash('No file selected.', 'error')
            return redirect(request.url)
        allowed_extensions = ('.csv', '.xlsx', '.xls')
        if not file.filename.lower().endswith(allowed_extensions):
            flash('Only CSV and Excel (.xlsx, .xls) files are allowed.', 'error')
            return redirect(request.url)

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            df = None
            if filename.lower().endswith('.csv'):
                # Try multiple encodings
                for enc in ['utf-8', 'utf-8-sig', 'latin1', 'cp1252']:
                    try:
                        df = pd.read_csv(filepath, encoding=enc)
                        break
                    except Exception:
                        continue
            elif filename.lower().endswith('.xlsx'):
                df = pd.read_excel(filepath, engine='openpyxl')
            else:
                df = pd.read_excel(filepath, engine='xlrd')

            if df is None:
                raise ValueError('Could not read CSV with supported encodings.')

            df, missing, _canonical_to_original = map_columns(df)
            graph_source_df = df.copy()

            transform_error = None
            canonical_df = None

            # Prefer the fast path if we already have canonical fields.
            # If missing required fields or types later fail, fall back to
            # infer_sales_roles() + apply_canonical_transform().
            try:
                # Fast-path should NOT be overly strict about optional fields like `product`/`region`.
                # Only require the roles that the DB + ML pipeline truly need.
                required = ['customer_name', 'amount', 'date']
                have_all = all(c in df.columns for c in required)

                # Use fast-path if required roles exist and semantic map did not report missing canonical fields.
                # (If user CSV uses alternate names, map_columns() should rename them correctly.)
                if have_all and not missing:
                    df['date'] = pd.to_datetime(df['date'], errors='coerce').dt.strftime('%Y-%m-%d')
                    from model.__amount_normalization__ import normalize_amount_series
                    df['amount'] = normalize_amount_series(df['amount']).astype(float)

                    df['customer_name'] = df['customer_name'].astype(str).str.strip()
                    df['product'] = df.get('product', 'Unknown').astype(str).str.strip()
                    df['region'] = df.get('region', 'Unknown').astype(str).str.strip()
                    if 'category' in df.columns:
                        df['category'] = df['category'].astype(str).str.strip().replace({'nan': 'Unknown'})
                    for extra in ('profit', 'quantity'):
                        if extra in df.columns:
                            df[extra] = pd.to_numeric(df[extra], errors='coerce')
                    canonical_df = df
                else:
                    missing_required = [c for c in required if c not in df.columns]
                    raise ValueError(
                        "missing_required_columns:" + ','.join(missing_required or []) +
                        "+missing:" + ','.join(missing)
                    )

            except Exception as e:
                transform_error = str(e)
                # Fallback: semantic inference -> canonical transform
                try:
                    roles = infer_sales_roles(df)
                    canonical_df, _info = apply_canonical_transform(df, roles)
                except Exception as e2:
                    transform_error = (transform_error or '') + " | fallback_error=" + str(e2)

            if canonical_df is None:
                # Improve debugging for schema issues
                flash(
                    'Could not normalize your CSV to the required schema. '
                    'Required canonical columns: customer_name, amount, date. '
                    'Optional canonical columns: product, region. '
                    f'Map-layer missing (if any): {missing}. '
                    f'Error: {transform_error}. '
                    'Your CSV columns: ' + ', '.join(pd.read_csv(filepath, nrows=0).columns.tolist()),
                    'error'
                )
                return redirect(request.url)

            # Ensure canonical_df has exactly what DB expects
            # NOTE: Keep upload/schema inference flexible. If canonical transform was used,
            # `product`/`region` may be auto-filled (e.g., "Unknown").
            from model.__amount_normalization__ import normalize_amount_series

            for extra in ('category', 'profit', 'quantity'):
                if extra in canonical_df.columns:
                    canonical_df[extra] = pd.to_numeric(canonical_df[extra], errors='coerce')
            canonical_df = canonical_df[[c for c in [
                'customer_name', 'product', 'category', 'amount',
                'profit', 'quantity', 'date', 'region'
            ] if c in canonical_df.columns]].copy()
            canonical_df['date'] = pd.to_datetime(canonical_df['date'], errors='coerce').dt.strftime('%Y-%m-%d')
            canonical_df['amount'] = normalize_amount_series(canonical_df['amount']).astype(float)

            canonical_df['customer_name'] = canonical_df['customer_name'].astype(str).str.strip()
            canonical_df['product'] = canonical_df['product'].astype(str).str.strip()
            canonical_df['region'] = canonical_df['region'].astype(str).str.strip()

            for column in canonical_df.columns:
                graph_source_df[column] = canonical_df[column].to_numpy()

            # Basic sanity: require at least 1 valid date
            if canonical_df['date'].isna().all():
                flash('Upload failed: date column could not be parsed into YYYY-MM-DD.', 'error')
                return redirect(request.url)

            save_df(
                canonical_df,
                schema_meta={
                    'source_filename': filename,
                    'column_mapping': _canonical_to_original,
                    'missing_fields': missing,
                },
                graph_df=graph_source_df,
            )
            flash(str(len(canonical_df)) + ' records uploaded successfully!', 'success')
            return redirect(url_for('dashboard'))


        except Exception as e:
            flash('Error processing file: ' + str(e), 'error')
            return redirect(request.url)

    return render_template('upload.html')


@app.route('/load-sample')
def load_sample():
    sample_path = os.path.join(os.path.dirname(__file__), 'sample_sales.csv')
    try:
        df = pd.read_csv(sample_path)
        df, missing, mapping = map_columns(df)
        if missing:
            raise ValueError("Sample CSV is missing: " + ", ".join(missing))
        df['date'] = pd.to_datetime(df['date'], errors='coerce').dt.strftime('%Y-%m-%d')
        from model.__amount_normalization__ import normalize_amount_series
        df['amount'] = normalize_amount_series(df['amount']).astype(float)
        df['customer_name'] = df['customer_name'].astype(str).str.strip()
        df['product'] = df.get('product', 'Unknown').astype(str).str.strip()
        df['region'] = df.get('region', 'Unknown').astype(str).str.strip()
        save_df(df[['customer_name', 'product', 'amount', 'date', 'region']])
        flash(f"{len(df)} sample records loaded successfully!", "success")
    except Exception as e:
        flash("Could not load sample data: " + str(e), "error")
    return redirect(url_for('dashboard'))


@app.route('/sample-csv')
def download_sample_csv():
    sample_path = os.path.join(os.path.dirname(__file__), 'sample_sales.csv')
    response = send_file(
        sample_path,
        mimetype='text/csv',
        as_attachment=True,
        download_name='sample_sales.csv',
        conditional=True,
    )
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    return response


@app.route('/data')
def data_management():
    db = get_db()
    rows = db.execute(
        "SELECT * FROM sales_data LIMIT 200"
    ).fetchall()
    preview = [dict(r) for r in rows]
    count_row = db.execute(
        "SELECT COUNT(*) AS row_count FROM sales_data"
    ).fetchone()
    history = [dict(r) for r in db.execute(
        "SELECT * FROM dataset_history ORDER BY id DESC LIMIT 20"
    ).fetchall()]

    columns = list(preview[0].keys()) if preview else [
        'customer_name', 'product', 'category', 'amount', 'profit', 'quantity', 'date', 'region'
    ]
    missing_by_column = {}
    duplicate_count = 0
    if preview:
        df_preview = pd.DataFrame(preview)
        missing_by_column = {c: int(df_preview[c].isna().sum()) for c in df_preview.columns if c != 'id'}
        duplicate_count = int(df_preview.duplicated().sum())
    return render_template(
        'data.html',
        preview=preview,
        columns=columns,
        row_count=int(count_row['row_count']) if count_row else 0,
        missing_by_column=missing_by_column,
        duplicate_count=duplicate_count,
        history=history,
    )


@app.route('/api/data/status')
def data_status_api():
    db = get_db()
    row_count = int(db.execute("SELECT COUNT(*) FROM sales_data").fetchone()[0])
    rows = db.execute("SELECT * FROM sales_data LIMIT 500").fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    missing = {c: int(df[c].isna().sum()) for c in df.columns if c != 'id'} if not df.empty else {}
    return jsonify({
        "success": True,
        "status": "ready" if row_count else "no_data",
        "message": "Dataset ready." if row_count else "No dataset loaded.",
        "data": {
            "row_count": row_count,
            "column_count": len(df.columns) if not df.empty else 0,
            "missing_values": missing,
            "duplicate_rows": int(df.duplicated().sum()) if not df.empty else 0,
        },
    })


@app.route('/export/cleaned-csv')
def export_cleaned_csv():
    db = get_db()
    rows = db.execute("SELECT * FROM sales_data").fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if df.empty:
        flash('No cleaned dataset is available.', 'error')
        return redirect(url_for('data_management'))
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
    df = df.drop_duplicates()
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    output = io.BytesIO(buffer.getvalue().encode('utf-8-sig'))
    response = send_file(
        output,
        mimetype='text/csv',
        as_attachment=True,
        download_name='cleaned_sales_data.csv',
        conditional=True,
    )
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    return response


@app.route('/dashboard')
def dashboard():
    start_date = request.args.get('start_date', '')
    end_date = request.args.get('end_date', '')
    try:

        db = get_db()

        where = "WHERE 1=1"
        params = []
        if start_date:
            where += " AND date >= ?"
            params.append(start_date)
        if end_date:
            where += " AND date <= ?"
            params.append(end_date)

        kpi = _dashboard_kpi_context(db, where, params, start_date, end_date)
        product_analytics = _product_analytics(db, where, params)

        sales_time = [dict(r) for r in db.execute(
            "SELECT date, ROUND(SUM(amount),2) sales FROM sales_data " + where + " GROUP BY date ORDER BY date",
            params
        )]
        sales_product = [dict(r) for r in db.execute(
            "SELECT product, ROUND(SUM(amount),2) sales FROM sales_data " + where + " GROUP BY product ORDER BY sales DESC LIMIT 10",
            params
        )]
        sales_region = [dict(r) for r in db.execute(
            "SELECT region, ROUND(SUM(amount),2) sales FROM sales_data " + where + " GROUP BY region ORDER BY sales DESC",
            params
        )]
        top_customers = [dict(r) for r in db.execute(
            "SELECT customer_name, ROUND(SUM(amount),2) total FROM sales_data " + where + " GROUP BY customer_name ORDER BY total DESC LIMIT 5",
            params
        )]
        monthly_sales = [dict(r) for r in db.execute(
            "SELECT strftime('%Y-%m', date) month, ROUND(SUM(amount),2) sales FROM sales_data " + where + " GROUP BY month ORDER BY month",
            params
        )]
        product_orders = [dict(r) for r in db.execute(
            "SELECT product, COUNT(*) orders FROM sales_data " + where + " GROUP BY product ORDER BY orders DESC",
            params
        )]
        avg_by_product = [dict(r) for r in db.execute(
            "SELECT product, ROUND(AVG(amount),2) avg_sale FROM sales_data " + where + " GROUP BY product ORDER BY avg_sale DESC",
            params
        )]
        region_orders = [dict(r) for r in db.execute(
            "SELECT region, COUNT(*) orders FROM sales_data " + where + " GROUP BY region ORDER BY orders DESC",
            params
        )]
        region_avg = [dict(r) for r in db.execute(
            "SELECT region, ROUND(AVG(amount),2) avg_sale FROM sales_data " + where + " GROUP BY region ORDER BY avg_sale DESC",
            params
        )]
        category_performance = [dict(r) for r in db.execute(
            "SELECT COALESCE(category,'Unknown') category, "
            "ROUND(SUM(amount),2) revenue, ROUND(COALESCE(SUM(profit),0),2) profit, "
            "SUM(quantity) quantity "
            "FROM sales_data " + where +
            " GROUP BY COALESCE(category,'Unknown') ORDER BY revenue DESC",
            params
        )]
        profit_trend = [dict(r) for r in db.execute(
            "SELECT strftime('%Y-%m', date) month, "
            "ROUND(SUM(amount),2) revenue, ROUND(COALESCE(SUM(profit),0),2) profit "
            "FROM sales_data " + where +
            " GROUP BY month ORDER BY month",
            params
        )]
        best_product = _best_selling_product(db, where, params, kpi['quantity_available'])
        best_region = sales_region[0] if sales_region else None
        best_category = category_performance[0] if category_performance else None
        graph_dimensions, graph_metrics = _get_axis_options()

        return render_template(
            'dashboard.html',
            kpi=kpi,
            sales_time=sales_time,
            sales_product=sales_product,
            sales_region=sales_region,
            top_customers=top_customers, 
            monthly_sales=monthly_sales,
            product_orders=product_orders,
            avg_by_product=avg_by_product,
            region_orders=region_orders,
            region_avg=region_avg,
            category_performance=category_performance,
            product_analytics=product_analytics,
            profit_trend=profit_trend,
            best_product=best_product,
            best_region=best_region,
            best_category=best_category,
            graph_dimensions=graph_dimensions,
            graph_metrics=graph_metrics,
            graph_filter_options=_get_filter_options(),
            custom_graph_payload={},
            start_date=start_date,
            end_date=end_date,
        )

    except Exception:
        logger.exception("Dashboard rendering failed")
        flash('The dashboard could not load the active data. Please retry or upload the dataset again.', 'error')
        return render_template(
            'dashboard.html',
            kpi=None,
            sales_time=[],
            sales_product=[],
            sales_region=[],
            product_analytics=[],
            start_date='',
            end_date='',
        )


def _product_analytics(db, where, params):
    totals = db.execute(
        "SELECT COUNT(*) rows, COUNT(amount) amount_rows, COUNT(quantity) quantity_rows, "
        "SUM(amount) revenue, SUM(quantity) quantity "
        "FROM sales_data " + where,
        params,
    ).fetchone()
    total_rows = int(totals['rows'] or 0)
    total_revenue = float(totals['revenue'] or 0)
    total_quantity = float(totals['quantity'] or 0)
    revenue_available = (
        total_rows > 0
        and int(totals['amount_rows'] or 0) == total_rows
        and total_revenue != 0
    )
    quantity_available = (
        total_rows > 0
        and int(totals['quantity_rows'] or 0) == total_rows
        and total_quantity > 0
    )
    rows = db.execute(
        "SELECT COALESCE(product,'Unknown') product, COUNT(*) rows, "
        "COUNT(amount) amount_rows, COUNT(quantity) quantity_rows, COUNT(profit) profit_rows, "
        "SUM(amount) revenue, SUM(quantity) quantity, SUM(profit) profit "
        "FROM sales_data " + where +
        " GROUP BY COALESCE(product,'Unknown') ORDER BY revenue DESC",
        params,
    ).fetchall()

    products = []
    for row in rows:
        product = dict(row)
        product_rows = int(product['rows'] or 0)
        revenue = float(product['revenue'] or 0)
        quantity = float(product['quantity'] or 0)
        profit = float(product['profit'] or 0)
        product['revenue_share'] = (
            round(revenue / total_revenue * 100, 2)
            if revenue_available and int(product['amount_rows'] or 0) == product_rows
            else None
        )
        product['consumption_share'] = (
            round(quantity / total_quantity * 100, 2)
            if quantity_available and int(product['quantity_rows'] or 0) == product_rows
            else None
        )
        product['loss_share'] = (
            round(max(-profit, 0) / revenue * 100, 2)
            if revenue > 0 and int(product['profit_rows'] or 0) == product_rows
            else None
        )
        products.append(product)
    return products


def _best_selling_product(db, where, params, quantity_available):
    ordering = (
        "SUM(quantity) DESC, SUM(amount) DESC"
        if quantity_available
        else "SUM(amount) DESC"
    )
    row = db.execute(
        "SELECT COALESCE(product,'Unknown') product, "
        "ROUND(SUM(amount),2) sales, SUM(quantity) quantity "
        "FROM sales_data " + where +
        " GROUP BY COALESCE(product,'Unknown') ORDER BY " + ordering + " LIMIT 1",
        params,
    ).fetchone()
    return dict(row) if row else None


@app.route('/api/custom-graph', methods=['GET', 'POST'])
def custom_graph_api():
    json_payload = request.get_json(silent=True)
    if json_payload is not None and not isinstance(json_payload, dict):
        return jsonify({
            'success': False,
            'error': 'Send graph settings as a JSON object or query parameters.',
        }), 400
    payload = json_payload if isinstance(json_payload, dict) else request.args
    graph = _fetch_custom_graph_data(
        str(payload.get('x_axis', 'product')),
        str(payload.get('y_axis', 'amount')),
        _parse_date_param(payload.get('start_date', '')),
        _parse_date_param(payload.get('end_date', '')),
        str(payload.get('chart_type', 'bar')),
        str(payload.get('filter_column', '')),
        str(payload.get('filter_value', '')),
        str(payload.get('aggregation', '')),
    )
    return jsonify(graph), 200 if graph.get('success') else 400


def _get_filter_options():
    db = get_db()
    _ensure_uploaded_graph_tables(db)
    columns = db.execute(
        "SELECT name FROM uploaded_graph_columns WHERE is_numeric = 0 AND lower(name) != 'date' ORDER BY name"
    ).fetchall()
    if columns:
        return [row['name'] for row in columns]
    dimensions, _ = _get_axis_options()
    return [column for column in ('product', 'category', 'region', 'customer_name') if column in dimensions]


def _get_axis_options():
    db = get_db()
    _ensure_uploaded_graph_tables(db)
    uploaded_columns = db.execute(
        "SELECT name, is_numeric FROM uploaded_graph_columns ORDER BY name"
    ).fetchall()
    if uploaded_columns:
        dimensions = [row['name'] for row in uploaded_columns]
        metrics = [row['name'] for row in uploaded_columns if row['is_numeric']]
        metrics.append('count')
        return dimensions, metrics

    existing = {row['name'] for row in db.execute("PRAGMA table_info(sales_data)").fetchall()}
    dimensions = [
        column for column in ('date', 'product', 'category', 'region', 'customer_name', 'amount', 'profit', 'quantity')
        if column in existing
    ]
    metrics = [
        metric for metric, column in (
            ('amount', 'amount'), ('profit', 'profit'), ('quantity', 'quantity'),
            ('count', None), ('avg_amount', 'amount'), ('avg_profit', 'profit'),
            ('avg_quantity', 'quantity'),
        ) if column is None or column in existing
    ]
    return dimensions, metrics


def _fetch_custom_graph_data(
    x_axis: str,
    y_axis: str,
    start_date: str,
    end_date: str,
    chart_type: str = 'bar',
    filter_column: str = '',
    filter_value: str = '',
    aggregation: str = '',
):
    db = get_db()
    dimensions, metrics = _get_axis_options()
    chart_types = {'bar', 'line', 'pie', 'scatter', 'doughnut', 'area'}
    if x_axis not in dimensions:
        return {'success': False, 'error': 'Choose an available field for the X axis.'}
    if chart_type not in chart_types:
        return {'success': False, 'error': 'Choose a supported chart type.'}

    aggregation = aggregation.strip().lower()
    source_y_axis = y_axis
    if y_axis == 'count':
        source_y_axis = ''
        aggregation = 'count'
    elif y_axis.startswith('avg_') and y_axis[4:] in metrics:
        source_y_axis = y_axis[4:]
        aggregation = 'avg'
    elif y_axis not in metrics or y_axis == 'count':
        return {'success': False, 'error': 'Choose an available numeric metric for the Y axis.'}

    if aggregation:
        if aggregation not in {'sum', 'avg', 'count'}:
            return {'success': False, 'error': 'Choose Sum, Average, or Count for aggregation.'}
        if aggregation != 'count' and not source_y_axis:
            return {'success': False, 'error': 'Choose a numeric Y-axis field for Sum or Average.'}
    elif aggregation != 'count':
        aggregation = 'sum'
    if aggregation != 'count' and source_y_axis not in metrics:
        return {'success': False, 'error': 'Choose an available numeric metric for the Y axis.'}
    if chart_type == 'scatter' and (x_axis not in metrics or source_y_axis not in metrics):
        return {'success': False, 'error': 'Scatter charts require numeric X and Y fields.'}

    filter_column = filter_column.strip()
    filter_value = filter_value.strip()
    if filter_column and filter_column not in _get_filter_options():
        return {'success': False, 'error': 'Choose an available category, product, region, or customer filter.'}
    if filter_column and not filter_value:
        return {'success': False, 'error': 'Enter a value for the selected graph filter.'}
    if filter_value and not filter_column:
        return {'success': False, 'error': 'Choose a field for the selected graph filter value.'}

    graph_rows = db.execute(
        "SELECT row_json FROM uploaded_graph_rows ORDER BY id"
    ).fetchall()
    if graph_rows:
        frame = pd.DataFrame([json.loads(row['row_json']) for row in graph_rows])
    else:
        frame = pd.read_sql_query("SELECT * FROM sales_data", db)

    if frame.empty or x_axis not in frame.columns:
        return {'success': False, 'error': 'The active dataset is empty or the selected field is unavailable.'}
    if source_y_axis and source_y_axis not in frame.columns:
        return {'success': False, 'error': 'The selected metric is unavailable in the active dataset.'}

    if start_date or end_date:
        if 'date' not in frame.columns:
            return {'success': False, 'error': 'Date filtering is unavailable for this dataset.'}
        dates = pd.to_datetime(frame['date'], errors='coerce')
        if start_date:
            frame = frame.loc[dates >= pd.Timestamp(start_date)]
            dates = dates.loc[frame.index]
        if end_date:
            frame = frame.loc[dates <= pd.Timestamp(end_date)]
    if filter_column:
        frame = frame.loc[frame[filter_column].astype('string') == filter_value]

    x_values = frame[x_axis]
    if chart_type == 'scatter':
        x_values = _coerce_graph_numeric(x_values)
    if aggregation == 'count':
        metric_values = pd.Series(1, index=frame.index, dtype='int64')
    else:
        metric_values = _coerce_graph_numeric(frame[source_y_axis])
    usable = x_values.notna() & metric_values.notna()
    excluded_rows = int((~usable).sum())
    plot_data = pd.DataFrame({
        'x': x_values.loc[usable],
        'y': metric_values.loc[usable],
    })
    if plot_data.empty:
        return {
            'success': False,
            'error': 'No usable records match this graph. Check the selected fields and date range.',
        }

    if chart_type == 'scatter':
        points = [
            {'x': float(row.x), 'y': float(row.y)}
            for row in plot_data.itertuples(index=False)
        ]
        labels, values = [], []
    else:
        grouped = plot_data.groupby('x', dropna=True, sort=False)['y']
        if aggregation == 'count':
            aggregated = grouped.size()
        elif aggregation == 'avg':
            aggregated = grouped.mean()
        else:
            aggregated = grouped.sum()
        if x_axis == 'date':
            aggregated = aggregated.sort_index()
        else:
            aggregated = aggregated.sort_values(ascending=False)
        labels = [str(value) for value in aggregated.index]
        values = [float(value) for value in aggregated.to_numpy()]
        if chart_type in {'pie', 'doughnut'} and any(value < 0 for value in values):
            return {
                'success': False,
                'error': 'Pie and doughnut charts require non-negative values. Choose a bar or line chart for losses.',
            }
        points = []
    y_axis = (
        'count' if aggregation == 'count'
        else f'avg_{source_y_axis}' if aggregation == 'avg'
        else source_y_axis
    )
    return {
        'success': True,
        'x_axis': x_axis,
        'y_axis': y_axis,
        'source_y_axis': source_y_axis,
        'aggregation': aggregation,
        'chart_type': chart_type,
        'filter_column': filter_column,
        'filter_value': filter_value,
        'excluded_rows': excluded_rows,
        'labels': labels,
        'values': values,
        'points': points,
    }


@app.route('/advanced-pivot', methods=['GET','POST'])
def advanced_pivot():
    # Axis/metric options
    row_dimension_options = ['customer_name', 'product', 'region', 'date']
    column_dimension_options = ['none', 'region', 'product']
    metric_value_options = ['SUM', 'COUNT', 'AVG']
    time_grouping_options = ['weekly', 'monthly', 'yearly']

    # Defaults
    row_dimension = 'customer_name'
    column_dimension = 'none'
    metric_value = 'SUM'
    time_grouping = 'weekly'

    col_labels = []
    data_rows = []

    try:
        db = get_db()

        # Populate dropdowns from actual DB values (used for cleanliness / future filter expansion)
        # For current UI we render axis choices, but we still fetch these distinct values as required.
        _ = db.execute("SELECT DISTINCT customer_name FROM sales_data ORDER BY customer_name").fetchall()
        _ = db.execute("SELECT DISTINCT product FROM sales_data ORDER BY product").fetchall()
        _ = db.execute("SELECT DISTINCT region FROM sales_data ORDER BY region").fetchall()

        if request.method == 'POST':
            row_dimension = (request.form.get('row_dimension') or 'customer_name').strip()
            column_dimension = (request.form.get('column_dimension') or 'none').strip()
            metric_value = (request.form.get('metric_value') or 'SUM').strip().upper()
            time_grouping = (request.form.get('time_grouping') or 'weekly').strip().lower()

            allowed_row = {'customer_name', 'product', 'region', 'date'}
            allowed_col = {'none', 'region', 'product'}
            allowed_metric = {'SUM', 'COUNT', 'AVG'}
            allowed_time = {'weekly', 'monthly', 'yearly'}

            if row_dimension not in allowed_row:
                row_dimension = 'customer_name'
            if column_dimension not in allowed_col:
                column_dimension = 'none'
            if metric_value not in allowed_metric:
                metric_value = 'SUM'
            if time_grouping not in allowed_time:
                time_grouping = 'weekly'

            # Row expression (handles date bucketing)
            if row_dimension == 'date':
                if time_grouping == 'weekly':
                    row_expr = "strftime('%Y-Week %W', date)"
                elif time_grouping == 'monthly':
                    row_expr = "strftime('%Y-%m', date)"
                else:
                    row_expr = "strftime('%Y', date)"
            else:
                row_expr = row_dimension

            # Metric expression
            if metric_value == 'SUM':
                base_metric_expr = 'amount'
            elif metric_value == 'COUNT':
                # COUNT(*) in a group is just COUNT of indicator rows
                base_metric_expr = '1'
            else:
                base_metric_expr = 'amount'

            def metric_select_fragment():
                if metric_value == 'SUM':
                    return 'COALESCE(SUM(amount), 0)'
                if metric_value == 'COUNT':
                    return 'COUNT(*)'
                return 'AVG(amount)'

            if column_dimension == 'none':
                sql = f"""
                    SELECT {row_expr} AS row_key,
                           {metric_select_fragment()} AS metric_value
                    FROM sales_data
                    GROUP BY {row_expr}
                    ORDER BY row_key
                """
                rows = db.execute(sql).fetchall()
                data_rows = [dict(r) for r in rows]
                col_labels = []
            else:
                col_expr = column_dimension

                # Column labels are the distinct values for the chosen column axis.
                col_rows = db.execute(f"SELECT DISTINCT {col_expr} FROM sales_data ORDER BY {col_expr}").fetchall()
                col_labels = [r[0] for r in col_rows if r[0] is not None]

                # Optimized conditional aggregation using CASE.
                # For COUNT we aggregate SUM(CASE WHEN ... THEN 1 ELSE 0 END).
                # For AVG we compute AVG(CASE WHEN ... THEN amount END).
                if metric_value == 'SUM':
                    case_value_expr = 'amount'
                    agg_expr_template = "COALESCE(SUM(CASE WHEN {col_expr} = ? THEN {case_value_expr} ELSE 0 END), 0)"
                elif metric_value == 'COUNT':
                    agg_expr_template = "SUM(CASE WHEN {col_expr} = ? THEN 1 ELSE 0 END)"
                else:  # AVG
                    agg_expr_template = "AVG(CASE WHEN {col_expr} = ? THEN amount ELSE NULL END)"

                select_cols = []
                params = []
                for c in col_labels:
                    # Alias must match lookup key in template.
                    # Keep raw value as alias; escape double quotes for safety.
                    alias = str(c).replace('"', '""')
                    agg = agg_expr_template.format(col_expr=col_expr, case_value_expr='amount')
                    select_cols.append(f"{agg} AS \"{alias}\"")
                    params.append(c)

                select_cols_sql = ',\n                           '.join(select_cols) if select_cols else '0 AS "(empty)"'

                sql = f"""
                    SELECT {row_expr} AS row_key,
                           {select_cols_sql}
                    FROM sales_data
                    GROUP BY {row_expr}
                    ORDER BY row_key
                """

                rows = db.execute(sql, params).fetchall()
                data_rows = [dict(r) for r in rows]

        return render_template(
            'advanced_pivot.html',
            row_dimension_options=row_dimension_options,
            column_dimension_options=column_dimension_options,
            metric_value_options=metric_value_options,
            time_grouping_options=time_grouping_options,
            row_dimension=row_dimension,
            column_dimension=column_dimension,
            metric_value=metric_value,
            time_grouping=time_grouping,
            col_labels=col_labels,
            data_rows=data_rows,
        )

    except Exception as e:
        flash('Advanced Pivot error: ' + str(e), 'error')
        return render_template(
            'advanced_pivot.html',
            row_dimension_options=row_dimension_options,
            column_dimension_options=column_dimension_options,
            metric_value_options=metric_value_options,
            time_grouping_options=time_grouping_options,
            row_dimension=row_dimension,
            column_dimension=column_dimension,
            metric_value=metric_value,
            time_grouping=time_grouping,
            col_labels=[],
            data_rows=[],
        )


@app.route('/dashboard-graph')
def dashboard_graph():
    start_date = request.args.get('start_date', '')
    end_date = request.args.get('end_date', '')
    x_axis = request.args.get('x_axis', 'product')
    y_axis = request.args.get('y_axis', 'amount')
    chart_type = request.args.get('chart_type', 'bar')
    filter_column = request.args.get('filter_column', '')
    filter_value = request.args.get('filter_value', '')
    aggregation = request.args.get('aggregation', '')

    try:
        custom_graph_payload = _fetch_custom_graph_data(
            x_axis, y_axis, start_date, end_date, chart_type, filter_column, filter_value, aggregation
        )
        if not custom_graph_payload.get('success'):
            flash(custom_graph_payload['error'], 'error')
            return redirect(url_for('dashboard', start_date=start_date, end_date=end_date))

        # Reuse the existing dashboard datasets
        db = get_db()
        where = "WHERE 1=1"
        params = []
        if start_date:
            where += " AND date >= ?"
            params.append(start_date)
        if end_date:
            where += " AND date <= ?"
            params.append(end_date)

        kpi = _dashboard_kpi_context(db, where, params, start_date, end_date)
        product_analytics = _product_analytics(db, where, params)
        best_product = _best_selling_product(db, where, params, kpi['quantity_available'])

        sales_time = [dict(r) for r in db.execute(
            "SELECT date, ROUND(SUM(amount),2) sales FROM sales_data " + where + " GROUP BY date ORDER BY date",
            params
        )]
        sales_product = [dict(r) for r in db.execute(
            "SELECT product, ROUND(SUM(amount),2) sales FROM sales_data " + where + " GROUP BY product ORDER BY sales DESC LIMIT 10",
            params
        )]
        sales_region = [dict(r) for r in db.execute(
            "SELECT region, ROUND(SUM(amount),2) sales FROM sales_data " + where + " GROUP BY region",
            params
        )]
        top_customers = [dict(r) for r in db.execute(
            "SELECT customer_name, ROUND(SUM(amount),2) total FROM sales_data " + where + " GROUP BY customer_name ORDER BY total DESC LIMIT 5",
            params
        )]
        monthly_sales = [dict(r) for r in db.execute(
            "SELECT strftime('%Y-%m', date) month, ROUND(SUM(amount),2) sales FROM sales_data " + where + " GROUP BY month ORDER BY month",
            params
        )]
        product_orders = [dict(r) for r in db.execute(
            "SELECT product, COUNT(*) orders FROM sales_data " + where + " GROUP BY product ORDER BY orders DESC",
            params
        )]
        avg_by_product = [dict(r) for r in db.execute(
            "SELECT product, ROUND(AVG(amount),2) avg_sale FROM sales_data " + where + " GROUP BY product ORDER BY avg_sale DESC",
            params
        )]
        region_orders = [dict(r) for r in db.execute(
            "SELECT region, COUNT(*) orders FROM sales_data " + where + " GROUP BY region ORDER BY orders DESC",
            params
        )]
        region_avg = [dict(r) for r in db.execute(
            "SELECT region, ROUND(AVG(amount),2) avg_sale FROM sales_data " + where + " GROUP BY region ORDER BY avg_sale DESC",
            params
        )]

        return render_template(
            'dashboard.html',
            kpi=kpi,
            sales_time=sales_time,
            sales_product=sales_product,
            sales_region=sales_region,
            top_customers=top_customers,
            monthly_sales=monthly_sales,
            product_orders=product_orders,
            avg_by_product=avg_by_product,
            region_orders=region_orders,
            region_avg=region_avg,
            category_performance=[],
            product_analytics=product_analytics,
            profit_trend=[],
            best_product=best_product,
            best_region=sales_region[0] if sales_region else None,
            best_category=None,
            graph_dimensions=_get_axis_options()[0],
            graph_metrics=_get_axis_options()[1],
            graph_filter_options=_get_filter_options(),
            start_date=start_date,
            end_date=end_date,
            custom_graph=custom_graph_payload,
            custom_graph_payload=custom_graph_payload,
        )
    except Exception:
        logger.exception("Custom graph page rendering failed")
        flash('The custom graph could not be generated. Please check the selected fields and retry.', 'error')
        return redirect(url_for('dashboard'))




def _parse_date_param(v: str) -> str:
    if not v:
        return ''
    v = str(v).strip()
    return v


@app.route('/report/pdf-legacy')
def report_pdf_legacy():
    """Generate an in-memory professional PDF Sales KPI Analytics report.

    Query params (optional):
      - start_date=YYYY-MM-DD
      - end_date=YYYY-MM-DD

    The scope must match the /dashboard filters.

    Note:
      Conversion Rate (%) and Pipeline Value are implemented as proxies because
      the current dataset schema stores sales transactions but does not include
      explicit lead/opportunity funnel lifecycle columns.
    """
    try:
        from reportlab.lib.pagesizes import letter  # type: ignore
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak  # type: ignore
        from reportlab.lib import colors  # type: ignore
        from reportlab.lib.styles import getSampleStyleSheet  # type: ignore
        from reportlab.lib.units import inch  # type: ignore
    except ModuleNotFoundError as e:
        flash(
            'PDF export failed: missing dependency reportlab. '
            'Install it with: pip install -r requirements.txt',
            'error'
        )
        return redirect(url_for('dashboard'))


    from matplotlib import pyplot as plt
    import matplotlib
    matplotlib.use('Agg')

    from model.kmeans_model import run_kmeans
    from model.__amount_normalization__ import normalize_amount_series

    start_date = _parse_date_param(request.args.get('start_date', ''))
    end_date = _parse_date_param(request.args.get('end_date', ''))

    try:
        db = get_db()

        where = "WHERE 1=1"
        params = []
        if start_date:
            where += " AND date >= ?"
            params.append(start_date)
        if end_date:
            where += " AND date <= ?"
            params.append(end_date)

        # --- KPI queries (optimized + scoped) ---
        kpi_row = db.execute(
            "SELECT "
            "  COUNT(*) AS total_orders, "
            "  COALESCE(SUM(amount),0) AS total_sales, "
            "  COUNT(DISTINCT customer_name) AS total_customers, "
            "  AVG(amount) AS avg_amount "
            f"FROM sales_data {where}",
            params,
        ).fetchone()

        total_orders = int(kpi_row['total_orders'] or 0)
        total_sales = float(kpi_row['total_sales'] or 0)
        total_customers = int(kpi_row['total_customers'] or 0)
        avg_order_value = float(kpi_row['avg_amount'] or 0)

        # Regional breakdown (array)
        region_breakdown = [
            dict(r)
            for r in db.execute(
                "SELECT region, ROUND(SUM(amount),2) total_sales, "
                "       COUNT(*) total_orders, "
                "       COUNT(DISTINCT customer_name) unique_customers, "
                "       ROUND(AVG(amount),2) avg_order_value "
                f"FROM sales_data {where} "
                "GROUP BY region "
                "ORDER BY total_sales DESC",
                params,
            ).fetchall()
        ]

        # --- Fetch time series for embedded chart ---
        sales_time = [
            dict(r)
            for r in db.execute(
                "SELECT date, ROUND(SUM(amount),2) sales "
                f"FROM sales_data {where} "
                "GROUP BY date "
                "ORDER BY date",
                params,
            ).fetchall()
        ]

        # --- Fetch customer-level data for K-Means clusters ---
        rows = db.execute(
            f"SELECT customer_name, amount "
            f"FROM sales_data {where}",
            params,
        ).fetchall()

        df_kmeans = pd.DataFrame(rows, columns=['customer_name', 'amount'])

        # run_kmeans already normalizes amount + returns segment per customer.
        clusters = run_kmeans(df_kmeans, compute_metrics=False, max_customers=None) or []

        # Summaries for High/Medium/Low customer clusters
        # clusters entries have: customer_name, total_amount, frequency, segment
        seg_map = {"High Value": 'High', "Medium Value": 'Medium', "Low Value": 'Low'}
        seg_counts = {'High': 0, 'Medium': 0, 'Low': 0}
        seg_avg_spend = {'High': 0.0, 'Medium': 0.0, 'Low': 0.0}

        seg_totals = {'High': [], 'Medium': [], 'Low': []}
        for c in clusters:
            seg = seg_map.get(c.get('segment'), None)
            if seg in seg_totals:
                amt = float(c.get('total_amount') or 0.0)
                seg_totals[seg].append(amt)

        for seg, amounts in seg_totals.items():
            seg_counts[seg] = len(amounts)
            seg_avg_spend[seg] = (sum(amounts) / len(amounts)) if amounts else 0.0

        # --- Generate matplotlib chart from sales_time ---
        dates = [d['date'] for d in sales_time]
        values = [float(d['sales'] or 0.0) for d in sales_time]

        plt.style.use('seaborn-v0_8-darkgrid')
        fig, ax = plt.subplots(figsize=(10, 4.8))
        if dates:
            ax.plot(dates, values, color='#10b981', linewidth=2.5, marker='o', markersize=3)
            ax.fill_between(range(len(values)), values, color='#10b981', alpha=0.12)
        ax.set_title('Sales Trend Over Time', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date', fontsize=11)
        ax.set_ylabel('Total Sales (₹)', fontsize=11)
        ax.tick_params(axis='x', rotation=45)
        fig.tight_layout()

        img_buf = io.BytesIO()
        fig.savefig(img_buf, format='PNG', dpi=200, bbox_inches='tight')
        plt.close(fig)
        img_buf.seek(0)

        chart_image = Image(img_buf)
        chart_image.hAlign = 'CENTER'
        chart_image.drawWidth = 6.5 * inch
        chart_image.drawHeight = 3.2 * inch

        # --- Build PDF ---
        buffer = io.BytesIO()
        # Corporate margins (slightly larger whitespace for readability)
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=48,
            leftMargin=48,
            topMargin=60,
            bottomMargin=60,
        )
        styles = getSampleStyleSheet()

        # Footer (page numbers) for a more corporate document look
        def _add_page_number(canvas, doc):
            canvas.saveState()
            canvas.setFont('Helvetica', 9)
            canvas.setFillColor(colors.HexColor('#6b7280'))
            canvas.drawString(doc.leftMargin, 30, 'Sales KPI Analytics Report')
            canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, 30, f"Page {doc.page}")
            canvas.restoreState()

        # Attach footer via onFirstPage/onLaterPages
        doc.onFirstPage = _add_page_number
        doc.onLaterPages = _add_page_number


        # --- Styles (corporate heading hierarchy) ---
        title_style = styles['Title']
        title_style.fontName = 'Helvetica-Bold'
        title_style.fontSize = 18
        title_style.leading = 22

        section_style = styles['Heading2']
        section_style.fontName = 'Helvetica-Bold'
        section_style.fontSize = 13
        section_style.leading = 16
        section_style.textColor = colors.HexColor("#b0b5bb")

        meta_style = styles['Normal']
        meta_style.fontName = 'Helvetica'
        meta_style.fontSize = 9
        meta_style.leading = 12
        meta_style.textColor = colors.HexColor('#6b7280')

        normal_style = styles['Normal']
        normal_style.fontName = 'Helvetica'
        normal_style.fontSize = 10

        gen_ts = __import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        # Header band + metadata
        elements = []

        # Dataset Overview (for PDF sections)
        # Compute lightweight dataset stats from scoped sales rows.
        scope_row_count = int(total_orders or 0)
        fields_used = ['customer_name', 'product', 'amount', 'date', 'region']
        # missing fields counts from DB (scoped)
        missing_sql = "SELECT " \
            "SUM(CASE WHEN customer_name IS NULL OR TRIM(customer_name)='' THEN 1 ELSE 0 END) AS missing_customer_name, " \
            "SUM(CASE WHEN product IS NULL OR TRIM(product)='' THEN 1 ELSE 0 END) AS missing_product, " \
            "SUM(CASE WHEN amount IS NULL THEN 1 ELSE 0 END) AS missing_amount, " \
            "SUM(CASE WHEN date IS NULL OR TRIM(date)='' THEN 1 ELSE 0 END) AS missing_date, " \
            "SUM(CASE WHEN region IS NULL OR TRIM(region)='' THEN 1 ELSE 0 END) AS missing_region " \
            f"FROM sales_data {where}"
        missing_row = db.execute(missing_sql, params).fetchone()

        missing_stats = {
            'customer_name': int(missing_row['missing_customer_name'] or 0),
            'product': int(missing_row['missing_product'] or 0),
            'amount': int(missing_row['missing_amount'] or 0),
            'date': int(missing_row['missing_date'] or 0),
            'region': int(missing_row['missing_region'] or 0),
        }

        # Helper for percent of missing over row_count
        def _pct_missing(cnt: int) -> str:
            if scope_row_count <= 0:
                return '0.0%'
            return f"{(cnt / scope_row_count) * 100:.1f}%"

        # Helper for a more valuable dataset completeness statement
        # Instead of always rendering the same "0 (0.0%)" style,
        # provide actionable insight when counts are zero.
        def _missing_value_line(label: str, cnt: int) -> str:
            if scope_row_count <= 0:
                return f"0 (0.0%) — No scoped rows to evaluate"

            pct = _pct_missing(cnt)

            if cnt == 0:
                # More meaningful phrasing than "No missing X" while keeping format stable
                if label == 'amount':
                    return f"0 ({pct}) — All transactions have valid Amount"
                if label == 'date':
                    return f"0 ({pct}) — All transactions have valid Date"
                if label == 'customer_name':
                    return f"0 ({pct}) — No missing Customer names"
                if label == 'product':
                    return f"0 ({pct}) — No missing Product values"
                if label == 'region':
                    return f"0 ({pct}) — No missing Regions"
                return f"0 ({pct}) — Field is complete"

            # Non-zero: keep exact count + actionable wording
            return f"{cnt:,} ({pct}) — Missing {label} records"


        # Dataset Overview section (added after header band)
        def _render_dataset_overview():
            overview_rows = [
                ['Rows (scoped)', f"{scope_row_count:,}"],
                ['Columns (canonical fields)', f"{len(fields_used)}"],
                ['Fields Used', ', '.join(fields_used)],
                ['Missing Records - customer_name', _missing_value_line('customer_name', missing_stats['customer_name'])],
                ['Missing Records - product', _missing_value_line('product', missing_stats['product'])],
                ['Missing Records - amount', _missing_value_line('amount', missing_stats['amount'])],
                ['Missing Records - date', _missing_value_line('date', missing_stats['date'])],
                ['Missing Records - region', _missing_value_line('region', missing_stats['region'])],
            ]

            tbl = Table(overview_rows, colWidths=[3.1 * inch, 4.6 * inch])
            tbl.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f8fafc')),
                ('BOX', (0, 0), (-1, -1), 0.7, colors.HexColor('#e5e7eb')),
                ('GRID', (0, 0), (-1, -1), 0.25, colors.HexColor('#e5e7eb')),
                ('ROWBACKGROUNDS', (0, 0), (-1, -1), [colors.white, colors.HexColor('#f3f4f6')]),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('LEFTPADDING', (0, 0), (-1, -1), 8),
                ('RIGHTPADDING', (0, 0), (-1, -1), 8),
                ('TOPPADDING', (0, 0), (-1, -1), 5),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ]))
            return tbl


        # Company header band

        elements.append(
            Table(
                [[
                    Paragraph(
                        '<b>SALES KPI ANALYTICS</b>'
                        '<br/>Executive Business Intelligence Report',
                        title_style,
                    ),
                    Paragraph(
                        f"<b>Generated:</b> {gen_ts}<br/><b>Scope:</b> {start_date or 'All'} {('to ' + end_date) if end_date else ''}",
                        meta_style,
                    ),
                ]],
                colWidths=[4.8 * inch, 2.9 * inch],
                style=TableStyle([
                    ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#0f172a')),
                    ('TEXTCOLOR', (0, 0), (-1, -1), colors.white),
                    ('LEFTPADDING', (0, 0), (-1, -1), 16),
                    ('RIGHTPADDING', (0, 0), (-1, -1), 16),
                    ('TOPPADDING', (0, 0), (-1, -1), 14),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 14),
                ]),
            )
        )


        # Add a thin line separator under the header band
        elements.append(
            Table(
                [[Paragraph(' ', normal_style)]],
                colWidths=[7.7 * inch],
                rowHeights=[10],
                style=TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#111827')),
                    ('LINEBELOW', (0, 0), (-1, -1), 0.5, colors.HexColor('#111827')),
                ]),
            )
        )

        elements.append(Spacer(1, 12))

        # Render Dataset Overview
        elements.append(Paragraph('Dataset Overview', section_style))
        elements.append(Spacer(1, 8))
        elements.append(_render_dataset_overview())
        elements.append(Spacer(1, 14))


        # Helper: separators & consistent spacing

        def _hline(color_hex='#e5e7eb', height=8):
            return Table(
                [[Paragraph(' ', normal_style)]],
                colWidths=[7.7 * inch],
                rowHeights=[height],
                style=TableStyle([
                    ('LINEBELOW', (0, 0), (-1, -1), 0.5, colors.HexColor(color_hex)),
                ]),
            )

        # KPI grid (2x3)
        def fmt_inr(x):


            try:
                return f"₹{x:,.0f}"
            except Exception:
                return "₹0"

        kpi_cells = [
            ['Total Sales', fmt_inr(total_sales)],
            ['Total Orders', f"{total_orders:,}"],
            ['Unique Active Customers', f"{total_customers:,}"],
            ['Average Ticket Size (AOV)', fmt_inr(avg_order_value)],
            ['High-Value Cluster Customers', f"{seg_counts['High']:,}"],
            ['Avg Spend (High Cluster)', fmt_inr(seg_avg_spend['High'])],
        ]

        table_data = []
        for i in range(0, len(kpi_cells), 2):
            row = []
            for j in range(2):
                label, value = kpi_cells[i + j]
                row.append(
                    Paragraph(f"<b>{label}</b><br/>{value}", styles['Normal'])
                )
            table_data.append(row)

        kpi_table = Table(table_data, colWidths=[3.25 * inch, 3.25 * inch])
        kpi_table.setStyle(
            TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8fafc')),
                ('BOX', (0, 0), (-1, -1), 0.7, colors.HexColor('#e5e7eb')),
                ('INNERGRID', (0, 0), (-1, -1), 0.25, colors.HexColor('#e5e7eb')),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('ROWBACKGROUNDS', (0, 0), (-1, -1), [colors.white, colors.HexColor('#f3f4f6')]),
                ('LEFTPADDING', (0, 0), (-1, -1), 10),
                ('RIGHTPADDING', (0, 0), (-1, -1), 10),
                ('TOPPADDING', (0, 0), (-1, -1), 8),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ])
        )

        elements.append(kpi_table)
        elements.append(Spacer(1, 10))
        elements.append(_hline('#e5e7eb', height=10))
        elements.append(Spacer(1, 10))


        # Cluster details table
        cluster_rows = [
            ['Cluster', 'Customer Count', 'Average Spend'],
            ['High Value', f"{seg_counts['High']:,}", fmt_inr(seg_avg_spend['High'])],
            ['Medium Value', f"{seg_counts['Medium']:,}", fmt_inr(seg_avg_spend['Medium'])],
            ['Low Value', f"{seg_counts['Low']:,}", fmt_inr(seg_avg_spend['Low'])],
        ]

        cluster_table = Table(cluster_rows, colWidths=[1.9 * inch, 2.0 * inch, 2.1 * inch])
        cluster_table.setStyle(
            TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#111827')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('GRID', (0, 0), (-1, -1), 0.25, colors.HexColor('#e5e7eb')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f3f4f6')]),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ])
        )

        elements.append(Paragraph('Customer Value Clusters (K-Means)', section_style))
        elements.append(Spacer(1, 8))
        elements.append(cluster_table)
        elements.append(Spacer(1, 12))

        # Chart layer
        elements.append(Paragraph('1) Sales Trend Over Time', section_style))

        elements.append(Spacer(1, 8))
        elements.append(chart_image)
        # Shift the next section spacing so the chart doesn't feel cramped
        # right before the page break.
        elements.append(Spacer(1, 18))
        elements.append(PageBreak())

        # Regional performance table


        reg_rows = [['Region', 'Total Sales', 'Orders', 'Unique Customers', 'Avg Order Value']]
        for r in region_breakdown[:12]:
            reg_rows.append([
                r.get('region') or 'Unknown',
                fmt_inr(float(r.get('total_sales') or 0.0)),
                f"{int(r.get('total_orders') or 0):,}",
                f"{int(r.get('unique_customers') or 0):,}",
                fmt_inr(float(r.get('avg_order_value') or 0.0)),
            ])
 
        reg_table = Table(reg_rows, colWidths=[1.4 * inch, 1.4 * inch, 0.75 * inch, 1.1 * inch, 1.15 * inch])
        reg_table.setStyle(
            TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#111827')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 9),
                ('GRID', (0, 0), (-1, -1), 0.25, colors.HexColor('#e5e7eb')),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f3f4f6')]),
                ('FONTSIZE', (0, 1), (-1, -1), 9),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ])
        )

        elements.append(Paragraph('2) Regional Market Performance', section_style))
        elements.append(Spacer(1, 8))
        elements.append(reg_table)

        elements.append(Spacer(1, 12))
        scope_txt = 'All dates'

        if start_date and end_date:
            scope_txt = f"{start_date} to {end_date}"
        elif start_date:
            scope_txt = f"From {start_date}"
        elif end_date:
            scope_txt = f"Until {end_date}"

        elements.append(Paragraph(f"Scope used: <b>{scope_txt}</b>", styles['Normal']))

        doc.build(elements)
        buffer.seek(0)

        safe_start = start_date.replace('-', '') if start_date else 'all'
        safe_end = end_date.replace('-', '') if end_date else 'all'
        fn = f"sales_kpi_report_{safe_start}-{safe_end}.pdf"

        return send_file(
            buffer,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=fn,
        )

    except Exception as e:
        flash('PDF report generation error: ' + str(e), 'error')
        # Fail safely by redirecting back to dashboard
        return redirect(url_for('dashboard'))


@app.route('/report/pdf')
def report_pdf():
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_RIGHT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch, mm
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
            Image, PageBreak, KeepTogether
        )
    except ModuleNotFoundError:
        flash('PDF export failed: reportlab is not installed.', 'error')
        return redirect(url_for('dashboard'))

    start_date = _parse_date_param(request.args.get('start_date', ''))
    end_date = _parse_date_param(request.args.get('end_date', ''))
    report_type = (request.args.get('report_type') or 'complete').strip().lower()

    try:
        db = get_db()
        where = "WHERE 1=1"
        params = []
        if start_date:
            where += " AND date >= ?"
            params.append(start_date)
        if end_date:
            where += " AND date <= ?"
            params.append(end_date)

        kpi_row = db.execute(
            "SELECT COUNT(*) total_orders, COALESCE(SUM(amount),0) total_sales, "
            "COUNT(DISTINCT customer_name) total_customers, "
            "COALESCE(AVG(amount),0) avg_order_value "
            f"FROM sales_data {where}", params
        ).fetchone()
        total_orders = int(kpi_row['total_orders'] or 0)
        total_sales = float(kpi_row['total_sales'] or 0)
        total_customers = int(kpi_row['total_customers'] or 0)
        avg_order_value = float(kpi_row['avg_order_value'] or 0)
        total_profit_row = db.execute(
            f"SELECT COALESCE(SUM(profit),0) total_profit FROM sales_data {where}", params
        ).fetchone()
        total_profit = float(total_profit_row['total_profit'] or 0)
        profit_margin = (total_profit / total_sales * 100) if total_sales else 0

        # Compare with an equal-length preceding period whenever a date scope is selected.
        growth = None
        if start_date and end_date:
            try:
                scope_start = datetime.datetime.strptime(start_date, '%Y-%m-%d').date()
                scope_end = datetime.datetime.strptime(end_date, '%Y-%m-%d').date()
                scope_days = (scope_end - scope_start).days + 1
                previous_end = scope_start - datetime.timedelta(days=1)
                previous_start = previous_end - datetime.timedelta(days=scope_days - 1)
                previous_row = db.execute(
                    "SELECT COALESCE(SUM(amount),0) previous_sales "
                    "FROM sales_data WHERE date >= ? AND date <= ?",
                    (previous_start.strftime('%Y-%m-%d'), previous_end.strftime('%Y-%m-%d')),
                ).fetchone()
                previous_sales = float(previous_row['previous_sales'] or 0)
                if previous_sales:
                    growth = ((total_sales - previous_sales) / abs(previous_sales)) * 100
            except (TypeError, ValueError):
                growth = None

        sales_time = [dict(r) for r in db.execute(
            "SELECT date, ROUND(SUM(amount),2) sales "
            f"FROM sales_data {where} GROUP BY date ORDER BY date", params
        )]
        region_rows = [dict(r) for r in db.execute(
            "SELECT region, ROUND(SUM(amount),2) total_sales, ROUND(COALESCE(SUM(profit),0),2) total_profit, COUNT(*) total_orders, "
            "COUNT(DISTINCT customer_name) customers, ROUND(AVG(amount),2) avg_order_value "
            f"FROM sales_data {where} GROUP BY region ORDER BY total_sales DESC", params
        )]
        product_rows = [dict(r) for r in db.execute(
            "SELECT product, ROUND(SUM(amount),2) total_sales, ROUND(COALESCE(SUM(profit),0),2) total_profit, COUNT(*) total_orders, "
            "ROUND(AVG(amount),2) avg_order_value "
            f"FROM sales_data {where} GROUP BY product ORDER BY total_sales DESC", params
        )]
        monthly_rows = [dict(r) for r in db.execute(
            "SELECT strftime('%Y-%m', date) month, ROUND(SUM(amount),2) sales "
            f"FROM sales_data {where} GROUP BY month ORDER BY month", params
        )]

        source_rows = db.execute(
            "SELECT customer_name, product, category, amount, profit, quantity, date, region "
            f"FROM sales_data {where} ORDER BY date, id", params
        ).fetchall()
        df_full = pd.DataFrame([dict(r) for r in source_rows],
                               columns=['customer_name', 'product', 'category', 'amount', 'profit', 'quantity', 'date', 'region'])
        ml_pipeline = (
            _get_ml_result(mode='advanced' if report_type == 'ml' else 'fast', horizon=30)
            if not df_full.empty else {
                'success': False,
                'status': 'validation_error',
                'message': 'No data available.',
                'data': {},
            }
        )
        ml_data = ml_pipeline.get('data', {}) if ml_pipeline.get('success') else {}
        forecast = ml_data.get('forecast', {})
        segments = ml_data.get('customer_segments', {})

        missing_sql = "SELECT " \
            "SUM(CASE WHEN customer_name IS NULL OR TRIM(customer_name)='' THEN 1 ELSE 0 END) missing_customer, " \
            "SUM(CASE WHEN product IS NULL OR TRIM(product)='' THEN 1 ELSE 0 END) missing_product, " \
            "SUM(CASE WHEN amount IS NULL THEN 1 ELSE 0 END) missing_amount, " \
            "SUM(CASE WHEN date IS NULL OR TRIM(date)='' THEN 1 ELSE 0 END) missing_date, " \
            "SUM(CASE WHEN region IS NULL OR TRIM(region)='' THEN 1 ELSE 0 END) missing_region " \
            f"FROM sales_data {where}"
        missing_row = db.execute(missing_sql, params).fetchone()
        missing_stats = {
            'customer_name': int(missing_row['missing_customer'] or 0),
            'product': int(missing_row['missing_product'] or 0),
            'amount': int(missing_row['missing_amount'] or 0),
            'date': int(missing_row['missing_date'] or 0),
            'region': int(missing_row['missing_region'] or 0),
        }

        from matplotlib import pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
        fig, ax = plt.subplots(figsize=(9.2, 3.8), dpi=150)
        if sales_time:
            dates = [r['date'] for r in sales_time]
            values = [float(r['sales']) for r in sales_time]
            ax.plot(dates, values, color='#4f46e5', linewidth=2.4, marker='o', markersize=3)
            ax.fill_between(range(len(values)), values, color='#4f46e5', alpha=0.12)
            if len(dates) > 10:
                step = max(1, len(dates) // 8)
                ticks = list(range(0, len(dates), step))
                ax.set_xticks(ticks)
                ax.set_xticklabels([dates[i] for i in ticks], rotation=35, ha='right')
            else:
                ax.set_xticks(range(len(dates)))
                ax.set_xticklabels(dates, rotation=35, ha='right')
        ax.set_title('Sales Trend', fontsize=13, fontweight='bold', color='#1e1b4b')
        ax.grid(axis='y', alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        chart_buffer = io.BytesIO()
        fig.savefig(chart_buffer, format='png', bbox_inches='tight', facecolor='white')
        plt.close(fig)
        chart_buffer.seek(0)

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer, pagesize=A4,
            leftMargin=16*mm, rightMargin=16*mm,
            topMargin=14*mm, bottomMargin=14*mm,
            title='Sales KPI Analytics Report',
            author='Sales KPI Analytics',
        )
        styles = getSampleStyleSheet()
        navy = colors.HexColor('#172554')
        indigo = colors.HexColor('#4f46e5')
        light = colors.HexColor('#f5f7fb')
        border = colors.HexColor('#dfe3ec')
        muted = colors.HexColor('#64748b')

        title = ParagraphStyle('ReportTitle', parent=styles['Title'], fontName='Helvetica-Bold',
                               fontSize=22, leading=26, textColor=navy, alignment=TA_CENTER)
        subtitle = ParagraphStyle('Subtitle', parent=styles['Normal'], fontName='Helvetica',
                                  fontSize=9, leading=13, textColor=muted, alignment=TA_CENTER)
        section = ParagraphStyle('Section', parent=styles['Heading2'], fontName='Helvetica-Bold',
                                 fontSize=13, leading=16, textColor=navy, spaceAfter=7)
        body = ParagraphStyle('ReportBody', parent=styles['BodyText'], fontName='Helvetica',
                              fontSize=9, leading=13, textColor=colors.HexColor('#334155'))

        def fmt(value):
            return f"₹{float(value or 0):,.2f}"

        def make_table(headers, rows, widths=None, alignments=None):
            data = [[Paragraph(str(h), ParagraphStyle('TH', parent=body, fontName='Helvetica-Bold',
                                                       fontSize=8, textColor=colors.white)) for h in headers]]
            for row in rows:
                data.append([Paragraph(str(v), ParagraphStyle('TD', parent=body, fontSize=8)) for v in row])
            table = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT')
            table_style = [
                ('BACKGROUND', (0, 0), (-1, 0), navy),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('GRID', (0, 0), (-1, -1), 0.35, border),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, light]),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('TOPPADDING', (0, 0), (-1, -1), 5),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                ('LEFTPADDING', (0, 0), (-1, -1), 6),
                ('RIGHTPADDING', (0, 0), (-1, -1), 6),
            ]
            if alignments:
                for col, align in enumerate(alignments):
                    table_style.append(('ALIGN', (col, 1), (col, -1), align))
            table.setStyle(TableStyle(table_style))
            return table

        def footer(canvas, doc_obj):
            canvas.saveState()
            canvas.setFillColor(navy)
            canvas.rect(0, 0, doc_obj.pagesize[0], 9*mm, fill=1, stroke=0)
            canvas.setFont('Helvetica', 8)
            canvas.setFillColor(colors.white)
            canvas.drawString(16*mm, 4*mm, 'Sales KPI Analytics')
            canvas.drawRightString(doc_obj.pagesize[0]-16*mm, 4*mm, f'Page {doc_obj.page}')
            canvas.restoreState()

        report_titles = {
            'complete': 'Complete Business Report',
            'sales': 'Sales Performance Report',
            'financial': 'Financial Performance Report',
            'product': 'Product Analysis Report',
            'ml': 'ML Prediction Report',
        }
        report_title = report_titles.get(report_type, 'Complete Business Report')

        elements = []
        scope = f"{start_date} to {end_date}" if start_date and end_date else (f"From {start_date}" if start_date else (f"Until {end_date}" if end_date else "All available dates"))
        elements.append(Paragraph('SALES KPI ANALYTICS', title))
        elements.append(Paragraph(
            f'{report_title}  |  Scope: {scope}  |  Generated: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}',
            subtitle,
        ))
        elements.append(Spacer(1, 8))

        kpi_cards = [
            ['Total Sales', fmt(total_sales), 'Total Profit', fmt(total_profit)],
            ['Total Orders', f'{total_orders:,}', 'Unique Customers', f'{total_customers:,}'],
            ['Average Order Value', fmt(avg_order_value), 'Profit Margin', f'{profit_margin:.2f}%'],
        ]
        kpi_table = Table(kpi_cards, colWidths=[38*mm, 50*mm, 38*mm, 50*mm])
        kpi_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), light),
            ('BOX', (0, 0), (-1, -1), .5, border),
            ('INNERGRID', (0, 0), (-1, -1), .5, border),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('TEXTCOLOR', (0, 0), (-1, -1), navy),
            ('TOPPADDING', (0, 0), (-1, -1), 8),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('ALIGN', (1, 0), (1, -1), 'RIGHT'),
            ('ALIGN', (3, 0), (3, -1), 'RIGHT'),
        ]))
        elements.append(kpi_table)
        elements.append(Spacer(1, 12))

        elements.append(Paragraph('1. Executive Summary', section))
        growth_text = (
            f"{growth:+.2f}% compared with the immediately preceding equal-length period"
            if growth is not None else "Not available because no valid prior-period comparison exists"
        )
        executive_summary = (
            f"The selected scope contains {total_orders:,} transactions from {total_customers:,} unique customers. "
            f"Revenue is {fmt(total_sales)}, profit is {fmt(total_profit)}, and profit margin is {profit_margin:.2f}%. "
            f"Revenue growth is {growth_text}. "
            f"The average order value is {fmt(avg_order_value)}."
        )
        elements.append(Paragraph(executive_summary, body))
        elements.append(Spacer(1, 12))
        repeat_proxy = 0
        if not df_full.empty:
            customer_counts = df_full.groupby('customer_name').size()
            repeat_proxy = int((customer_counts > 1).sum())

        elements.append(Paragraph('2. Dataset Overview', section))
        canonical_columns = [c for c in ('customer_name', 'product', 'category', 'amount', 'profit', 'quantity', 'date', 'region') if c in df_full.columns]
        overview_rows = [
            ['Scoped rows', f'{len(df_full):,}', 'Canonical fields', str(len(canonical_columns))],
            ['Fields used', ', '.join(canonical_columns), 'Duplicate records', f"{int(df_full.duplicated().sum()) if not df_full.empty else 0:,}"],
            ['Missing customer', f"{missing_stats['customer_name']:,}", 'Missing product', f"{missing_stats['product']:,}"],
            ['Missing amount', f"{missing_stats['amount']:,}", 'Missing date', f"{missing_stats['date']:,}"],
            ['Missing region', f"{missing_stats['region']:,}", 'Preprocessing', 'Headers mapped; amounts/dates normalized; duplicates removed for ML'],
        ]
        overview_table = Table([[Paragraph(str(v), body) for v in row] for row in overview_rows],
                               colWidths=[28*mm, 50*mm, 34*mm, 64*mm])
        overview_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.white),
            ('ROWBACKGROUNDS', (0, 0), (-1, -1), [colors.white, light]),
            ('GRID', (0, 0), (-1, -1), .35, border),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTNAME', (2, 0), (2, -1), 'Helvetica-Bold'),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ]))
        elements.append(overview_table)
        elements.append(Spacer(1, 12))

        if report_type in ('complete', 'sales', 'financial'):
            elements.append(PageBreak())
            elements.append(Paragraph('3. Sales Trend and Revenue Analysis', section))
            elements.append(Image(chart_buffer, width=176*mm, height=73*mm))
            elements.append(Spacer(1, 8))

            if monthly_rows:
                peak = max(monthly_rows, key=lambda r: float(r['sales']))
                monthly_values = [float(r['sales']) for r in monthly_rows]
                if len(monthly_values) >= 2:
                    trend_slope = float(pd.Series(monthly_values).diff().dropna().mean())
                    direction = 'rising' if trend_slope > 0 else ('declining' if trend_slope < 0 else 'stable')
                else:
                    trend_slope = 0
                    direction = 'insufficient history'
                trend_note = (
                    f"The strongest month was {peak['month']} at {fmt(peak['sales'])}. "
                    f"Average monthly change was {fmt(trend_slope)}; the recorded trend is {direction}."
                )
            else:
                trend_note = 'No monthly sales rows are available for this scope.'
            elements.append(Paragraph(trend_note, body))
            elements.append(Spacer(1, 8))

            monthly_table_rows = [[r['month'], fmt(r['sales'])] for r in monthly_rows]
            elements.append(make_table(
                ['Month', 'Sales'], monthly_table_rows,
                [55*mm, 55*mm], ['LEFT', 'RIGHT'],
            ))
            elements.append(Spacer(1, 10))

        if report_type in ('complete', 'financial', 'sales'):
            elements.append(Paragraph('4. KPI Metrics and Definitions', section))
            repeat_proxy = 0
            if not df_full.empty:
                customer_counts = df_full.groupby('customer_name').size()
                repeat_proxy = int((customer_counts > 1).sum())
            kpi_definition_rows = [
                ['Average Order Value', fmt(avg_order_value), 'Total sales / transaction count'],
                ['Repeat Customer Proxy', f'{repeat_proxy:,}', 'Customers with more than one transaction'],
                ['Profit Margin', f'{profit_margin:.2f}%', 'Profit / revenue x 100'],
                ['Conversion / Pipeline', 'Not measurable', 'No lead, opportunity, or conversion fields are stored'],
            ]
            elements.append(make_table(
                ['Metric', 'Result', 'Formula / Limitation'],
                kpi_definition_rows, [43*mm, 42*mm, 87*mm],
                ['LEFT', 'RIGHT', 'LEFT'],
            ))
            elements.append(Spacer(1, 10))

        if report_type in ('complete', 'sales', 'product'):
            elements.append(PageBreak())
            elements.append(Paragraph('5. Regional Performance', section))
            region_table_rows = []
            for r in region_rows:
                share = (float(r['total_sales']) / total_sales * 100) if total_sales else 0
                region_table_rows.append([
                    r['region'], fmt(r['total_sales']), f"{share:.1f}%",
                    fmt(r['total_profit']), r['total_orders'], r['customers'], fmt(r['avg_order_value']),
                ])
            elements.append(make_table(
                ['Region', 'Sales', 'Share', 'Profit', 'Orders', 'Customers', 'AOV'],
                region_table_rows, [31*mm, 29*mm, 18*mm, 29*mm, 17*mm, 25*mm, 29*mm],
                ['LEFT', 'RIGHT', 'RIGHT', 'RIGHT', 'RIGHT', 'RIGHT', 'RIGHT'],
            ))
            if region_rows:
                top_region = region_rows[0]
                bottom_region = region_rows[-1]
                elements.append(Spacer(1, 6))
                elements.append(Paragraph(
                    f"Top region: {top_region['region']} ({fmt(top_region['total_sales'])}). "
                    f"Lowest region: {bottom_region['region']} ({fmt(bottom_region['total_sales'])}).",
                    body,
                ))
            elements.append(Spacer(1, 12))

            elements.append(Paragraph('6. Product Performance', section))
            product_table_rows = []
            for r in product_rows:
                share = (float(r['total_sales']) / total_sales * 100) if total_sales else 0
                product_table_rows.append([
                    r['product'], fmt(r['total_sales']), f"{share:.1f}%",
                    fmt(r['total_profit']), r['total_orders'], fmt(r['avg_order_value']),
                ])
            elements.append(make_table(
                ['Product', 'Sales', 'Share', 'Profit', 'Orders', 'Avg Sale'],
                product_table_rows, [43*mm, 34*mm, 22*mm, 34*mm, 20*mm, 34*mm],
                ['LEFT', 'RIGHT', 'RIGHT', 'RIGHT', 'RIGHT', 'RIGHT'],
            ))
            if product_rows:
                top_product = product_rows[0]
                bottom_product = product_rows[-1]
                elements.append(Spacer(1, 6))
                elements.append(Paragraph(
                    f"Top product: {top_product['product']} ({fmt(top_product['total_sales'])}). "
                    f"Lowest recorded product: {bottom_product['product']} ({fmt(bottom_product['total_sales'])}).",
                    body,
                ))

        if report_type in ('complete', 'ml'):
            elements.append(PageBreak())
            elements.append(Paragraph('7. Machine Learning and Forecasting', section))
            ml_rows = []
            if ml_pipeline.get('success'):
                segment_summary = segments.get('summary', []) if segments.get('available') else []
                segment_text = ', '.join(
                    f"{r['segment']}: {int(r['customer_count'])} customers"
                    for r in segment_summary
                ) or 'No segment summary available'
                ml_rows.append(['K-Means Customer Segmentation', segments.get('model', 'Not available'), segment_text])

                forecast_metrics = forecast.get('metrics', {}) if forecast.get('available') else {}
                forecast_result = 'Not available'
                if forecast.get('available'):
                    forecast_result = (
                        f"MAE {forecast_metrics.get('MAE')}, RMSE {forecast_metrics.get('RMSE')}, "
                        f"R2 {forecast_metrics.get('R2')}"
                    )
                ml_rows.append([
                    'Linear Regression Forecast',
                    forecast.get('model', 'Not available') if forecast.get('available') else 'Unavailable',
                    forecast_result,
                ])
                anomalies = ml_data.get('anomaly_detection', {})
                ml_rows.append([
                    'Isolation Forest Anomaly Detection',
                    anomalies.get('model', 'Not available') if anomalies.get('available') else 'Unavailable',
                    anomalies.get('reason', '') if not anomalies.get('available') else f"{anomalies.get('anomaly_count', 0)} anomalies detected",
                ])
            else:
                ml_rows.append(['ML Pipeline', 'Unavailable', ml_pipeline.get('message', 'Insufficient data')])
            elements.append(make_table(
                ['Analysis', 'Model / Status', 'Result'],
                ml_rows, [48*mm, 45*mm, 79*mm],
                ['LEFT', 'LEFT', 'LEFT'],
            ))

            if forecast.get('available'):
                elements.append(Spacer(1, 8))
                forecast_rows = [
                    [r['date'], fmt(r['predicted_revenue']), fmt(r['predicted_profit']) if r['predicted_profit'] is not None else 'N/A']
                    for r in forecast.get('forecast', [])[:30]
                ]
                elements.append(make_table(
                    ['Forecast Date', 'Predicted Revenue', 'Predicted Profit'],
                    forecast_rows, [49*mm, 58*mm, 58*mm],
                    ['LEFT', 'RIGHT', 'RIGHT'],
                ))
            elements.append(Spacer(1, 10))

        elements.append(PageBreak())
        elements.append(Paragraph('8. Key Insights and Business Recommendations', section))
        top_region = region_rows[0] if region_rows else None
        top_product = product_rows[0] if product_rows else None
        bottom_region = region_rows[-1] if region_rows else None
        bottom_product = product_rows[-1] if product_rows else None
        insights = [
            f"Selected data contains {total_orders:,} transactions and {total_sales / total_orders if total_orders else 0:,.2f} average sales volume per transaction.",
            f"Revenue is {fmt(total_sales)} and profit margin is {profit_margin:.2f}%.",
            f"Top region: {top_region['region']} with {fmt(top_region['total_sales'])}." if top_region else "No regional performance data is available.",
            f"Lowest-sales region: {bottom_region['region']} with {fmt(bottom_region['total_sales'])}." if bottom_region else "No regional comparison is available.",
            f"Top product: {top_product['product']} with {fmt(top_product['total_sales'])}." if top_product else "No product performance data is available.",
            f"Lowest-sales product: {bottom_product['product']} with {fmt(bottom_product['total_sales'])}." if bottom_product else "No product comparison is available.",
            f"Revenue growth versus the preceding equal period: {growth:.2f}%." if growth is not None else "Prior-period revenue growth cannot be calculated.",
            f"Customer repeat proxy: {repeat_proxy:,} customer(s) have more than one recorded transaction.",
        ]
        for insight in insights[:10]:
            elements.append(Paragraph('• ' + insight, body))
            elements.append(Spacer(1, 2))

        elements.append(Spacer(1, 8))
        recommendation_rows = []
        if top_region:
            recommendation_rows.append(['High', f"Protect momentum in {top_region['region']}", f"Review which products and channels are driving {fmt(top_region['total_sales'])}"])
        if bottom_region:
            recommendation_rows.append(['Medium', f"Investigate underperformance in {bottom_region['region']}", 'Compare conversion, availability, pricing, and campaign activity'])
        if top_product:
            recommendation_rows.append(['High', f"Scale {top_product['product']}", 'Use inventory, promotions, and cross-selling based on observed demand'])
        if bottom_product:
            recommendation_rows.append(['Medium', f"Review {bottom_product['product']}", 'Verify demand, pricing, margins, and discontinuation options'])
        recommendation_rows.append(['Medium', 'Improve data completeness', 'Capture lead/conversion and explicit product-level profit fields'])
        elements.append(make_table(
            ['Priority', 'Recommendation', 'Supporting Action'],
            recommendation_rows, [25*mm, 68*mm, 79*mm],
            ['CENTER', 'LEFT', 'LEFT'],
        ))

        elements.append(Spacer(1, 12))
        elements.append(Paragraph('9. Conclusion', section))
        conclusion = (
            f"This report summarizes {total_orders:,} sales transactions using the available dataset. "
            f"The strongest identified revenue area is {top_region['region'] if top_region else 'not available'}, "
            f"and the leading product is {top_product['product'] if top_product else 'not available'}. "
            "Management should prioritize evidence-backed actions, monitor monthly trend direction, and improve "
            "data capture where conversion, profit, or customer lifecycle fields are missing."
        )
        elements.append(Paragraph(conclusion, body))

        elements.append(PageBreak())
        elements.append(Paragraph('10. Appendix — Source Records and Plot References', section))
        appendix_rows = []
        for r in df_full.head(30).itertuples(index=False):
            appendix_rows.append([
                str(getattr(r, 'customer_name', ''))[:24],
                str(getattr(r, 'product', ''))[:20],
                fmt(getattr(r, 'amount', 0)),
                str(getattr(r, 'date', '')),
                str(getattr(r, 'region', ''))[:18],
            ])
        elements.append(make_table(
            ['Customer', 'Product', 'Amount', 'Date', 'Region'],
            appendix_rows, [38*mm, 36*mm, 31*mm, 28*mm, 39*mm],
            ['LEFT', 'LEFT', 'RIGHT', 'LEFT', 'LEFT'],
        ))
        elements.append(Spacer(1, 10))
        elements.append(Paragraph(
            'Embedded visualization: Sales Trend chart summarizes the selected date scope. '
            'It reflects database sums after date filtering; no synthetic values are added.',
            body,
        ))

        doc.build(elements, onFirstPage=footer, onLaterPages=footer)
        buffer.seek(0)
        safe_start = start_date.replace('-', '') if start_date else 'all'
        safe_end = end_date.replace('-', '') if end_date else 'all'
        response = send_file(
            buffer,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f'professional_sales_kpi_report_{safe_start}-{safe_end}.pdf',
            conditional=True,
        )
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response
    except Exception as e:
        flash('PDF report generation error: ' + str(e), 'error')
        return redirect(url_for('dashboard'))


@app.route('/report/excel')
def report_excel():
    start_date = _parse_date_param(request.args.get('start_date', ''))
    end_date = _parse_date_param(request.args.get('end_date', ''))
    try:
        db = get_db()
        where = "WHERE 1=1"
        params = []
        if start_date:
            where += " AND date >= ?"
            params.append(start_date)
        if end_date:
            where += " AND date <= ?"
            params.append(end_date)

        source_rows = db.execute(
            "SELECT id, customer_name, product, category, amount, profit, quantity, date, region "
            f"FROM sales_data {where} ORDER BY date, id", params
        ).fetchall()
        df = pd.DataFrame(
            [dict(r) for r in source_rows],
            columns=['id', 'customer_name', 'product', 'category', 'amount', 'profit', 'quantity', 'date', 'region'],
        )
        if df.empty:
            flash('No data is available for Excel export.', 'error')
            return redirect(url_for('dashboard'))

        for column in ('amount', 'profit', 'quantity'):
            df[column] = pd.to_numeric(df[column], errors='coerce')
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df[df['date'].notna()].copy()
        df['Date'] = df['date'].dt.strftime('%Y-%m-%d')
        df['Month'] = df['date'].dt.strftime('%Y-%m')

        total_sales = float(df['amount'].fillna(0).sum())
        total_profit = float(df['profit'].fillna(0).sum())
        total_orders = int(len(df))
        unique_customers = int(df['customer_name'].replace('', pd.NA).nunique())
        average_order_value = float(df['amount'].fillna(0).mean()) if total_orders else 0.0
        profit_margin = (total_profit / total_sales * 100) if total_sales else None

        daily = df.groupby('date', as_index=False).agg(
            **{
                'Total Sales': ('amount', 'sum'),
                'Total Profit': ('profit', 'sum'),
                'Quantity': ('quantity', 'sum'),
                'Orders': ('amount', 'count'),
            }
        ).rename(columns={'date': 'Date'})
        daily['Date'] = daily['Date'].dt.strftime('%Y-%m-%d')

        monthly = df.groupby('Month', as_index=False).agg(
            **{
                'Total Sales': ('amount', 'sum'),
                'Total Profit': ('profit', 'sum'),
                'Quantity': ('quantity', 'sum'),
                'Orders': ('amount', 'count'),
            }
        )
        region = (
            df.groupby('region', as_index=False, dropna=False)
            .agg(
                Total_Sales=('amount', 'sum'),
                Total_Profit=('profit', 'sum'),
                Quantity=('quantity', 'sum'),
                Orders=('amount', 'count'),
                Unique_Customers=('customer_name', 'nunique'),
                Average_Order_Value=('amount', 'mean'),
            )
            .fillna({'region': 'Unknown'})
            .sort_values('Total_Sales', ascending=False)
        )
        product = (
            df.groupby('product', as_index=False, dropna=False)
            .agg(
                Total_Sales=('amount', 'sum'),
                Total_Profit=('profit', 'sum'),
                Quantity=('quantity', 'sum'),
                Orders=('amount', 'count'),
                Average_Sale=('amount', 'mean'),
            )
            .fillna({'product': 'Unknown'})
            .sort_values('Total_Sales', ascending=False)
        )
        customers = (
            df.groupby('customer_name', as_index=False, dropna=False)
            .agg(
                Total_Spent=('amount', 'sum'),
                Total_Profit=('profit', 'sum'),
                Purchases=('amount', 'count'),
                Average_Purchase=('amount', 'mean'),
            )
            .fillna({'customer_name': 'Unknown'})
            .sort_values('Total_Spent', ascending=False)
        )

        ml_result = _get_ml_result(mode='fast', horizon=30)
        ml_data = ml_result.get('data', {}) if ml_result.get('success') else {}
        forecast = ml_data.get('forecast', {})
        segments = ml_data.get('customer_segments', {})
        anomalies = ml_data.get('anomaly_detection', {})

        ml_metrics_rows = []
        if forecast.get('available'):
            for name, value in forecast.get('metrics', {}).items():
                ml_metrics_rows.append({'Metric': name, 'Value': value})
            ml_metrics_rows.append({'Metric': 'Model', 'Value': forecast.get('model')})
            ml_metrics_rows.append({
                'Metric': 'Forecast Horizon',
                'Value': f"{len(forecast.get('forecast', []))} days",
            })
        else:
            ml_metrics_rows.append({
                'Metric': 'Status',
                'Value': forecast.get('reason', 'Forecast unavailable'),
            })
        ml_metrics = pd.DataFrame(ml_metrics_rows)

        forecast_rows = [
            {
                'Date': row['date'],
                'Predicted Revenue': row['predicted_revenue'],
                'Predicted Profit': row.get('predicted_profit'),
            }
            for row in forecast.get('forecast', [])
        ] if forecast.get('available') else []
        forecast_df = pd.DataFrame(forecast_rows)

        segment_rows = segments.get('summary', []) if segments.get('available') else []
        segment_df = pd.DataFrame(segment_rows)
        anomaly_rows = anomalies.get('anomalies', []) if anomalies.get('available') else []
        anomaly_df = pd.DataFrame(anomaly_rows)

        recommendation_rows = [
            {'Priority': 'High', 'Insight': 'Protect top revenue drivers', 'Action': 'Review the leading product and region and maintain inventory and promotion support.'},
        ]
        if not product.empty:
            recommendation_rows.append({
                'Priority': 'High',
                'Insight': f"Top product: {product.iloc[0]['product']}",
                'Action': f"Revenue: {float(product.iloc[0]['Total_Sales']):,.2f}",
            })
        if not region.empty:
            recommendation_rows.append({
                'Priority': 'Medium',
                'Insight': f"Region with lowest revenue: {region.iloc[-1]['region']}",
                'Action': 'Investigate sales coverage, pricing, availability, and campaign performance.',
            })
        recommendation_rows.append({
            'Priority': 'Medium',
            'Insight': 'Improve dataset completeness',
            'Action': 'Capture profit and quantity consistently to strengthen financial and operational reporting.',
        })
        recommendations = pd.DataFrame(recommendation_rows)

        sales_data = df[['customer_name', 'product', 'category', 'amount', 'profit', 'quantity', 'Date', 'region']].copy()
        sales_data = sales_data.rename(columns={
            'customer_name': 'Customer',
            'product': 'Product',
            'category': 'Category',
            'amount': 'Sales',
            'profit': 'Profit',
            'quantity': 'Quantity',
            'region': 'Region',
        })

        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            summary = pd.DataFrame([{
                'Metric': 'Total Revenue',
                'Value': total_sales,
                'Metric 2': 'Total Profit',
                'Value 2': total_profit,
            }, {
                'Metric': 'Total Orders',
                'Value': total_orders,
                'Metric 2': 'Unique Customers',
                'Value 2': unique_customers,
            }, {
                'Metric': 'Average Order Value',
                'Value': average_order_value,
                'Metric 2': 'Profit Margin',
                'Value 2': profit_margin if profit_margin is not None else 'N/A',
            }, {
                'Metric': 'Start Date',
                'Value': start_date or (df['Date'].min() if not df.empty else 'N/A'),
                'Metric 2': 'End Date',
                'Value 2': end_date or (df['Date'].max() if not df.empty else 'N/A'),
            }])
            summary.to_excel(writer, sheet_name='Executive Summary', index=False)
            sales_data.to_excel(writer, sheet_name='Sales Data', index=False)
            daily.to_excel(writer, sheet_name='Daily Sales', index=False)
            monthly.to_excel(writer, sheet_name='Monthly Sales', index=False)
            region.to_excel(writer, sheet_name='Region Analysis', index=False)
            product.to_excel(writer, sheet_name='Product Analysis', index=False)
            customers.to_excel(writer, sheet_name='Customer Analysis', index=False)
            ml_metrics.to_excel(writer, sheet_name='ML Insights', index=False)
            forecast_df.to_excel(writer, sheet_name='Forecast', index=False)
            segment_df.to_excel(writer, sheet_name='Customer Segments', index=False)
            anomaly_df.to_excel(writer, sheet_name='Anomalies', index=False)
            recommendations.to_excel(writer, sheet_name='Recommendations', index=False)

            for sheet in writer.book.worksheets:
                sheet.freeze_panes = 'A2'
                sheet.auto_filter.ref = sheet.dimensions
                from openpyxl.styles import Font, PatternFill
                for cell in sheet[1]:
                    cell.font = Font(bold=True, color='FFFFFF')
                    cell.fill = PatternFill(fill_type='solid', fgColor='172554')
                for col_cells in sheet.columns:
                    max_len = max(len(str(c.value)) if c.value is not None else 0 for c in col_cells[:1000])
                    sheet.column_dimensions[col_cells[0].column_letter].width = min(max(max_len + 2, 12), 40)
                for row in sheet.iter_rows():
                    for cell in row:
                        if isinstance(cell.value, float):
                            cell.number_format = '#,##0.00'

            from openpyxl.worksheet.table import Table, TableStyleInfo
            for sheet in writer.book.worksheets:
                if sheet.title == 'Executive Summary' or sheet.max_row < 2:
                    continue
                safe_name = ''.join(
                    character for character in sheet.title if character.isalnum()
                )
                table = Table(
                    displayName=f"Tbl{safe_name}",
                    ref=f"A1:{sheet.cell(sheet.max_row, sheet.max_column).coordinate}",
                )
                table.tableStyleInfo = TableStyleInfo(
                    name='TableStyleMedium2',
                    showFirstColumn=False,
                    showLastColumn=False,
                    showRowStripes=True,
                    showColumnStripes=False,
                )
                sheet.add_table(table)

            from openpyxl.formatting.rule import ColorScaleRule
            for sheet_name in ('Product Analysis', 'Region Analysis', 'Customer Analysis'):
                worksheet = writer.book[sheet_name]
                if worksheet.max_column >= 2:
                    worksheet.conditional_formatting.add(
                        f"B2:B{worksheet.max_row}",
                        ColorScaleRule(
                            start_type='min', start_color='FEE2E2',
                            mid_type='percentile', mid_value=50, mid_color='FEF3C7',
                            end_type='max', end_color='DCFCE7',
                        ),
                    )

            from openpyxl.chart import BarChart, Reference
            if not product.empty:
                chart_sheet = writer.book['Product Analysis']
                chart = BarChart()
                chart.title = 'Product Revenue'
                chart.y_axis.title = 'Revenue'
                chart.x_axis.title = 'Product'
                chart.height = 7
                chart.width = 14
                chart.add_data(Reference(chart_sheet, min_col=2, min_row=1, max_row=min(chart_sheet.max_row, 21)), titles_from_data=True)
                chart.set_categories(Reference(chart_sheet, min_col=1, min_row=2, max_row=min(chart_sheet.max_row, 21)))
                chart_sheet.add_chart(chart, f"H2")

            if not monthly.empty:
                chart_sheet = writer.book['Monthly Sales']
                chart = BarChart()
                chart.title = 'Monthly Sales'
                chart.y_axis.title = 'Revenue'
                chart.x_axis.title = 'Month'
                chart.height = 7
                chart.width = 14
                chart.add_data(Reference(chart_sheet, min_col=2, min_row=1, max_row=min(chart_sheet.max_row, 37)), titles_from_data=True)
                chart.set_categories(Reference(chart_sheet, min_col=1, min_row=2, max_row=min(chart_sheet.max_row, 37)))
                chart_sheet.add_chart(chart, 'G2')

        buffer.seek(0)
        safe_start = start_date.replace('-', '') if start_date else 'all'
        safe_end = end_date.replace('-', '') if end_date else 'all'
        response = send_file(
            buffer,
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            as_attachment=True,
            download_name=f'sales_kpi_analysis_{safe_start}-{safe_end}.xlsx',
            conditional=True,
        )
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response
    except Exception as e:
        logger.exception("Excel export failed")
        flash('Excel export could not be completed. Please verify the dataset and retry.', 'error')
        return redirect(url_for('report_center'))


def _load_ml_source(limit=None):
    load_start = time.perf_counter()
    db = get_db()
    columns = {row['name'] for row in db.execute("PRAGMA table_info(ml_source_data)").fetchall()}
    if columns:
        selected = [
            column for column in ('customer_name', 'product', 'category', 'amount', 'profit', 'quantity', 'date', 'region')
            if column in columns
        ]
        table = 'ml_source_data'
    else:
        selected = [
            column for column in ('customer_name', 'product', 'category', 'amount', 'profit', 'quantity', 'date', 'region')
            if column in {row['name'] for row in db.execute("PRAGMA table_info(sales_data)").fetchall()}
        ]
        table = 'sales_data'
    query = f"SELECT {', '.join(selected)} FROM {table}"
    params = ()
    if limit is not None:
        query += " LIMIT ?"
        params = (int(limit),)
    rows = db.execute(query, params).fetchall()
    frame = pd.DataFrame([dict(row) for row in rows], columns=selected)
    return frame, time.perf_counter() - load_start


def _get_ml_result(mode='fast', horizon=30):
    global _ml_insights_cache, _ml_insights_signature, _ml_preprocessed_signature, _ml_preprocessed_data
    request_start = time.perf_counter()
    load_start = time.perf_counter()
    df, measured_load = _load_ml_source()
    loading_seconds = measured_load if measured_load else time.perf_counter() - load_start
    if df.empty:
        return {
            "success": False,
            "status": "validation_error",
            "message": "No data found. Upload a CSV or load the sample dataset first.",
            "data": {},
        }
    signature = dataframe_signature(df)
    cache_key = (signature, 'sales-ml-v3', mode, int(horizon))
    with _ml_cache_lock:
        cached = _ml_results_cache.get(cache_key)
        if cached is not None:
            result = copy.deepcopy(cached)
            timings = result['data'].setdefault('timings', {})
            timings.update({
                'dataset_loading_seconds': round(loading_seconds, 4),
                'preprocessing_seconds': 0.0,
                'feature_engineering_seconds': 0.0,
                'model_training_seconds': 0.0,
                'prediction_seconds': 0.0,
                'pipeline_seconds': round(time.perf_counter() - request_start, 4),
                'cache_hit': True,
            })
            logger.info(
                "ML cache hit mode=%s fingerprint=%s loading=%.4fs total=%.4fs",
                mode, signature[:12], loading_seconds, timings['pipeline_seconds'],
            )
            return result

        if _ml_preprocessed_signature != signature or _ml_preprocessed_data is None:
            preprocessing_start = time.perf_counter()
            clean = preprocess_sales_dataframe(df)
            preprocessing_seconds = time.perf_counter() - preprocessing_start
            _ml_preprocessed_signature = signature
            _ml_preprocessed_data = clean
        else:
            clean = _ml_preprocessed_data
            preprocessing_seconds = 0.0

        baseline_data = None
        if mode == 'advanced':
            fast_key = (signature, 'sales-ml-v3', 'fast', int(horizon))
            baseline_data = _ml_results_cache.get(fast_key)
            if baseline_data is None:
                baseline_result = build_ml_insights(
                    df,
                    horizon=horizon,
                    mode='fast',
                    preprocessed_df=clean,
                ).as_dict()
                baseline_result['data']['timings']['dataset_loading_seconds'] = round(loading_seconds, 4)
                baseline_result['data']['timings']['cache_hit'] = False
                _ml_results_cache[fast_key] = baseline_result
                baseline_data = baseline_result
        result = build_ml_insights(
            df,
            horizon=horizon,
            mode=mode,
            preprocessed_df=clean,
            baseline_data=baseline_data.get('data') if baseline_data else None,
        ).as_dict()
        result['data'].setdefault('timings', {})['dataset_loading_seconds'] = round(loading_seconds, 4)
        result['data']['timings']['preprocessing_seconds'] = round(preprocessing_seconds, 4)
        result['data']['timings']['pipeline_seconds'] = round(time.perf_counter() - request_start, 4)
        result['data']['timings']['cache_hit'] = False
        _ml_results_cache[cache_key] = copy.deepcopy(result)

        while len(_ml_results_cache) > 4:
            oldest_key = next(iter(_ml_results_cache))
            del _ml_results_cache[oldest_key]
        _ml_insights_cache = copy.deepcopy(result)
        _ml_insights_signature = signature
        logger.info(
            "ML pipeline mode=%s fingerprint=%s loading=%.4fs preprocessing=%.4fs model=%.4fs prediction=%.4fs total=%.4fs",
            mode,
            signature[:12],
            result['data']['timings'].get('dataset_loading_seconds', 0),
            result['data']['timings'].get('preprocessing_seconds', 0),
            result['data']['timings'].get('model_training_seconds', 0),
            result['data']['timings'].get('prediction_seconds', 0),
            result['data']['timings'].get('pipeline_seconds', 0),
        )
        return result


@app.route('/reports')
def report_center():
    return render_template('reports.html')


@app.route('/api/compare')
def compare_periods_api():
    start_a = request.args.get('period_a_start', '')
    end_a = request.args.get('period_a_end', '')
    start_b = request.args.get('period_b_start', '')
    end_b = request.args.get('period_b_end', '')
    db = get_db()

    def period_summary(start_date, end_date):
        where = "WHERE 1=1"
        params = []
        if start_date:
            where += " AND date >= ?"
            params.append(start_date)
        if end_date:
            where += " AND date <= ?"
            params.append(end_date)
        row = db.execute(
            "SELECT COALESCE(SUM(amount),0) revenue, COALESCE(SUM(profit),0) profit, "
            "COUNT(*) orders, COUNT(DISTINCT customer_name) customers "
            "FROM sales_data " + where, params
        ).fetchone()
        return dict(row)

    a = period_summary(start_a, end_a)
    b = period_summary(start_b, end_b)
    revenue_growth = ((b['revenue'] - a['revenue']) / abs(a['revenue']) * 100) if a['revenue'] else None
    profit_growth = ((b['profit'] - a['profit']) / abs(a['profit']) * 100) if a['profit'] else None
    return jsonify({
        "success": True,
        "status": "completed",
        "message": "Period comparison generated.",
        "data": {
            "period_a": a,
            "period_b": b,
            "revenue_difference": round(b['revenue'] - a['revenue'], 2),
            "profit_difference": round(b['profit'] - a['profit'], 2),
            "revenue_growth_percent": round(revenue_growth, 2) if revenue_growth is not None else None,
            "profit_growth_percent": round(profit_growth, 2) if profit_growth is not None else None,
        },
    })


@app.route('/assistant')
def assistant_page():
    return render_template('assistant.html')


def _assistant_answer(question):
    db = get_db()
    text = (question or '').strip().lower()
    if not text:
        return {"success": False, "message": "Please enter a question.", "data": {}}

    context = dict(session.get('assistant_context') or {})

    def respond(message, data=None, success=True, remember=None):
        if remember:
            context.update(remember)
            session['assistant_context'] = context
        return {
            "success": success,
            "message": message,
            "data": data or {},
        }

    greeting_words = {'hello', 'hi', 'hey'}
    text_words = set(text.replace('?', ' ').replace('.', ' ').replace(',', ' ').replace('!', ' ').split())
    if text_words & greeting_words or any(
        phrase in text for phrase in ('good morning', 'good afternoon', 'good evening')
    ):
        row_count = int(db.execute("SELECT COUNT(*) FROM sales_data").fetchone()[0])
        dataset_note = (
            "I can answer questions using the active dataset."
            if row_count else "Upload a CSV or Excel sales file and I can analyze it."
        )
        return respond(
            f"Hello! I’m Sales Intelligence AI. {dataset_note} I can explain your data, the app workflow, and the ML results.",
            {"intent": "greeting", "suggestions": [
                "How do I use the app?",
                "What is the total revenue?",
                "Which product generated the most revenue?",
            ]},
        )
    if any(word in text for word in ('help', 'what can you do', 'capabilities', 'examples')):
        return respond(
            "Ask for a dataset summary, columns, date range, revenue, profit, orders, top products, "
            "monthly trends, regions, customers, profit margins, recommendations, or a forecast. "
            "I also answer questions about uploading data, custom graphs, ML Insights, and reports.",
            {"intent": "help", "suggestions": [
                "How do I upload a dataset?",
                "How do I generate a custom graph?",
                "Explain the forecast",
                "Show monthly revenue",
            ]},
        )

    usage_phrases = (
        'how to use', 'how do i use', 'how can i use', 'how does this app work',
        'how does the app work', 'what is this app', 'what does this app do',
        'what is sales kpi', 'how does sales kpi work',
        'how do i upload', 'how can i upload', 'how to upload', 'how to import', 'how do i import',
        'steps to use', 'how to get started', 'how do i get started',
        'how do i generate a graph', 'how to generate a graph', 'how to make a graph',
        'create a chart', 'custom graph',
        'how do i use ml', 'how to use ml', 'how to use machine learning',
        'how do i use reports', 'how do i export', 'how to export',
        'how to download', 'how do i download',
    )
    if any(phrase in text for phrase in usage_phrases):
        if 'graph' in text or 'chart' in text:
            message = (
                "To build a custom graph:\n"
                "1. Open Dashboard and go to Custom Graphs.\n"
                "2. Choose an X-axis field, a numeric metric, and an aggregation.\n"
                "3. Select a chart style and apply an optional date or category filter.\n"
                "4. Select Generate Graph. The chart uses the active dataset."
            )
            intent = "custom_graph_help"
        elif 'ml' in text or 'machine learning' in text or 'insight' in text or 'prediction' in text:
            message = (
                "To use ML Insights:\n"
                "1. Load a dated sales dataset from Upload Data.\n"
                "2. Open ML Insights to see the fast forecast and held-out evaluation metrics.\n"
                "3. Select Run advanced analysis for the additional customer and anomaly analysis.\n"
                "4. Review the model limitations and metrics before using a forecast for decisions."
            )
            intent = "ml_help"
        elif 'export' in text or 'download' in text or 'report' in text:
            message = (
                "To export a report:\n"
                "1. Open Reports, or use the export buttons on Dashboard.\n"
                "2. Choose PDF or Excel and set the optional date range.\n"
                "3. Select Download. The workbook includes the source rows and analysis sheets."
            )
            intent = "reports_help"
        elif 'upload' in text or 'import' in text:
            message = (
                "To upload data:\n"
                "1. Open Upload Data and choose a CSV or Excel file.\n"
                "2. Review and confirm the column mapping if prompted.\n"
                "3. Select Upload & Process Data, then review the dashboard and Data page."
            )
            intent = "upload_help"
        else:
            message = (
                "Here’s how to use Sales KPI:\n"
                "1. Open Upload Data and choose a sales CSV or Excel file.\n"
                "2. Review the column mapping if the app asks, then load the data.\n"
                "3. Open Dashboard to explore KPIs, product shares, charts, and date filters.\n"
                "4. Open ML Insights for fast results; request advanced analysis when needed.\n"
                "5. Open Reports to download PDF/Excel workbooks, and ask me questions in plain language."
            )
            intent = "app_help"
        return respond(message, {"intent": intent})

    if any(word in text for word in ('thank', 'thanks')):
        return respond("You’re welcome. Ask me about the dataset or any app feature whenever you need help.",
                       {"intent": "thanks"})
    if 'how are you' in text or 'what is up' in text or "what's up" in text:
        return respond(
            "I’m ready to help you explore your sales data. Ask me a normal business question or how to use a feature.",
            {"intent": "small_talk"},
        )
    if any(phrase in text for phrase in (
        'who are you', "what's your name", 'what is your name', 'what are you',
    )):
        return respond(
            "I’m Sales Intelligence AI. I use predefined, read-only analytics against the active dataset; no LLM is configured for this app.",
            {"intent": "identity"},
        )

    row_count = int(db.execute("SELECT COUNT(*) FROM sales_data").fetchone()[0])
    if not row_count:
        return respond("No uploaded data is available yet. Upload a CSV or Excel file, then ask me again.",
                       {"question": question, "intent": "no_data"}, success=False)

    summary_row = db.execute(
        "SELECT COUNT(*) orders, COUNT(DISTINCT customer_name) customers, "
        "COUNT(amount) amount_rows, SUM(amount) revenue, COUNT(profit) profit_rows, SUM(profit) profit "
        "FROM sales_data"
    ).fetchone()
    summary = dict(summary_row)
    revenue_available = summary['amount_rows'] == summary['orders']
    profit_available = summary['profit_rows'] == summary['orders']
    revenue = float(summary['revenue'] or 0)
    profit = float(summary['profit'] or 0)
    margin = profit / revenue * 100 if profit_available and revenue else None
    product_names = [str(row['product']) for row in db.execute(
        "SELECT DISTINCT product FROM sales_data WHERE product IS NOT NULL AND TRIM(product) != ''"
    ).fetchall()]
    mentioned_products = [
        name for name in sorted(product_names, key=len, reverse=True)
        if name.casefold() in text
    ]
    compare_request = any(token in text for token in ('compare', ' versus ', ' vs ', 'difference between'))
    previous_product = context.get('last_product')

    quantity_question = any(term in text for term in ('quantity', 'unit', 'consum', 'how many item'))
    if quantity_question:
        quantity_totals = db.execute(
            "SELECT COUNT(*) orders, COUNT(quantity) quantity_rows, SUM(quantity) total_quantity "
            "FROM sales_data"
        ).fetchone()
        if quantity_totals['quantity_rows'] != quantity_totals['orders']:
            return respond(
                "Product consumption cannot be calculated reliably because some records have no quantity value.",
                {"intent": "product_quantity", "available": False}, success=False,
            )
        total_quantity = float(quantity_totals['total_quantity'] or 0)
        if mentioned_products:
            row = db.execute(
                "SELECT product, SUM(quantity) quantity, SUM(amount) revenue, COUNT(*) orders "
                "FROM sales_data WHERE product = ? GROUP BY product",
                (mentioned_products[0],),
            ).fetchone()
            if not row:
                return respond("That product has no matching records.", {"intent": "product_quantity"}, success=False)
            share = float(row['quantity'] or 0) / total_quantity * 100 if total_quantity else None
            share_text = f", {share:.2f}% of recorded units" if share is not None else ""
            return respond(
                f"{row['product']} accounts for {float(row['quantity'] or 0):,.2f} recorded units{share_text}.",
                {"intent": "product_quantity", "product": dict(row), "quantity_share_percent":
                    round(share, 2) if share is not None else None},
                remember={"last_product": row['product']},
            )
        rows = [dict(row) for row in db.execute(
            "SELECT product, SUM(quantity) quantity FROM sales_data "
            "WHERE product IS NOT NULL GROUP BY product ORDER BY quantity DESC LIMIT 5"
        ).fetchall()]
        if not rows:
            return respond("Product quantity data is unavailable.", {"intent": "product_quantity"}, success=False)
        for row in rows:
            row['share_percent'] = round(float(row['quantity'] or 0) / total_quantity * 100, 2) if total_quantity else None
        message = "Product consumption by recorded units: " + "; ".join(
            f"{row['product']} ({float(row['quantity'] or 0):,.2f} units, "
            f"{row['share_percent']:.2f}%)" if row['share_percent'] is not None
            else f"{row['product']} ({float(row['quantity'] or 0):,.2f} units)"
            for row in rows
        )
        return respond(message, {"intent": "product_quantity", "products": rows, "total_quantity": total_quantity})

    if mentioned_products and not compare_request and any(
        term in text for term in ('revenue', 'sales', 'profit', 'margin', 'product', 'item', 'sku')
    ):
        row = db.execute(
            "SELECT product, SUM(amount) revenue, COUNT(*) orders, "
            "COUNT(profit) profit_rows, SUM(profit) profit "
            "FROM sales_data WHERE product = ? GROUP BY product",
            (mentioned_products[0],),
        ).fetchone()
        if row:
            if any(term in text for term in ('profit', 'margin')):
                if row['profit_rows'] != row['orders']:
                    return respond(
                        f"Profit for {row['product']} is unavailable because some matching records are missing profit values.",
                        {"intent": "product_profit", "available": False}, success=False,
                    )
                product_profit = float(row['profit'] or 0)
                product_revenue = float(row['revenue'] or 0)
                if 'margin' in text and not product_revenue:
                    return respond(
                        f"{row['product']} has no recorded revenue, so its profit margin cannot be calculated.",
                        {"intent": "product_profit", "available": False}, success=False,
                    )
                product_margin = product_profit / product_revenue * 100 if product_revenue else None
                margin_result = f" with a {product_margin:.2f}% margin" if product_margin is not None else ""
                return respond(
                    f"{row['product']} has ₹{product_profit:,.2f} recorded profit{margin_result}.",
                    {"intent": "product_profit", "product": row['product'], "profit": product_profit,
                     "profit_margin": round(product_margin, 2) if product_margin is not None else None},
                    remember={"last_product": row['product']},
                )
            if not revenue_available:
                return respond(
                    f"Revenue for {row['product']} is unavailable because some dataset records are missing amounts.",
                    {"intent": "product_detail", "available": False}, success=False,
                )
            return respond(
                f"{row['product']} generated ₹{float(row['revenue'] or 0):,.2f} revenue across {row['orders']:,} records.",
                {"intent": "product_detail", "product": dict(row)},
                remember={"last_product": row['product']},
            )

    follow_up_product_metric = any(term in text for term in (
        'its profit', 'their profit', 'and profit', 'what about profit', 'profit for it',
        'its margin', 'its revenue', 'their revenue', 'and revenue', 'revenue for it',
        'its sales', 'their sales', 'and sales', 'sales for it', 'how much did it sell',
        'tell me more about it',
    ))
    if previous_product and not mentioned_products and not compare_request and follow_up_product_metric:
        row = db.execute(
            "SELECT SUM(amount) revenue, COUNT(*) orders, COUNT(profit) profit_rows, SUM(profit) profit "
            "FROM sales_data WHERE product = ?",
            (previous_product,),
        ).fetchone()
        if not row or not row['orders']:
            return respond(
                f"I could not find {previous_product} in the active dataset. Ask about a listed product.",
                {"intent": "product_detail", "available": False},
                success=False,
                remember={"last_product": None},
            )
        if any(term in text for term in ('profit', 'margin')):
            if row['profit_rows'] != row['orders']:
                return respond(
                    f"Profit for {previous_product} is unavailable because some matching records are missing profit values.",
                    {"intent": "product_profit", "available": False}, success=False,
                )
            product_profit = float(row['profit'] or 0)
            product_revenue = float(row['revenue'] or 0)
            product_margin = product_profit / product_revenue * 100 if product_revenue else None
            margin_text = (
                f" Its profit margin is {product_margin:.2f}%."
                if product_margin is not None else " Its profit margin is unavailable because revenue is zero."
            )
            return respond(
                f"{previous_product} has ₹{product_profit:,.2f} recorded profit.{margin_text}",
                {"intent": "product_profit", "product": previous_product, "profit": product_profit,
                 "profit_margin": round(product_margin, 2) if product_margin is not None else None},
            )
        return respond(
            f"{previous_product} generated ₹{float(row['revenue'] or 0):,.2f} revenue across {row['orders']:,} records.",
            {"intent": "product_detail", "product": previous_product, "revenue": float(row['revenue'] or 0)},
        )

    if any(term in text for term in ('column', 'fields present', 'schema', 'headers')):
        import json
        metadata = db.execute(
            "SELECT column_mapping_json, missing_fields_json FROM dataset_schema ORDER BY id DESC LIMIT 1"
        ).fetchone()
        mapping = {}
        missing_fields = []
        if metadata:
            try:
                mapping = json.loads(metadata['column_mapping_json'] or '{}')
                missing_fields = json.loads(metadata['missing_fields_json'] or '[]')
            except json.JSONDecodeError:
                logger.warning("Unable to read active dataset column mapping metadata")
        base_columns = ('customer_name', 'product', 'amount', 'date', 'region', 'category', 'profit', 'quantity')
        present = []
        for column in base_columns:
            if column not in missing_fields and (column not in ('category', 'profit', 'quantity') or
                                                 int(db.execute(f"SELECT COUNT({column}) FROM sales_data").fetchone()[0]) > 0):
                original = mapping.get(column)
                present.append(f"{column} ({original})" if original and original != column else column)
        return respond(
            "The active dataset includes: " + ", ".join(present) + ".",
            {"intent": "columns", "columns": present},
        )

    if any(term in text for term in ('date range', 'earliest date', 'latest date', 'first date', 'last date')):
        dates = db.execute("SELECT MIN(date) first_date, MAX(date) last_date FROM sales_data").fetchone()
        if not dates['first_date'] or not dates['last_date']:
            return respond("A valid date range cannot be determined from the active records.",
                           {"intent": "date_range"}, success=False)
        return respond(
            f"The recorded date range is {dates['first_date']} through {dates['last_date']}.",
            {"intent": "date_range", "first_date": dates['first_date'], "last_date": dates['last_date']},
        )

    if any(term in text for term in ('how many order', 'number of order', 'order count', 'transactions available')):
        return respond(f"There are {summary['orders']:,} sales records in the active dataset.",
                       {"intent": "order_count", "orders": summary['orders']})

    if any(term in text for term in ('average order value', 'average transaction value', 'aov')):
        if not revenue_available or not summary['orders']:
            return respond("Average order value is unavailable because complete revenue data is missing.",
                           {"intent": "average_order_value", "available": False}, success=False)
        average_order_value = revenue / summary['orders']
        return respond(
            f"Average recorded order value is ₹{average_order_value:,.2f} across {summary['orders']:,} records.",
            {"intent": "average_order_value", "average_order_value": round(average_order_value, 2),
             "orders": summary['orders']},
        )

    if any(term in text for term in ('total revenue', 'revenue generated', 'how much revenue', 'my revenue', 'total sales', 'sales total')):
        if not revenue_available:
            return respond("Revenue is unavailable because some records do not have a valid amount.",
                           {"intent": "revenue", "available": False}, success=False)
        return respond(f"Total recorded revenue is ₹{revenue:,.2f}.",
                       {"intent": "revenue", "revenue": revenue})

    if any(term in text for term in ('profit margin', 'total profit', 'profit total', 'net profit')):
        if not profit_available:
            return respond("Profit cannot be calculated reliably because the dataset has missing profit values or no profit field.",
                           {"intent": "profit", "available": False}, success=False)
        if any(term in text for term in ('margin', 'percentage', 'percent')) and margin is None:
            return respond(
                f"Total profit is ₹{profit:,.2f}, but a profit margin cannot be calculated because recorded revenue is zero.",
                {"intent": "profit_margin", "profit": profit, "profit_margin": None}, success=False,
            )
        if any(term in text for term in ('margin', 'percentage', 'percent')):
            return respond(f"Total profit is ₹{profit:,.2f}, a {margin:.2f}% margin on recorded revenue.",
                           {"intent": "profit_margin", "profit": profit, "profit_margin": round(margin, 2)})
        return respond(f"Total recorded profit is ₹{profit:,.2f}.",
                       {"intent": "profit", "profit": profit})

    if any(term in text for term in ('summary', 'overview', 'how is the business', 'how are sales', 'dataset')):
        profit_text = f"₹{profit:,.2f} profit" if profit_available else "profit data unavailable"
        margin_text = f"{margin:.2f}% profit margin" if margin is not None else "profit margin unavailable"
        revenue_text = f"₹{revenue:,.2f} revenue" if revenue_available else "revenue unavailable"
        return respond(
            f"The dataset has {summary['orders']:,} transactions and {summary['customers']:,} customers, "
            f"with {revenue_text}, {profit_text}, and {margin_text}.",
            {"intent": "summary", "orders": summary['orders'], "customers": summary['customers'],
             "revenue": revenue if revenue_available else None,
             "profit": profit if profit_available else None,
             "profit_margin": round(margin, 2) if margin is not None else None},
        )

    if any(term in text for term in ('accuracy', 'performance', 'evaluation', 'model metric')) and any(
        term in text for term in ('model', 'forecast', 'prediction', 'ml')
    ):
        ml_result = _get_ml_result()
        forecast = ml_result.get("data", {}).get("forecast", {})
        metrics = forecast.get("metrics", {})
        if forecast.get("available") and metrics:
            metric_text = "; ".join(
                f"{name}: {value}" for name, value in metrics.items()
                if isinstance(value, (int, float))
            )
            return respond(
                f"The {forecast.get('model', 'forecast model')} evaluation uses held-out records. "
                f"Available metrics: {metric_text or 'none'}. R² is a fit metric, not a percent-accuracy score.",
                {"intent": "model_evaluation", "model": forecast.get("model"), "metrics": metrics},
            )
        return respond(
            forecast.get("reason", "Model evaluation metrics are unavailable for this dataset."),
            {"intent": "model_evaluation", "available": False}, success=False,
        )

    if 'predict' in text or 'forecast' in text or 'next month' in text:
        ml_result = _get_ml_result()
        forecast = ml_result.get("data", {}).get("forecast", {})
        if forecast.get("available"):
            forecast_rows = forecast.get("forecast", [])[:30]
            predicted = sum(float(r["predicted_revenue"]) for r in forecast_rows)
            metrics = forecast.get("metrics", {})
            mae = metrics.get('MAE')
            r2 = metrics.get('R2')
            mae_text = f"₹{mae:,.2f}" if isinstance(mae, (int, float)) else "N/A"
            r2_text = f"{r2:.4f}" if isinstance(r2, (int, float)) else "N/A"
            return respond(
                f"The model forecasts about ₹{predicted:,.2f} over the next 30 days using {forecast.get('model', 'the available model')}. "
                f"Held-out MAE is {mae_text}; R² is {r2_text}. This is a trend-based estimate, not a guarantee.",
                {"intent": "forecast", "predicted_next_30_days": round(predicted, 2),
                 "forecast": forecast_rows, "metrics": metrics},
            )
        return respond(
            forecast.get("reason", "A reliable forecast is not available for this dataset."),
            {"intent": "forecast", "available": False}, success=False,
        )

    if 'profit' in text and 'product' in text and any(word in text for word in ('highest', 'top', 'best', 'most', 'low', 'margin', 'least')):
        if not profit_available:
            return respond("Product profit comparisons are unavailable because complete profit data was not uploaded.",
                           {"intent": "product_profit", "available": False}, success=False)
        rows = [dict(row) for row in db.execute(
            "SELECT product, SUM(profit) profit, SUM(amount) revenue "
            "FROM sales_data GROUP BY product ORDER BY profit ASC"
        ).fetchall()]
        for row in rows:
            row['margin'] = round(row['profit'] / row['revenue'] * 100, 2) if row['revenue'] else None
        if 'low' in text or 'least' in text or 'margin' in text:
            ranked = sorted((row for row in rows if row['margin'] is not None), key=lambda row: row['margin'])
            if not ranked:
                return respond("Product margins cannot be calculated because revenue is zero.",
                               {"intent": "product_profit"}, success=False)
            chosen = ranked[:3]
            message = "Products with the lowest recorded profit margins: " + "; ".join(
                f"{row['product']} ({row['margin']:.2f}%)" for row in chosen
            )
        else:
            chosen = sorted(rows, key=lambda row: row['profit'], reverse=True)[:5]
            message = "Top products by recorded profit: " + "; ".join(
                f"{row['product']} (₹{row['profit']:,.2f})" for row in chosen
            )
        return respond(message, {"intent": "product_profit", "products": chosen})

    if compare_request and len(mentioned_products) >= 2:
        selected_products = mentioned_products[:2]
        rows = [dict(row) for row in db.execute(
            "SELECT product, SUM(amount) revenue, COUNT(*) orders, "
            "COUNT(profit) profit_rows, SUM(profit) profit "
            "FROM sales_data WHERE product IN (?, ?) GROUP BY product",
            selected_products,
        ).fetchall()]
        by_name = {row['product']: row for row in rows}
        pieces = []
        for name in selected_products:
            row = by_name.get(name)
            if row:
                profit_part = (
                    f", profit ₹{row['profit']:,.2f}"
                    if row['profit_rows'] == row['orders'] else ", profit unavailable"
                )
                pieces.append(f"{name}: revenue ₹{row['revenue']:,.2f}{profit_part}")
        return respond(
            "Comparison from the uploaded records — " + "; ".join(pieces) + ".",
            {"intent": "product_comparison", "products": rows},
            remember={"last_product": selected_products[0]},
        )

    if compare_request and previous_product and any(word in text for word in ('second', 'next', 'top', 'best')):
        ranked = [dict(row) for row in db.execute(
            "SELECT product, SUM(amount) revenue, COUNT(*) orders, "
            "COUNT(profit) profit_rows, SUM(profit) profit "
            "FROM sales_data GROUP BY product ORDER BY revenue DESC LIMIT 3"
        ).fetchall()]
        competitor = next(
            (row for index, row in enumerate(ranked) if index > 0 and row['product'] != previous_product),
            None,
        )
        if competitor:
            rows = db.execute(
                "SELECT product, SUM(amount) revenue, COUNT(*) orders, "
                "COUNT(profit) profit_rows, SUM(profit) profit "
                "FROM sales_data WHERE product IN (?, ?) GROUP BY product",
                (previous_product, competitor['product']),
            ).fetchall()
            compared = [dict(row) for row in rows]
            return respond(
                f"{previous_product} generated ₹{next((r['revenue'] for r in compared if r['product'] == previous_product), 0):,.2f} revenue; "
                f"{competitor['product']} generated ₹{competitor['revenue']:,.2f}.",
                {"intent": "product_comparison", "products": compared},
            )

    if len(mentioned_products) >= 2 and compare_request:
        return respond("I couldn’t match both product names to the active dataset. Please use the product names shown on the dashboard.",
                       {"intent": "product_comparison"}, success=False)

    if previous_product and any(term in text for term in ('its profit', 'their profit', 'profit for it', 'what about profit')):
        if not profit_available:
            return respond(f"Profit for {previous_product} is unavailable because complete profit data was not uploaded.",
                           {"intent": "product_profit", "product": previous_product}, success=False)
        row = db.execute(
            "SELECT SUM(profit) profit, SUM(amount) revenue, COUNT(*) orders, COUNT(profit) profit_rows "
            "FROM sales_data WHERE product = ?",
            (previous_product,),
        ).fetchone()
        if not row or row['profit_rows'] != row['orders'] or not row['orders']:
            return respond(f"Profit for {previous_product} is not available in all matching records.",
                           {"intent": "product_profit", "product": previous_product}, success=False)
        margin_value = (row['profit'] / row['revenue'] * 100) if row['revenue'] else None
        margin_text = f" Its profit margin is {margin_value:.2f}%." if margin_value is not None else ""
        return respond(
            f"{previous_product} has ₹{row['profit']:,.2f} recorded profit.{margin_text}",
            {"intent": "product_profit", "product": previous_product, "profit": row['profit'],
             "profit_margin": round(margin_value, 2) if margin_value is not None else None},
        )

    if mentioned_products or any(word in text for word in (
        'product', 'item', 'sku', 'best selling', 'best-selling', 'top seller', 'sold the most',
    )):
        if compare_request and len(mentioned_products) < 2:
            return respond("Name two products to compare, or ask for the top products by revenue.",
                           {"intent": "product_comparison"}, success=False)
        limit = 5 if any(word in text for word in ('top 5', 'five', 'top five')) else 1
        if mentioned_products:
            product = mentioned_products[0]
            row = db.execute(
                "SELECT product, SUM(amount) revenue, COUNT(*) orders, "
                "COUNT(profit) profit_rows, SUM(profit) profit "
                "FROM sales_data WHERE product = ? GROUP BY product",
                (product,),
            ).fetchone()
            if row:
                remember = {"last_product": row['product']}
                profit_part = (
                    f" and ₹{row['profit']:,.2f} profit"
                    if row['profit_rows'] == row['orders'] else "; profit data is unavailable"
                )
                return respond(
                    f"{row['product']} generated ₹{row['revenue']:,.2f} revenue{profit_part}.",
                    {"intent": "product_detail", "product": dict(row)},
                    remember=remember,
                )
        rows = db.execute(
            "SELECT product, ROUND(SUM(amount),2) revenue FROM sales_data "
            "GROUP BY product ORDER BY revenue DESC LIMIT ?", (limit,)
        ).fetchall()
        values = [dict(r) for r in rows]
        if not values:
            return respond("No product values are available in the active dataset.",
                           {"intent": "products"}, success=False)
        if limit == 1:
            message = f"{values[0]['product']} has the highest recorded revenue at ₹{values[0]['revenue']:,.2f}."
        else:
            message = "Top products by revenue: " + "; ".join(
                f"{r['product']} (₹{r['revenue']:,.2f})" for r in values
            )
        return respond(message, {"intent": "products", "products": values},
                       remember={"last_product": values[0]['product']})

    if 'category' in text:
        if any(term in text for term in ('profit', 'profitable', 'margin', 'least')):
            if not profit_available:
                return respond("Category profitability is unavailable because complete profit data was not uploaded.",
                               {"intent": "category_profit", "available": False}, success=False)
            rows = [dict(row) for row in db.execute(
                "SELECT COALESCE(category,'Unknown') category, SUM(profit) profit, "
                "SUM(amount) revenue FROM sales_data GROUP BY COALESCE(category,'Unknown')"
            ).fetchall()]
            for row in rows:
                row['margin'] = row['profit'] / row['revenue'] * 100 if row['revenue'] else None
            rows = sorted(rows, key=lambda row: row['margin'] if row['margin'] is not None else float('inf'))
            if not rows:
                return respond("Category profit data is unavailable.", {"intent": "category_profit"}, success=False)
            row = rows[0]
            margin_text = f" at {row['margin']:.2f}%" if row['margin'] is not None else ""
            return respond(
                f"{row['category']} has the lowest recorded category profit margin{margin_text}.",
                {"intent": "category_profit", "category": row},
            )
        row = db.execute(
            "SELECT COALESCE(category,'Unknown') category, SUM(amount) revenue "
            "FROM sales_data GROUP BY COALESCE(category,'Unknown') ORDER BY revenue DESC LIMIT 1"
        ).fetchone()
        if not row:
            return respond("Category revenue is unavailable in this dataset.",
                           {"intent": "category_revenue"}, success=False)
        return respond(
            f"{row['category']} generates the most recorded category revenue at ₹{row['revenue']:,.2f}.",
            {"intent": "category_revenue", "category": dict(row)},
        )

    if 'region' in text or 'location' in text:
        rows = db.execute(
            "SELECT region, ROUND(SUM(amount),2) revenue, COUNT(*) orders, "
            "COUNT(profit) profit_rows, ROUND(SUM(profit),2) profit "
            "FROM sales_data GROUP BY region ORDER BY revenue DESC"
        ).fetchall()
        values = [dict(r) for r in rows]
        if any(word in text for word in ('weak', 'poor', 'attention', 'lowest', 'worst', 'bottom')):
            weakest = values[-1] if values else None
            message = (
                f"{weakest['region']} has the lowest recorded revenue at ₹{weakest['revenue']:,.2f}."
                if weakest else "Regional performance cannot be calculated."
            )
        else:
            message = "Regional performance: " + "; ".join(
                f"{r['region']} (₹{r['revenue']:,.2f} revenue)" for r in values
            )
        return respond(message, {"intent": "regions", "regions": values})

    if 'customer' in text or 'buyers' in text or 'clients' in text:
        if 'segment' in text:
            ml_result = _get_ml_result()
            segments = ml_result.get('data', {}).get('customer_segments', {})
            if not segments.get('available'):
                return respond(
                    segments.get('reason', "Customer segments are not available for this dataset."),
                    {"intent": "customer_segments", "available": False}, success=False,
                )
            return respond(
                "Customer segment summary: " + "; ".join(
                    f"{item['segment']}: {item['customer_count']} customers"
                    for item in segments.get('summary', [])
                ),
                {"intent": "customer_segments", "segments": segments.get('summary', [])},
            )
        rows = db.execute(
            "SELECT customer_name, ROUND(SUM(amount),2) revenue, COUNT(*) orders "
            "FROM sales_data GROUP BY customer_name ORDER BY revenue DESC LIMIT 5"
        ).fetchall()
        values = [dict(r) for r in rows]
        message = "Top customers: " + "; ".join(
            f"{r['customer_name']} (₹{r['revenue']:,.2f}, {r['orders']} orders)" for r in values
        )
        if 'pattern' in text or 'behaviour' in text or 'behavior' in text:
            repeat_customers = sum(1 for row in values if row['orders'] > 1)
            message += f" The listed customers include {repeat_customers} with more than one order."
        return respond(message, {"intent": "customers", "customers": values})

    if any(word in text for word in ('recommend', 'improve', 'increase', 'grow revenue', 'business decision', 'more attention')):
        product = db.execute(
            "SELECT product, SUM(amount) revenue FROM sales_data GROUP BY product ORDER BY revenue DESC LIMIT 1"
        ).fetchone()
        region = db.execute(
            "SELECT region, SUM(amount) revenue FROM sales_data GROUP BY region ORDER BY revenue ASC LIMIT 1"
        ).fetchone()
        recommendations = []
        if product:
            recommendations.append(f"Review what is driving demand for {product['product']}, the top revenue product.")
        if region:
            recommendations.append(f"Investigate the sales mix and customer reach in {region['region']}, the lowest-revenue region.")
        if profit_available:
            recommendations.append("Compare profit margins before scaling promotions, so revenue growth does not come at the expense of profit.")
        else:
            recommendations.append("Add a complete profit column to evaluate margin impact before making pricing decisions.")
        return respond(
            "Data-grounded next steps: " + " ".join(recommendations),
            {"intent": "recommendations", "recommendations": recommendations},
        )

    if any(word in text for word in (
        'month', 'trend', 'declin', 'decreas', 'drop', 'fell', 'growth', 'pattern', 'seasonality',
    )):
        rows = db.execute(
            "SELECT strftime('%Y-%m', date) month, ROUND(SUM(amount),2) revenue "
            "FROM sales_data GROUP BY month ORDER BY month"
        ).fetchall()
        values = [dict(r) for r in rows]
        if not values:
            return respond("There are no valid dated sales records to analyze.",
                           {"intent": "monthly_trend"}, success=False)
        peak = max(values, key=lambda r: r['revenue']) if values else None
        if peak:
            direction = "insufficient history"
            explanation = "There is not enough monthly history to compare."
            if len(values) >= 2:
                previous = values[-2]['revenue']
                latest = values[-1]['revenue']
                change = latest - previous
                direction = "rising" if change > 0 else ("declining" if change < 0 else "stable")
                if change < 0 and previous:
                    drop = abs(change) / abs(previous) * 100
                    explanation = (
                        f"Revenue fell from ₹{previous:,.2f} to ₹{latest:,.2f} "
                        f"({drop:.2f}% month over month). The dataset shows when it fell, "
                        "but does not establish why; compare product, region, and customer mix for possible drivers."
                    )
                elif change >= 0:
                    explanation = "The latest recorded month did not show a revenue decrease."
            return {
                "success": True,
                "message": f"The strongest month is {peak['month']} with ₹{peak['revenue']:,.2f}. "
                           f"The latest monthly direction is {direction}. {explanation}",
                "data": {"intent": "monthly_trend", "monthly": values[-12:], "peak": peak, "latest_direction": direction},
            }

    if any(word in text for word in ('sales', 'revenue', 'sold', 'sell', 'earned', 'earnings')):
        if not revenue_available:
            return respond("Revenue is unavailable because some records do not have a valid amount.",
                           {"intent": "revenue", "available": False}, success=False)
        return respond(f"Total recorded revenue is ₹{revenue:,.2f}.",
                       {"intent": "revenue", "revenue": revenue})

    return respond(
        "I’m not sure which action you mean, and I can’t answer that precisely from the active dataset or app features. "
        "Try asking about revenue, profit, orders, "
        "products, categories, regions, customers, dates, forecasts, or how to use a page.",
        {"intent": "clarification", "suggestions": [
            "How do I use the app?",
            "What is the total revenue?",
            "Which product generated the most revenue?",
        ]},
    )


@app.route('/api/assistant', methods=['POST'])
def assistant_api():
    payload = request.get_json(silent=True) or {}
    try:
        if not isinstance(payload, dict):
            return jsonify({
                "success": False,
                "message": "Send the question as a JSON object.",
                "data": {},
            }), 400
        question = str(payload.get('question', '') or '').strip()
        if not question:
            return jsonify({
                "success": False,
                "message": "Please enter a question.",
                "data": {},
            }), 400
        if len(question) > 500:
            return jsonify({
                "success": False,
                "message": "Please keep questions under 500 characters.",
                "data": {},
            }), 400
        result = _assistant_answer(question)
        row_count = int(get_db().execute("SELECT COUNT(*) FROM sales_data").fetchone()[0])
        data = result.get('data') or {}
        intent = data.get('intent', '')
        analysis_steps = {
            'greeting': "Recognized a greeting; no sales metric was calculated.",
            'help': "Matched the question to the assistant’s supported analytics and app help.",
            'app_help': "Explained the existing upload, dashboard, ML, and report workflow.",
            'upload_help': "Explained the existing upload and column-mapping workflow.",
            'custom_graph_help': "Explained the existing X/Y fields, aggregation, and chart workflow.",
            'ml_help': "Explained the existing fast/advanced ML Insights workflow.",
            'reports_help': "Explained the existing PDF and Excel report actions.",
            'columns': "Read active source-column metadata and available canonical fields.",
            'date_range': "Read the earliest and latest valid dates in the active records.",
            'order_count': "Counted rows in the active sales table.",
            'revenue': "Summed recorded amounts and checked that every row has a valid amount.",
            'profit': "Summed uploaded profit values only when profit is complete.",
            'profit_margin': "Calculated recorded profit divided by revenue after validating both fields.",
            'average_order_value': "Divided complete recorded revenue by the number of sales records.",
            'summary': "Calculated totals and marked incomplete revenue/profit values unavailable.",
            'forecast': "Read the cached or newly computed forecast and its held-out metrics.",
            'model_evaluation': "Read the forecast's held-out evaluation metrics and distinguished R² from accuracy.",
            'products': "Grouped recorded revenue by product and ranked the results.",
            'product_detail': "Filtered to the requested product and summarized its actual revenue/profit.",
            'product_quantity': "Summed complete uploaded quantities and calculated each product's share of recorded units.",
            'product_comparison': "Compared selected products using parameterized filters on actual records.",
            'product_profit': "Ranked actual product profit/margins and checked data completeness.",
            'category_revenue': "Grouped actual revenue by category and ranked the results.",
            'category_profit': "Calculated category profit margins from complete uploaded profit values.",
            'regions': "Grouped actual revenue by region and ranked the results.",
            'customers': "Grouped actual revenue and order counts by customer.",
            'customer_segments': "Read the available customer-segmentation result from the ML pipeline.",
            'recommendations': "Built cautious next steps from observed product, region, and profit fields.",
            'monthly_trend': "Grouped dated transaction revenue by month and compared available periods.",
            'identity': "Answered a conversational question without querying sales metrics.",
            'thanks': "Responded conversationally without calculating a dataset metric.",
            'small_talk': "Responded conversationally without calculating a dataset metric.",
            'clarification': "Could not safely match the question to a supported metric or app action.",
            'no_data': "Checked for records and found no active dataset.",
        }
        if intent in {'products', 'product_detail'}:
            analysis = "I grouped the active records by product and compared recorded revenue."
        elif intent in analysis_steps:
            analysis = analysis_steps[intent]
        elif 'regions' in data:
            analysis = "I grouped the active records by region and compared recorded sales."
        elif 'customers' in data:
            analysis = "I grouped the active records by customer and ranked recorded revenue."
        elif 'monthly' in data:
            analysis = "I grouped the available dates by month and compared recorded revenue."
        elif any(key in data for key in ('orders', 'revenue', 'profit')):
            analysis = "I used the available transaction, revenue, and profit fields for the summary."
        else:
            analysis = "I prepared a conversational response; no unsupported dataset metric was inferred."
        result['steps'] = [
            {"label": "Understand the question", "detail": question or "No question was provided."},
            {
                "label": "Check the active dataset",
                "detail": f"{row_count:,} transaction rows are currently available."
                if row_count else "No dataset is loaded, so data-based calculations are unavailable.",
            },
            {"label": "Analyze available information", "detail": analysis},
            {
                "label": "Return the result",
                "detail": "The answer is shown above."
                if result.get('success') else result.get('message', "No result is available."),
            },
        ]
        return jsonify(result)
    except Exception as e:
        logger.exception("Assistant request failed")
        return jsonify({
            "success": False,
            "message": "The analytics assistant could not process this question.",
            "data": {"error": str(e)},
        }), 500


@app.route('/api/assistant/clear', methods=['POST'])
def assistant_clear_api():
    session.pop('assistant_context', None)
    return jsonify({"success": True, "message": "Conversation context cleared."})


@app.route('/api/ml/status')
def ml_status_api():
    row_count = int(get_db().execute("SELECT COUNT(*) FROM ml_source_data").fetchone()[0])
    return {
        "success": True,
        "status": "ready" if row_count else "no_data",
        "message": "Dataset available for analysis." if row_count else "No dataset is currently loaded.",
        "data": {"row_count": row_count, "cached": bool(_ml_results_cache)},
    }


def _run_advanced_ml_job(job_id):
    global _active_ml_job_id
    with _ml_jobs_lock:
        job = _ml_jobs.get(job_id)
        if job is None:
            return
        job["status"] = "running"

    try:
        with app.app_context():
            result = _get_ml_result(mode="advanced")
    except Exception:
        logger.exception("Background ML analysis failed job_id=%s", job_id)
        result = {
            "success": False,
            "status": "processing_error",
            "message": "Advanced analysis failed. Please retry or verify the uploaded dataset.",
            "data": {},
        }

    with _ml_jobs_lock:
        job = _ml_jobs.get(job_id)
        if job is not None:
            job["status"] = "completed" if result.get("success") else "failed"
            job["result"] = result
        if _active_ml_job_id == job_id:
            _active_ml_job_id = None


def _queue_advanced_ml_job():
    global _active_ml_job_id
    with _ml_jobs_lock:
        if _active_ml_job_id is not None:
            active_job = _ml_jobs.get(_active_ml_job_id)
            if active_job and active_job["status"] in {"queued", "running"}:
                return _active_ml_job_id

        job_id = uuid.uuid4().hex
        _ml_jobs[job_id] = {"status": "queued", "result": None}
        _active_ml_job_id = job_id
        for stale_id in list(_ml_jobs):
            if len(_ml_jobs) <= 8:
                break
            if stale_id != _active_ml_job_id and _ml_jobs[stale_id]["status"] in {"completed", "failed"}:
                del _ml_jobs[stale_id]
        _ml_job_executor.submit(_run_advanced_ml_job, job_id)
        return job_id


@app.route('/api/ml/insights')
def ml_insights_api():
    try:
        mode = request.args.get('mode', 'fast').strip().lower()
        if mode not in {'fast', 'advanced'}:
            return {
                "success": False,
                "status": "validation_error",
                "message": "Mode must be 'fast' or 'advanced'.",
                "data": {},
            }, 400
        if mode == "advanced" and request.args.get("background") == "1":
            job_id = _queue_advanced_ml_job()
            return {
                "success": True,
                "status": "processing",
                "message": "Advanced analysis is running.",
                "data": {"job_id": job_id},
            }, 202
        return _get_ml_result(mode=mode)
    except Exception as e:
        logger.exception("Unexpected ML insights failure")
        return {
            "success": False,
            "status": "processing_error",
            "message": "ML insights could not be generated. Please verify the uploaded dataset.",
            "data": {"error": str(e)},
        }, 500


@app.route('/api/ml/jobs/<job_id>')
def ml_job_status_api(job_id):
    with _ml_jobs_lock:
        job = _ml_jobs.get(job_id)
        if job is None:
            return jsonify({
                "success": False,
                "status": "not_found",
                "message": "This analysis job is no longer available. Please start it again.",
                "data": {},
            }), 404
        if job["status"] in {"queued", "running"}:
            return jsonify({
                "success": True,
                "status": "processing",
                "message": "Advanced analysis is still running.",
                "data": {"job_id": job_id},
            }), 202
        result = copy.deepcopy(job["result"])
        if job["status"] == "failed":
            return jsonify(result), 500
        return jsonify(result)


@app.route('/ml')
def ml_results():
    response = _get_ml_result()
    if not response["success"]:
        flash(response["message"], "error")
        return render_template(
            'ml.html',
            clusters=[],
            chart_clusters=[],
            rf_accuracy=None,
            rf_results=None,
            lr_accuracy=None,
            lr_results=None,
            ml_status=response,
        )

    data = response["data"]
    segments = data["customer_segments"]
    clusters = segments.get("customers", []) if segments.get("available") else []
    clusters_sorted = sorted(clusters, key=lambda x: x.get("total_amount", 0), reverse=True)
    forecast = data["forecast"]
    return render_template(
        'ml.html',
        clusters=clusters_sorted[:120],
        chart_clusters=clusters_sorted[:60],
        rf_accuracy=None,
        rf_results=None,
        lr_accuracy=None,
        lr_results=None,
        ml_status=response,
    )


if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    init_db()
    print("Server starting at http://127.0.0.1:5000")
    app.run(debug=True)

