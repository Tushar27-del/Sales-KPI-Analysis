import re
import sqlite3

import app as app_module


def _dashboard_client(tmp_path, monkeypatch, rows):
    database_path = tmp_path / "dashboard_kpis.db"
    monkeypatch.setattr(app_module, "DATABASE", str(database_path))
    app_module.init_db()
    connection = sqlite3.connect(database_path)
    try:
        connection.executemany(
            "INSERT INTO sales_data "
            "(customer_name, product, category, amount, profit, quantity, date, region) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        connection.commit()
    finally:
        connection.close()
    app_module.app.config.update(TESTING=True)
    return app_module.app.test_client()


def test_dashboard_compares_real_dated_periods_and_ranks_best_seller_by_units(tmp_path, monkeypatch):
    rows = []
    for day in range(1, 5):
        rows.append(("A", "Prior", "Office", 10, 2, 1, f"2024-01-{day:02d}", "North"))
    for day in range(5, 9):
        date = f"2024-01-{day:02d}"
        rows.append(("B", "Revenue Winner", "Office", 100, 20, 1, date, "North"))
        rows.append(("C", "Unit Leader", "Office", 10, 2, 10, date, "South"))
    client = _dashboard_client(tmp_path, monkeypatch, rows)

    response = client.get("/dashboard")

    assert response.status_code == 200
    assert b"+1000.00%" in response.data
    assert b"Latest 4 days vs previous 4 days; dated sales only" in response.data
    assert b"40.00 units" in response.data
    best_product = re.search(
        rb'<div class="kpi-label">Top-Selling Product</div>\s*'
        rb'<div class="kpi-value">([^<]+)</div>',
        response.data,
    )
    assert best_product and best_product.group(1) == b"Unit Leader"


def test_dashboard_keeps_growth_unavailable_without_a_prior_period(tmp_path, monkeypatch):
    rows = [("A", "Single", "Office", 12, 3, 1, "2024-01-01", "North")]
    client = _dashboard_client(tmp_path, monkeypatch, rows)

    response = client.get("/dashboard")

    assert response.status_code == 200
    growth = re.search(
        rb'<div class="kpi-label">Revenue Growth</div>\s*'
        rb'<div class="kpi-value">([^<]+)</div>',
        response.data,
    )
    assert growth and growth.group(1) == b"N/A"
