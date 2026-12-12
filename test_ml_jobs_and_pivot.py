import time

import app as app_module


def _client_with_sample_data(tmp_path, monkeypatch):
    database_path = tmp_path / "sales_kpi.db"
    monkeypatch.setattr(app_module, "DATABASE", str(database_path))
    app_module.init_db()
    app_module.app.config.update(TESTING=True)
    client = app_module.app.test_client()
    response = client.get("/load-sample")
    assert response.status_code == 302
    return client


def test_advanced_ml_runs_as_background_job(tmp_path, monkeypatch):
    client = _client_with_sample_data(tmp_path, monkeypatch)

    response = client.get("/api/ml/insights?mode=advanced&background=1")
    assert response.status_code == 202
    job_id = response.get_json()["data"]["job_id"]

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        response = client.get(f"/api/ml/jobs/{job_id}")
        if response.status_code != 202:
            break
        time.sleep(0.02)

    assert response.status_code == 200
    result = response.get_json()
    assert result["success"]
    assert result["data"]["customer_segments"]
    assert result["data"]["anomaly_detection"]
    assert result["data"]["visualizations"]["product_revenue"]


def test_fast_ml_page_renders_forecast_and_dataset_charts(tmp_path, monkeypatch):
    client = _client_with_sample_data(tmp_path, monkeypatch)

    response = client.get("/ml")

    assert response.status_code == 200
    for chart_id in (
        "forecastChart",
        "monthlyRevenueChart",
        "productRevenueChart",
        "regionRevenueChart",
        "weekdayRevenueChart",
    ):
        assert f'id="{chart_id}"'.encode() in response.data


def test_pivot_table_is_named_and_reachable_from_navigation(tmp_path, monkeypatch):
    client = _client_with_sample_data(tmp_path, monkeypatch)

    page = client.get("/advanced-pivot")
    assert page.status_code == 200
    assert b"<title>Pivot Table</title>" in page.data
    assert b'href="/advanced-pivot"' in page.data

    result = client.post(
        "/advanced-pivot",
        data={
            "row_dimension": "customer_name",
            "column_dimension": "none",
            "metric_value": "SUM",
            "time_grouping": "weekly",
        },
    )
    assert result.status_code == 200
    assert b"Pivot Table Result" in result.data
    assert b"Alice Johnson" in result.data
