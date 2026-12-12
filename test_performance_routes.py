from io import BytesIO
import sqlite3

import pandas as pd
import pytest

from app import app, _product_analytics


def test_dashboard_contract_and_custom_graph_api():
    app.config.update(TESTING=True)
    client = app.test_client()
    client.get('/load-sample', follow_redirects=True)

    dashboard = client.get('/dashboard')
    assert dashboard.status_code == 200
    assert b'Sales Command Center' in dashboard.data
    assert b'Product Consumption, Revenue &amp; Loss' in dashboard.data

    amount = client.get('/api/custom-graph', query_string={
        'x_axis': 'product',
        'y_axis': 'amount',
        'chart_type': 'bar',
    })
    assert amount.status_code == 200
    payload = amount.get_json()
    assert payload['success'] is True
    assert payload['labels']
    assert payload['values']

    invalid = client.get('/api/custom-graph', query_string={
        'x_axis': 'product',
        'y_axis': 'unknown_metric',
        'chart_type': 'line',
    })
    assert invalid.status_code == 400
    assert invalid.get_json()['error']

    malformed = client.post('/api/custom-graph', json=['not', 'a', 'graph'])
    assert malformed.status_code == 400
    assert 'JSON object' in malformed.get_json()['error']

    filtered = client.get('/api/custom-graph', query_string={
        'x_axis': 'product',
        'y_axis': 'amount',
        'aggregation': 'sum',
        'chart_type': 'bar',
        'filter_column': 'product',
        'filter_value': 'Laptop',
    })
    assert filtered.status_code == 200
    filtered_payload = filtered.get_json()
    assert filtered_payload['labels'] == ['Laptop']
    assert filtered_payload['aggregation'] == 'sum'

    average = client.get('/api/custom-graph', query_string={
        'x_axis': 'product',
        'y_axis': 'amount',
        'aggregation': 'avg',
        'chart_type': 'area',
    })
    assert average.status_code == 200
    assert average.get_json()['aggregation'] == 'avg'
    assert average.get_json()['chart_type'] == 'area'

    doughnut = client.get('/api/custom-graph', query_string={
        'x_axis': 'region',
        'y_axis': 'amount',
        'aggregation': 'sum',
        'chart_type': 'doughnut',
    })
    assert doughnut.status_code == 200
    assert doughnut.get_json()['chart_type'] == 'doughnut'

    scatter = client.get('/api/custom-graph', query_string={
        'x_axis': 'amount',
        'y_axis': 'amount',
        'chart_type': 'scatter',
    })
    assert scatter.status_code == 200
    assert len(scatter.get_json()['points']) == 30

    graph_page = client.get('/dashboard-graph', query_string={
        'x_axis': 'product',
        'y_axis': 'amount',
        'aggregation': 'sum',
        'chart_type': 'bar',
        'filter_column': 'region',
        'filter_value': 'North',
    })
    assert graph_page.status_code == 200
    assert b'Custom Graph Generator' in graph_page.data
    assert b'value="North"' in graph_page.data

    invalid_filter = client.get('/api/custom-graph', query_string={
        'x_axis': 'product',
        'y_axis': 'amount',
        'aggregation': 'sum',
        'filter_column': 'region',
    })
    assert invalid_filter.status_code == 400
    assert 'value' in invalid_filter.get_json()['error'].lower()
    assert 'filter' in invalid_filter.get_json()['error'].lower()


def test_product_analytics_uses_real_product_shares_and_marks_missing_data():
    db = sqlite3.connect(':memory:')
    db.row_factory = sqlite3.Row
    db.execute(
        'CREATE TABLE sales_data (product TEXT, amount REAL, quantity REAL, profit REAL)'
    )
    db.executemany(
        'INSERT INTO sales_data (product, amount, quantity, profit) VALUES (?, ?, ?, ?)',
        [
            ('Widget', 100, 3, 10),
            ('Widget', 50, 1, -20),
            ('Gadget', 350, 6, 70),
        ],
    )

    products = _product_analytics(db, 'WHERE 1=1', [])
    assert products[0]['product'] == 'Gadget'
    assert products[0]['consumption_share'] == 60
    assert products[0]['revenue_share'] == 70
    assert products[0]['loss_share'] == 0
    assert products[1]['consumption_share'] == 40
    assert products[1]['revenue_share'] == 30
    assert products[1]['loss_share'] == 6.67

    db.execute('UPDATE sales_data SET profit = NULL')
    without_profit = _product_analytics(db, 'WHERE 1=1', [])
    assert all(product['loss_share'] is None for product in without_profit)

    db.execute('UPDATE sales_data SET quantity = NULL')
    without_quantity = _product_analytics(db, 'WHERE 1=1', [])
    assert all(product['consumption_share'] is None for product in without_quantity)
    db.close()


def test_ml_fast_cache_and_advanced_mode():
    app.config.update(TESTING=True)
    client = app.test_client()
    client.get('/load-sample', follow_redirects=True)

    first = client.get('/api/ml/insights?mode=fast')
    assert first.status_code == 200
    first_payload = first.get_json()
    assert first_payload['success'] is True
    assert first_payload['data']['timings']['cache_hit'] is False
    assert first_payload['data']['timings']['pipeline_seconds'] > 0

    repeat = client.get('/api/ml/insights?mode=fast')
    assert repeat.status_code == 200
    repeat_payload = repeat.get_json()
    assert repeat_payload['success'] is True
    assert repeat_payload['data']['timings']['cache_hit'] is True
    assert repeat_payload['data']['timings']['model_training_seconds'] == 0
    assert repeat_payload['data']['timings']['prediction_seconds'] == 0
    assert repeat_payload['data']['timings']['pipeline_seconds'] > 0

    advanced = client.get('/api/ml/insights?mode=advanced')
    assert advanced.status_code == 200
    advanced_payload = advanced.get_json()
    assert advanced_payload['success'] is True
    assert 'customer_segments' in advanced_payload['data']
    assert 'anomaly_detection' in advanced_payload['data']


def test_all_download_routes_return_files():
    app.config.update(TESTING=True)
    client = app.test_client()
    client.get('/load-sample', follow_redirects=True)

    csv_response = client.get('/export/cleaned-csv')
    assert csv_response.status_code == 200
    assert csv_response.mimetype == 'text/csv'
    assert csv_response.data

    excel_response = client.get('/report/excel')
    assert excel_response.status_code == 200
    assert excel_response.mimetype == 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    assert excel_response.data.startswith(b'PK')
    assert 'sales_kpi_analysis_all-all.xlsx' in excel_response.headers['Content-Disposition']

    from openpyxl import load_workbook
    import io
    workbook = load_workbook(io.BytesIO(excel_response.data), read_only=True, data_only=False)
    assert 'Sales Data' in workbook.sheetnames
    sales_sheet = workbook['Sales Data']
    assert sales_sheet.max_row >= 31, f"Expected 30 data rows plus header, got {sales_sheet.max_row}"
    assert sales_sheet.max_column >= 8
    assert 'Executive Summary' in workbook.sheetnames
    assert 'Monthly Sales' in workbook.sheetnames
    assert 'Product Analysis' in workbook.sheetnames
    assert 'Region Analysis' in workbook.sheetnames
    assert 'Customer Analysis' in workbook.sheetnames
    assert 'ML Insights' in workbook.sheetnames
    assert 'Recommendations' in workbook.sheetnames

    pdf_response = client.get('/report/pdf?report_type=complete')
    assert pdf_response.status_code == 200
    assert pdf_response.mimetype == 'application/pdf'
    assert pdf_response.data.startswith(b'%PDF-')


def test_custom_graph_can_select_extra_uploaded_columns(tmp_path):
    app.config.update(TESTING=True)
    original_upload_folder = app.config['UPLOAD_FOLDER']
    app.config['UPLOAD_FOLDER'] = str(tmp_path)
    client = app.test_client()
    csv_data = (
        'customer_name,product,category,amount,profit,quantity,date,region,sales_channel,discount_rate\n'
        'A,Widget,Tools,100,20,2,2026-01-01,North,Online,0.10\n'
        'B,Widget,Tools,200,30,4,2026-01-02,South,Online,0.20\n'
        'C,Gadget,Tools,300,40,6,2026-01-03,East,Store,0.50\n'
    )
    try:
        upload = client.post(
            '/upload',
            data={'file': (BytesIO(csv_data.encode('utf-8')), 'custom-sales.csv')},
            content_type='multipart/form-data',
            follow_redirects=True,
        )
        assert upload.status_code == 200
        assert b'3 records uploaded successfully' in upload.data

        dashboard = client.get('/dashboard')
        assert b'value="sales_channel"' in dashboard.data
        assert b'value="discount_rate"' in dashboard.data

        graph = client.get('/api/custom-graph', query_string={
            'x_axis': 'sales_channel',
            'y_axis': 'discount_rate',
            'aggregation': 'avg',
            'chart_type': 'bar',
        })
        assert graph.status_code == 200
        payload = graph.get_json()
        assert payload['labels'] == ['Store', 'Online']
        assert payload['values'] == pytest.approx([0.5, 0.15])

        filtered = client.get('/api/custom-graph', query_string={
            'x_axis': 'product',
            'y_axis': 'amount',
            'aggregation': 'sum',
            'chart_type': 'bar',
            'filter_column': 'sales_channel',
            'filter_value': 'Online',
        })
        assert filtered.status_code == 200
        assert filtered.get_json()['labels'] == ['Widget']
        assert filtered.get_json()['values'] == [300.0]
    finally:
        app.config['UPLOAD_FOLDER'] = original_upload_folder


def test_excel_upload_can_graph_custom_numeric_column(tmp_path):
    app.config.update(TESTING=True)
    original_upload_folder = app.config['UPLOAD_FOLDER']
    app.config['UPLOAD_FOLDER'] = str(tmp_path)
    client = app.test_client()
    workbook = BytesIO()
    pd.DataFrame([
        {
            'customer_name': 'A', 'product': 'Widget', 'category': 'Tools',
            'amount': 100, 'profit': 20, 'quantity': 2, 'date': '2026-01-01',
            'region': 'North', 'unit_cost': 12.5,
        },
        {
            'customer_name': 'B', 'product': 'Gadget', 'category': 'Tools',
            'amount': 200, 'profit': 30, 'quantity': 4, 'date': '2026-01-02',
            'region': 'South', 'unit_cost': 20.0,
        },
    ]).to_excel(workbook, index=False, engine='openpyxl')
    workbook.seek(0)
    try:
        upload = client.post(
            '/upload',
            data={'file': (workbook, 'custom-sales.xlsx')},
            content_type='multipart/form-data',
            follow_redirects=True,
        )
        assert upload.status_code == 200
        assert b'2 records uploaded successfully' in upload.data

        graph = client.get('/api/custom-graph', query_string={
            'x_axis': 'product',
            'y_axis': 'unit_cost',
            'aggregation': 'avg',
            'chart_type': 'bar',
        })
        assert graph.status_code == 200
        assert graph.get_json()['labels'] == ['Gadget', 'Widget']
        assert graph.get_json()['values'] == pytest.approx([20.0, 12.5])
    finally:
        app.config['UPLOAD_FOLDER'] = original_upload_folder
