from app import app


def test_pdf_report_generates_for_active_dataset():
    app.config.update(TESTING=True)
    client = app.test_client()

    response = client.get('/load-sample', follow_redirects=True)
    assert response.status_code == 200

    pdf_response = client.get('/report/pdf?report_type=complete')
    assert pdf_response.status_code == 200
    assert pdf_response.mimetype == 'application/pdf'
    assert pdf_response.data.startswith(b'%PDF-')
    assert len(pdf_response.data) > 20_000
    assert 'professional_sales_kpi_report_all-all.pdf' in (
        pdf_response.headers.get('Content-Disposition', '')
    )


def test_pdf_report_supports_selected_report_types():
    app.config.update(TESTING=True)
    client = app.test_client()
    client.get('/load-sample', follow_redirects=True)

    for report_type in ('sales', 'financial', 'product', 'ml'):
        response = client.get('/report/pdf', query_string={'report_type': report_type})
        assert response.status_code == 200
        assert response.mimetype == 'application/pdf'
        assert response.data.startswith(b'%PDF-')
