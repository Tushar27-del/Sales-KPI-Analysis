from app import app


def test_assistant_handles_normal_greeting_and_help():
    app.config.update(TESTING=True)
    client = app.test_client()
    client.get('/load-sample', follow_redirects=True)

    greeting = client.post('/api/assistant', json={'question': 'Hello'})
    assert greeting.status_code == 200
    assert greeting.get_json()['success'] is True
    assert 'Hello!' in greeting.get_json()['message']
    assert [step['label'] for step in greeting.get_json()['steps']] == [
        'Understand the question',
        'Check the active dataset',
        'Analyze available information',
        'Return the result',
    ]

    help_response = client.post('/api/assistant', json={'question': 'What can you do?'})
    assert help_response.status_code == 200
    assert help_response.get_json()['success'] is True
    assert 'summary' in help_response.get_json()['message'].lower()

    usage = client.post('/api/assistant', json={'question': 'How to use the app?'})
    assert usage.status_code == 200
    usage_payload = usage.get_json()
    assert usage_payload['success'] is True
    assert 'Open Upload' in usage_payload['message']
    assert 'Open Dashboard' in usage_payload['message']
    assert 'Open Reports' in usage_payload['message']

    small_talk = client.post('/api/assistant', json={'question': 'How are you?'})
    assert small_talk.status_code == 200
    assert small_talk.get_json()['success'] is True
    assert 'ready to help' in small_talk.get_json()['message'].lower()

    unrelated = client.post('/api/assistant', json={'question': 'What is the meaning of life?'})
    assert unrelated.status_code == 200
    assert 'not sure which action' in unrelated.get_json()['message'].lower()
    assert '30 orders' not in unrelated.get_json()['message'].lower()


def test_assistant_answers_product_region_and_forecast_questions():
    app.config.update(TESTING=True)
    client = app.test_client()
    client.get('/load-sample', follow_redirects=True)

    product = client.post('/api/assistant', json={'question': 'What are the top 5 products?'})
    assert product.status_code == 200
    assert product.get_json()['success'] is True
    assert product.get_json()['data']['products']

    region = client.post('/api/assistant', json={'question': 'Which region needs attention?'})
    assert region.status_code == 200
    assert region.get_json()['success'] is True
    assert 'lowest recorded revenue' in region.get_json()['message'].lower()

    forecast = client.post('/api/assistant', json={'question': 'Predict next month sales'})
    assert forecast.status_code == 200
    payload = forecast.get_json()
    assert payload['success'] is True
    assert 'forecast' in payload['data']


def test_assistant_supports_product_followups_and_clears_session_context():
    app.config.update(TESTING=True)
    client = app.test_client()
    client.get('/load-sample', follow_redirects=True)

    top_product = client.post('/api/assistant', json={'question': 'What is the top product?'})
    assert top_product.status_code == 200
    product_name = top_product.get_json()['data']['products'][0]['product']

    followup = client.post('/api/assistant', json={'question': 'What about its profit?'})
    assert followup.status_code == 200
    assert product_name in followup.get_json()['message']

    cleared = client.post('/api/assistant/clear')
    assert cleared.status_code == 200
    assert cleared.get_json()['success'] is True
    without_context = client.post('/api/assistant', json={'question': 'What about its profit?'})
    assert without_context.status_code == 200
    assert product_name not in without_context.get_json()['message']

def test_assistant_answers_plain_language_app_and_product_questions():
    app.config.update(TESTING=True)
    client = app.test_client()
    client.get('/load-sample', follow_redirects=True)

    app_help = client.post('/api/assistant', json={'question': 'What is this app?'})
    assert app_help.status_code == 200
    assert 'Open Upload Data' in app_help.get_json()['message']

    import_help = client.post('/api/assistant', json={'question': 'How do I import an Excel file?'})
    assert import_help.status_code == 200
    assert 'CSV or Excel' in import_help.get_json()['message']

    best_product = client.post('/api/assistant', json={'question': 'Which is the best selling product?'})
    assert best_product.status_code == 200
    assert 'Laptop' in best_product.get_json()['message']

    product_revenue = client.post('/api/assistant', json={'question': 'What revenue did Laptop make?'})
    assert product_revenue.status_code == 200
    assert 'Laptop generated' in product_revenue.get_json()['message']
    assert '1,736,200' not in product_revenue.get_json()['message']


def test_assistant_rejects_malformed_and_oversized_requests():
    app.config.update(TESTING=True)
    client = app.test_client()

    malformed = client.post('/api/assistant', json=['not', 'a', 'question'])
    assert malformed.status_code == 400
    assert 'JSON object' in malformed.get_json()['message']

    oversized = client.post('/api/assistant', json={'question': 'x' * 501})
    assert oversized.status_code == 400
    assert '500 characters' in oversized.get_json()['message']

    empty = client.post('/api/assistant', json={'question': '  '})
    assert empty.status_code == 400
    assert 'enter a question' in empty.get_json()['message'].lower()
