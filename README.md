pytop# Sales KPI Analytics Website

## Project Structure
```
sales_kpi/
├── app.py                  # Main Flask application
├── requirements.txt        # Python dependencies
├── sample_sales.csv        # Sample data for testing
├── templates/
│   ├── index.html          # Home page
│   ├── upload.html         # File upload page
│   ├── dashboard.html      # KPI dashboard
│   └── ml.html             # ML segmentation results
├── static/
│   └── css/style.css       # Stylesheet
├── model/
│   └── kmeans_model.py     # K-Means clustering logic
└── uploads/                # Uploaded CSV files stored here
```

---

## Step 1 – Install Dependencies

Open Command Prompt, navigate to the project folder, then run:

```
cd "C:\Users\Tushar\OneDrive\เอกสาร\Python program\sales_kpi"
pip install -r requirements.txt
```

---

## Step 2 – SQLite Setup

No separate database setup is required. The app creates `sales_kpi.db` automatically on first run.

---

## Step 3 – Run the Flask App

```
cd "C:\Users\Tushar\OneDrive\เอกสาร\Python program\sales_kpi"
python app.py
```

Open your browser and go to: **http://127.0.0.1:5000**

---

## Step 4 – Using the App

1. Go to **Upload** page → upload `sample_sales.csv` or a CSV/Excel dataset
2. Go to **Dashboard** to see KPIs and charts
3. Go to **ML Insights** to see K-Means customer segmentation

---

## CSV Formats Supported

You can use the standard format:

| customer_name | product | amount | date       | region |
|---------------|---------|--------|------------|--------|
| Alice Johnson | Laptop  | 1200   | 2024-01-05 | North  |

The upload form also recognizes common business export names, including:

- Customer: `Customer Name`, `Customer`, `Client`, `Customer ID`
- Product: `Product Name`, `Product`, `Category`, `Item`, `SKU`
- Amount: `Sales`, `Amount`, `Revenue`, `Total`, `Price`
- Date: `Order Date`, `Date`, `Invoice Date`, `Transaction Date`
- Region: `Region`, `State/Province`, `City`, `Territory`, `Market`

For a first walkthrough, open `/upload` and choose **Try with built-in sample data**, or download `sample_sales.csv`.

---

## Features

- Upload CSV sales data
- KPI cards: Total Sales, Orders, Customers, Avg Order Value
- Charts: Line (sales over time), Bar (by product), Pie (by region)
- Date range filtering
- K-Means clustering: High / Medium / Low value customer segments
- Cluster scatter plot visualization
- SQLite database storage

## Dashboard, graphs, and assistant

- Use the theme control in the top navigation to switch between light and dark glass themes.
- The dashboard marks unavailable profit, quantity, or historical growth values as `N/A`; it does not invent comparison values.
- Product insights show consumption and revenue shares only when the required source values are complete.
- Custom graphs can use mapped sales fields and additional uploaded columns. Numeric fields can be aggregated with Sum or Average; charts include bar, line, area, pie, doughnut, and scatter, with date ranges and exact-match categorical filters. Scatter charts require numeric fields, and pie/doughnut charts reject negative values.
- The assistant is a predefined, read-only analytics helper, not an external LLM. It explains its answers, supports product follow-ups, and lets you clear conversation context.
- Fast ML insights show held-out evaluation metrics. Advanced customer and anomaly analysis runs only when requested.

Run the app from the project directory with `python app.py`. The test suite uses the built-in sample-data route, which replaces active sales records; run tests only with a disposable database.
