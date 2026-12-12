# TODO

- [ ] Implement ADVANCED PROMPT (20–30 pages) PDF generation in `/report/pdf`
  - [x] Add Dataset Overview section (rows/cols, fields used, missing values, preprocessing)
  - [x] Add Overall Sales Performance (Total Sales, % growth vs previous period)
  - [x] Add Region-wise analysis (top/bottom + contribution %)
  - [x] Add Product-wise analysis (top products + contribution % + profitability proxy)
  - [x] Add Monthly Sales Trend analysis (Jan–Dec + peak/seasonality + direction)
  - [x] Add KPI Metrics section (formulas + computed results incl. conversion/pipeline proxies)
  - [x] Add Data Visualization description section (describe charts embedded in PDF)
  - [x] Add Machine Learning Predictions section
    - [x] K-Means: segments + customer share
    - [x] Linear Regression: MAE/RMSE/R2 and 30-day forecast
    - [x] Isolation Forest anomaly detection status
  - [x] Add Key Insights (8–10) + Business Recommendations
  - [x] Add Conclusion
  - [x] Add Appendix (sample rows + references to plots)
  - [x] Fix report layout to avoid extra gaps at page transitions (use Spacer/PageBreak tuning)
- [x] Run app locally, upload sample_sales.csv, generate PDF, and verify PDF response

