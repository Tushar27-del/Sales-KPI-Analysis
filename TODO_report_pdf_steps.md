# PDF Report (TODO.md) - Implementation Tracker

## Step 1 — Dataset Overview section
- [x] Compute rows/cols, fields used, missing value counts (for canonical columns)
- [ ] Add preprocessing description (amount normalization + date parsing)
- [x] Render into PDF (table/text) with consistent spacing



## Step 2 — Overall Sales Performance
- Compute Total Sales, Total Orders, % growth vs previous period (if at least 2 periods)
- Add contribution to growth where feasible
- Render KPI + short narrative

## Step 3 — Monthly Sales Trend analysis
- Aggregate sales by month (Jan–Dec where possible)
- Compute peak month + direction (trend slope proxy)
- Render trend table + (optionally) chart

## Step 4 — KPI Metrics section
- Add formulas for:
  - AOV, customer repeat proxy (if possible), conversion/pipeline proxies (document clearly)
- Compute results and render

## Step 5 — Layout tuning across page transitions
- Add PageBreak/Spacer tuning to prevent extra gaps

## Step 6 — Product-wise + Region-wise analysis
- Top/bottom products + contribution %
- Region-wise top/bottom + contribution %

## Step 7 — Machine Learning Predictions pages
- K-Means segments + customer % share + insights
- Logistic regression accuracy + forecast via monthly aggregation proxy
- Random forest accuracy + confusion matrix summary

## Step 8 — Key Insights + Business Recommendations + Conclusion
- 8–10 insights
- Recommendations bullets
- Conclusion

## Step 9 — Appendix
- Sample rows
- References to embedded plots

