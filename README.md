# Python EDA — Customer Churn Analysis

End-to-end exploratory data analysis on IBM's real Telco Customer Churn
dataset: data cleaning, univariate and bivariate analysis, and churn-driver
visualizations, using Pandas, Matplotlib, and Seaborn.

## Tools
Python 3, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

## Dataset
`telco_customer_churn.csv` — 7,043 real customer records from a telecom
company (IBM sample dataset), with demographics, account info (tenure,
contract type, monthly/total charges), service subscriptions, and churn
status.

Source: [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
(originally published by IBM).

## How to run
```bash
pip install -r requirements.txt
python eda_churn_analysis.py
```
Charts are saved to `./charts/`.

## What this covers
1. **Data cleaning** — converting `TotalCharges` from text to numeric and
   handling 11 blank values (traced to brand-new customers with 0 months
   tenure who hadn't been billed yet — not a data error, a real business
   state); outlier capping on `MonthlyCharges` at the 95th percentile.
2. **Univariate analysis** — tenure distribution, overall churn rate.
3. **Bivariate analysis** — churn rate by contract type, by internet
   service type, charges by churn status, tenure by churn status.
4. **Correlation analysis** — heatmap of numeric features against churn.

## Key findings
1. **Overall churn rate: 26.5%** (1,869 of 7,043 customers).
2. **Contract type is the strongest churn driver found**: month-to-month
   customers churn at 42.7%, vs 11.3% for one-year and just 2.8% for
   two-year contracts. Converting month-to-month customers onto longer
   contracts is the single highest-leverage retention lever in this data.
3. **Fiber optic internet customers churn more** (41.9%) than DSL (19.0%)
   or no-internet customers (7.4%) — worth investigating whether this is
   a pricing or service-quality issue.
4. Tenure correlates negatively with churn (-0.35) — the first year of the
   customer relationship is the highest-risk period.
5. Monthly charges correlate positively with churn (0.19) — higher-spend
   customers are somewhat more likely to leave, reinforcing the case for
   proactive retention outreach on high-charge, month-to-month customers.

## Notes on the data
- `TotalCharges` loads as text in the raw CSV because of the 11 blank rows
  mentioned above — always worth checking `df.info()` dtypes before
  assuming a numeric column is actually numeric.
- 352 rows were capped at the 95th percentile of `MonthlyCharges` to reduce
  the influence of extreme outliers on visualizations, while preserving the
  original values for correlation calculations.

## Extension: logistic regression churn model (scikit-learn)
Correlation only looks at one feature at a time. To see which factors
matter most when considered together, and to actually predict churn
probability, I added a logistic regression model (`scikit-learn`) using
tenure, charges, contract type, internet service, paperless billing, and
senior citizen status.

**Results**:
- Test accuracy: 78.3% (evaluated on a held-out 20% test split the model
  never saw during training)
- Strongest predictors, in order: **tenure** (longer tenure → much lower
  churn risk), **two-year contracts** (strong negative/protective effect),
  **fiber optic internet** (positive/risk-increasing effect)
- Notably, `MonthlyCharges` — which looked like a churn driver in the raw
  correlation — becomes only weakly negative once contract type and
  internet service are accounted for. This suggests the earlier positive
  correlation was really being driven by fiber optic customers (who pay
  more and separately churn more for other reasons), not charges
  themselves. This is the kind of nuance a single-variable correlation
  can't catch, but a multi-feature model can.

This model could be used in practice to score existing customers by churn
risk and prioritize retention outreach.

## Next steps
- Try a decision tree or random forest and compare accuracy/interpretability
  against the logistic regression above.
- Deploy findings as an interactive Power BI/Tableau dashboard.