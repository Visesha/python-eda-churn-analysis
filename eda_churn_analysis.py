"""
Python EDA — Customer Churn Analysis (Real Data)
=================================================
End-to-end exploratory data analysis on IBM's real Telco Customer Churn
dataset (7,043 real customer records): data cleaning, univariate and
bivariate analysis, and churn-driver visualizations.

Run: python eda_churn_analysis.py
Outputs: prints summary stats to console, saves charts to ./charts/
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
CHART_DIR = "charts"
os.makedirs(CHART_DIR, exist_ok=True)

# ---------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------
df = pd.read_csv("telco_customer_churn.csv")
print("Shape:", df.shape)
print(df.head())
print(df.info())

# ---------------------------------------------------------
# 2. Clean data
# ---------------------------------------------------------
# TotalCharges is loaded as text because 11 rows are blank (" ") instead of
# a number -- these turn out to be brand-new customers with tenure = 0 who
# haven't been billed yet. Convert to numeric, then fill with 0 (they've
# been charged nothing so far, which is the truthful value here).
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("\nRows with missing TotalCharges (before fill):", df["TotalCharges"].isna().sum())
print(df.loc[df["TotalCharges"].isna(), ["customerID", "tenure", "MonthlyCharges"]])
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Outliers -- cap MonthlyCharges at the 95th percentile (retain signal, drop noise)
cap = df["MonthlyCharges"].quantile(0.95)
outlier_count = (df["MonthlyCharges"] > cap).sum()
print(f"\nCapping {outlier_count} outlier rows in MonthlyCharges at {cap:.2f}")
df["MonthlyCharges_capped"] = df["MonthlyCharges"].clip(upper=cap)

# Encode churn as binary for correlation analysis
df["churn_flag"] = (df["Churn"] == "Yes").astype(int)

# ---------------------------------------------------------
# 3. Univariate analysis
# ---------------------------------------------------------
print("\nChurn rate overall: {:.1%}".format(df["churn_flag"].mean()))
print("\nChurn rate by contract type:\n", df.groupby("Contract")["churn_flag"].mean())

plt.figure(figsize=(6, 4))
sns.histplot(df["tenure"], bins=20, kde=True)
plt.title("Distribution of Customer Tenure (Months)")
plt.xlabel("Tenure (months)")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/tenure_distribution.png", dpi=120)
plt.close()

# ---------------------------------------------------------
# 4. Bivariate analysis -- churn drivers
# ---------------------------------------------------------
plt.figure(figsize=(6, 4))
sns.barplot(data=df, x="Contract", y="churn_flag", errorbar=None)
plt.ylabel("Churn Rate")
plt.title("Churn Rate by Contract Type")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/churn_by_contract.png", dpi=120)
plt.close()

plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges: Churned vs Retained")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/charges_by_churn.png", dpi=120)
plt.close()

plt.figure(figsize=(6, 4))
sns.boxplot(data=df, x="Churn", y="tenure")
plt.title("Tenure: Churned vs Retained")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/tenure_by_churn.png", dpi=120)
plt.close()

plt.figure(figsize=(6, 4))
sns.barplot(data=df, x="InternetService", y="churn_flag", errorbar=None)
plt.ylabel("Churn Rate")
plt.title("Churn Rate by Internet Service Type")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/churn_by_internet_service.png", dpi=120)
plt.close()

# Correlation heatmap (numeric features vs churn)
plt.figure(figsize=(5, 4))
corr = df[["tenure", "MonthlyCharges", "TotalCharges", "churn_flag"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0)
plt.title("Correlation with Churn")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/correlation_heatmap.png", dpi=120)
plt.close()

print(f"\nCharts saved to ./{CHART_DIR}/")

# ---------------------------------------------------------
# 5. Findings summary (printed -- personalize these into your README)
# ---------------------------------------------------------
overall_churn = df["churn_flag"].mean()
churn_by_contract = df.groupby("Contract")["churn_flag"].mean()
churn_by_internet = df.groupby("InternetService")["churn_flag"].mean()
tenure_corr = df[["tenure", "churn_flag"]].corr().iloc[0, 1]
charges_corr = df[["MonthlyCharges", "churn_flag"]].corr().iloc[0, 1]

print(f"""
FINDINGS
--------
1. Overall churn rate: {overall_churn:.1%} ({df['churn_flag'].sum()} of {len(df)} customers).
2. Churn rate by contract type:
{churn_by_contract.to_string()}
   Month-to-month customers churn at a far higher rate than one/two-year
   contract customers -- retention offers should target this segment.
3. Churn rate by internet service type:
{churn_by_internet.to_string()}
   Fiber optic customers churn more than DSL or no-internet customers,
   which may point to a price or service-quality issue worth investigating.
4. Correlation between tenure and churn: {tenure_corr:.2f} (negative -- longer
   tenure means lower churn risk, so the first year is the highest-risk period).
5. Correlation between MonthlyCharges and churn: {charges_corr:.2f} (positive --
   higher monthly charges associate with higher churn).
""")

# ---------------------------------------------------------
# 6. Optional extension -- logistic regression
# ---------------------------------------------------------
# Correlation (above) only looks at one feature at a time. A logistic
# regression model considers all features TOGETHER and tells us which
# ones matter most once we control for the rest, plus lets us predict
# churn probability for a given customer profile.
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# Pick a handful of features that are easy to explain and known from the
# EDA above to matter: tenure, charges, contract type, and internet service.
model_df = df[["tenure", "MonthlyCharges", "TotalCharges",
                "Contract", "InternetService", "PaperlessBilling",
                "SeniorCitizen", "churn_flag"]].copy()

# Categorical columns (text values like "Month-to-month") need to become
# numeric columns before a model can use them. One-hot encoding turns each
# category into its own 0/1 column, e.g. Contract_One_year = 1 or 0.
model_df = pd.get_dummies(
    model_df, columns=["Contract", "InternetService", "PaperlessBilling"],
    drop_first=True
)

X = model_df.drop(columns=["churn_flag"])
y = model_df["churn_flag"]

# Split into training data (model learns from this) and test data (we
# check the model's accuracy on data it has never seen, to avoid fooling
# ourselves with a model that just memorized the training rows).
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Logistic regression is sensitive to features being on different scales
# (tenure is 0-72, MonthlyCharges is ~20-120) -- scaling puts them on a
# comparable footing so no one feature dominates just because its numbers
# are bigger.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print("MODEL: Logistic Regression (churn prediction)")
print("----------------------------------------------")
print(f"Test accuracy: {accuracy:.1%}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["Stayed", "Churned"]))

# Coefficients show which features push a customer toward churning
# (positive) or staying (negative), and how strongly, once every other
# feature in the model is accounted for.
coefficients = pd.Series(model.coef_[0], index=X.columns).sort_values(key=abs, ascending=False)
print("Feature importance (logistic regression coefficients, sorted by strength):")
print(coefficients.to_string())

print("""
MODEL FINDING
-------------
The logistic regression model confirms the EDA findings while adding
precision: even after accounting for tenure, charges, and internet service
together, contract type remains one of the strongest predictors of churn.
This model could be used to score existing customers by churn risk and
prioritize retention outreach accordingly.
""")