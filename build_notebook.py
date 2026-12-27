"""Builds a clean, portfolio-ready Jupyter Notebook mirroring the YouTube tutorial."""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.13"},
}

cells = []

def md(text: str):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(text: str):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# End-to-End Supply Chain Analysis Project (DataCo Smart Supply Chain)

> **Reference Tutorial:** *End-to-End Supply Chain Analysis Project Using Python | Data Analyst Portfolio Project* (`https://www.youtube.com/watch?v=Np65Lymn0ZI`)

## Table of Contents
1. **Business Context & Problem Statement** (`00:00 – 03:46`)
2. **Data Loading & Cleaning** (`03:46 – 09:20`)
3. **Feature Engineering** (`09:20 – 13:15`)
4. **Exploratory Data Analysis (EDA)** (`13:15 – 22:30`)
5. **Profitability & Financial Impact Analysis**
6. **Operational Bottleneck Detection** (`22:31 – 28:00`)
7. **Root Cause Analysis**
8. **Time Series & Temporal Trends** (`28:00 – 32:27`)
9. **Machine Learning: Predicting At-Risk Orders (Leakage-Free)** (`32:27 – 38:12`)
10. **Business Recommendations & Strategic Next Steps** (`38:12 – 45:08`)
""")

md("""
## 1. Business Context & Problem Statement

A global supply chain network spans procurement, order processing, warehousing, carrier dispatch, and last-mile delivery. For **DataCo**, frequent **shipping delays deviating from scheduled delivery windows** erode customer trust, inflate operational overhead, and put a large share of revenue and profit at risk.

**Objectives of this project:**
- Quantify the scale and financial exposure of late deliveries across markets, categories, and shipping modes.
- Detect operational bottlenecks and statistically validate the root causes of missed delivery windows.
- Uncover temporal patterns (monthly, day-of-week, and hourly delay fluctuations).
- Build a **leakage-free machine learning model** to flag high-risk orders *at order placement* so operations teams can intervene proactively.
- Deliver prioritized, data-backed strategic recommendations.
""")

code("""
import warnings
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.facecolor": "white", "axes.titleweight": "bold"})

DATA_PATH = Path("data/DataCoSupplyChainDataset.csv")
print("Environment ready. Dataset exists:", DATA_PATH.exists())
""")

md("## 2. Data Loading & Cleaning")

code("""
df_raw = pd.read_csv(DATA_PATH, encoding="latin1")
print(f"Raw shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
print(f"Exact duplicate rows: {df_raw.duplicated().sum():,}")

# Missing value audit
nulls = df_raw.isna().sum()
print("\\nColumns with missing values:")
print(nulls[nulls > 0].to_frame("Missing Count").assign(Pct=lambda x: (x["Missing Count"] / len(df_raw) * 100).round(2)))
""")

code("""
# Drop PII, masked/constant, empty, high-null, URL, and exact duplicate columns
drop_cols = [
    # PII / personal customer details
    "Customer Email", "Customer Password", "Customer Fname", "Customer Lname", "Customer Street",
    # Empty / constant / non-analytical / >85% missing
    "Product Description", "Product Status", "Product Image", "Order Zipcode",
    # Exact duplicate columns (max abs diff = 0.000000)
    "Order Profit Per Order", "Order Item Total", "Order Customer Id",
    "Product Category Id", "Order Item Cardprod Id", "Order Item Product Price",
]

df = df_raw.drop(columns=drop_cols).copy()

# Trim string whitespace
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype(str).str.strip()

# Impute 3 missing Customer Zipcodes
df["Customer Zipcode"] = df["Customer Zipcode"].fillna(-1).astype(int).astype(str)
df.loc[df["Customer Zipcode"] == "-1", "Customer Zipcode"] = "Unknown"

# Parse timestamps
df["order date (DateOrders)"] = pd.to_datetime(df["order date (DateOrders)"])
df["shipping date (DateOrders)"] = pd.to_datetime(df["shipping date (DateOrders)"])

print(f"Cleaned shape: {df.shape[0]:,} rows x {df.shape[1]} columns | Total nulls: {df.isna().sum().sum()}")
print(f"Order date range: {df['order date (DateOrders)'].min()} to {df['order date (DateOrders)'].max()}")
""")

md("""
### Data Hygiene Note
- `Late_delivery_risk == 1` maps **1:1** with `Delivery Status == 'Late delivery'`.
- `Shipping canceled` (7,754 rows = `CANCELED` + `SUSPECTED_FRAUD`) always carries `Late_delivery_risk == 0`. For fair operational delay metrics and ML modeling, we also evaluate **active (non-canceled, non-fraud) orders**.
- `Category Name == 'Electronics'` maps to two different `Category Id` values—noted as a catalog data-governance finding.
""")

md("## 3. Feature Engineering")

code("""
df["Order Processing Time (Days)"] = (
    df["shipping date (DateOrders)"] - df["order date (DateOrders)"]
).dt.total_seconds() / 86400.0
df["Order Processing Time (Hours)"] = df["Order Processing Time (Days)"] * 24.0

df["Delivery Delay (Days)"] = (
    df["Days for shipping (real)"] - df["Days for shipment (scheduled)"]
)
df["Delay Status"] = np.where(
    df["Delivery Delay (Days)"] > 0, "Delayed",
    np.where(df["Delivery Delay (Days)"] == 0, "On Time", "Early")
)
df["Is_Delayed"] = (df["Delivery Delay (Days)"] > 0).astype(int)
df["Is_Canceled_Or_Fraud"] = df["Order Status"].isin(["CANCELED", "SUSPECTED_FRAUD"]).astype(int)

df["Delay Severity"] = np.select(
    [
        df["Delivery Delay (Days)"] < 0,
        df["Delivery Delay (Days)"] == 0,
        df["Delivery Delay (Days)"] == 1,
        df["Delivery Delay (Days)"] == 2,
        df["Delivery Delay (Days)"] >= 3,
    ],
    ["Early (<0d)", "On Time (0d)", "Minor (+1d)", "Moderate (+2d)", "Severe (3+d)"],
    default="Unknown",
)

df["Profit Margin %"] = np.where(
    df["Sales per customer"] > 0,
    (df["Benefit per order"] / df["Sales per customer"]) * 100.0, 0.0
)

od = df["order date (DateOrders)"]
df["Order Year"] = od.dt.year
df["Order Month"] = od.dt.month
df["Order Month Name"] = od.dt.strftime("%b")
df["Order Year-Month"] = od.dt.to_period("M").astype(str)
df["Order DayOfWeek"] = od.dt.day_name()
df["Order DayOfWeek Num"] = od.dt.dayofweek
df["Order Hour"] = od.dt.hour
df["Is_Weekend"] = od.dt.dayofweek.isin([5, 6]).astype(int)

active = df[df["Is_Canceled_Or_Fraud"] == 0].copy()
print(f"Total rows: {len(df):,} | Active orders (excl. canceled/fraud): {len(active):,}")
print(f"Overall Late Risk Rate: {df['Late_delivery_risk'].mean()*100:.2f}% | Active Orders Late Rate: {active['Late_delivery_risk'].mean()*100:.2f}%")
df[["Order Id", "Shipping Mode", "Days for shipment (scheduled)", "Days for shipping (real)",
    "Delivery Delay (Days)", "Delay Status", "Delay Severity", "Profit Margin %"]].head(5)
""")

md("## 4. Exploratory Data Analysis (EDA)")

code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
ds = df["Delivery Status"].value_counts()
axes[0].bar(ds.index, ds.values, color=["#E05A47", "#5B9A6F", "#4A7C9D", "#6C7A89"])
axes[0].set_title("Delivery Status Distribution")
axes[0].tick_params(axis="x", rotation=20)
for i, v in enumerate(ds.values):
    axes[0].text(i, v + 1200, f"{v:,}\\n({v/len(df)*100:.1f}%)", ha="center", fontsize=8.5, fontweight="bold")
axes[0].set_ylim(0, ds.max() * 1.2)

risk = df["Late_delivery_risk"].value_counts().sort_index()
axes[1].pie(
    risk.values, labels=["Not Late (0)", "Late Risk (1)"],
    autopct="%1.1f%%", colors=["#008080", "#E05A47"],
    wedgeprops={"edgecolor": "white", "linewidth": 2, "width": 0.55}, startangle=140
)
axes[1].set_title("Overall Late Delivery Risk Share")
plt.tight_layout()
plt.show()
""")

md("## 5. Profitability & Financial Impact Analysis")

code("""
total_net_sales = df["Sales per customer"].sum()
total_profit = df["Benefit per order"].sum()
loss_orders = df[df["Benefit per order"] < 0]

print(f"Total Net Sales      : ${total_net_sales:,.2f}")
print(f"Total Profit         : ${total_profit:,.2f} ({total_profit/total_net_sales*100:.2f}% margin)")
print(f"Loss-making orders   : {len(loss_orders):,} ({len(loss_orders)/len(df)*100:.2f}%) | Total loss: ${loss_orders['Benefit per order'].sum():,.2f}")

late_exposure = active.groupby("Late_delivery_risk").agg(
    Orders=("Order Item Id", "count"),
    Net_Sales=("Sales per customer", "sum"),
    Total_Profit=("Benefit per order", "sum"),
    Avg_Profit=("Benefit per order", "mean"),
    Avg_Margin_Pct=("Profit Margin %", "mean"),
)
late_exposure
""")

md("## 6. Operational Bottleneck Detection")

code("""
mode_order = ["Same Day", "First Class", "Second Class", "Standard Class"]
mode_summary = active.groupby("Shipping Mode").agg(
    Orders=("Order Item Id", "count"),
    Scheduled_Days=("Days for shipment (scheduled)", "mean"),
    Actual_Days=("Days for shipping (real)", "mean"),
    Avg_Delay=("Delivery Delay (Days)", "mean"),
    Late_Rate_Pct=("Late_delivery_risk", lambda s: s.mean() * 100),
).reindex(mode_order).round(2)
display(mode_summary)

reg_summary = active.groupby("Order Region").agg(
    Orders=("Order Item Id", "count"),
    Late_Rate_Pct=("Late_delivery_risk", lambda s: round(s.mean() * 100, 2)),
    Avg_Delay=("Delivery Delay (Days)", lambda s: round(s.mean(), 2)),
).sort_values("Late_Rate_Pct", ascending=False)
print("\\nTop 10 Highest-Risk Regions:")
display(reg_summary.head(10))
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
axes[0].bar(mode_order, mode_summary["Late_Rate_Pct"], color=["#E8A838", "#E05A47", "#E05A47", "#008080"])
axes[0].axhline(active["Late_delivery_risk"].mean()*100, color="#1B365D", linestyle="--", label="Active Avg")
axes[0].set_title("Late Delivery Rate (%) by Shipping Mode")
axes[0].set_ylim(0, 112)
axes[0].legend()
for i, v in enumerate(mode_summary["Late_Rate_Pct"]):
    axes[0].text(i, v + 2, f"{v:.1f}%", ha="center", fontweight="bold")

hm = active.pivot_table(index="Market", columns="Shipping Mode", values="Late_delivery_risk", aggfunc="mean")[mode_order] * 100
sns.heatmap(hm, annot=True, fmt=".1f", cmap="YlOrRd", vmin=30, vmax=100, ax=axes[1])
axes[1].set_title("Late Rate (%): Market x Shipping Mode")
plt.tight_layout()
plt.show()
""")

md("## 7. Root Cause Analysis (Chi-Square & Cramér's V)")

code("""
cat_drivers = ["Shipping Mode", "Market", "Order Region", "Customer Segment", "Type", "Department Name"]
rows = []
for col in cat_drivers:
    ct = pd.crosstab(active[col], active["Late_delivery_risk"])
    chi2, p, _, _ = stats.chi2_contingency(ct)
    v = np.sqrt(chi2 / (ct.sum().sum() * (min(ct.shape) - 1)))
    rows.append({"Feature": col, "Chi2": round(chi2, 2), "p_value": f"{p:.2e}", "Cramers_V": round(v, 4)})
pd.DataFrame(rows).sort_values("Cramers_V", ascending=False)
""")

code("""
# Inspect the core operational failure: Scheduled vs Actual Shipping Days
sched_vs_real = (
    pd.crosstab(active["Days for shipment (scheduled)"], active["Days for shipping (real)"], normalize="index") * 100
).round(1)
plt.figure(figsize=(8, 4.5))
sns.heatmap(sched_vs_real, annot=True, fmt=".1f", cmap="YlOrRd", cbar_kws={"label": "% of Orders"})
plt.title("Actual vs. Scheduled Shipping Days (% Row Share)")
plt.xlabel("Actual Shipping Days (Real)")
plt.ylabel("Scheduled Shipment Days")
plt.tight_layout()
plt.show()
""")

md("## 8. Time Series & Temporal Trend Analysis")

code("""
monthly = active.groupby("Order Year-Month").agg(
    orders=("Order Item Id", "count"),
    late_rate=("Late_delivery_risk", lambda s: s.mean() * 100),
)
dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow = active.groupby("Order DayOfWeek")["Late_delivery_risk"].mean().reindex(dow_order) * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
x = np.arange(len(monthly))
axes[0].bar(x, monthly["orders"], color="#4A7C9D", alpha=0.4)
axes[0].set_xticks(x[::4])
axes[0].set_xticklabels(monthly.index[::4], rotation=35, ha="right")
axes[0].set_title("Monthly Order Volume & Late Rate (%)")
ax2 = axes[0].twinx()
ax2.plot(x, monthly["late_rate"], color="#E05A47", marker="o", markersize=3, linewidth=2)
ax2.set_ylim(45, 70)
ax2.grid(False)

axes[1].plot(dow_order, dow.values, color="#E05A47", marker="o", linewidth=2.2)
axes[1].set_title("Late Delivery Rate (%) by Day of Week")
axes[1].tick_params(axis="x", rotation=20)
axes[1].set_ylim(54, 61)
plt.tight_layout()
plt.show()
""")

md("""
## 9. Machine Learning: Predicting At-Risk Orders (Leakage-Free)

**Strict Leakage Prevention:** Only features known *at the moment an order is placed* are used. Post-order outcome columns (`Delivery Status`, `Days for shipping (real)`, `shipping date`, `Order Processing Time`, `Delivery Delay (Days)`, `Order Status`) are strictly excluded. We also use an **order-level `GroupShuffleSplit` on `Order Id`** because all line items within the same order share the same `Late_delivery_risk` (preventing multi-item leakage across train/test).
""")

code("""
num_features = [
    "Days for shipment (scheduled)", "Product Price", "Order Item Quantity",
    "Order Item Discount Rate", "Sales", "Order Month", "Order DayOfWeek Num",
    "Order Hour", "Is_Weekend", "Latitude", "Longitude",
]
cat_features = [
    "Shipping Mode", "Type", "Market", "Order Region",
    "Customer Segment", "Department Name", "Category Name",
]

X = active[num_features + cat_features]
y = active["Late_delivery_risk"].astype(int)
groups = active["Order Id"]

# Order-level GroupShuffleSplit prevents multi-item Order Id leakage
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
tr_idx, te_idx = next(gss.split(X, y, groups))
X_train, X_test = X.iloc[tr_idx], X.iloc[te_idx]
y_train, y_test = y.iloc[tr_idx], y.iloc[te_idx]
print(f"Order-level split | Train: {len(X_train):,} ({groups.iloc[tr_idx].nunique():,} orders) | Test: {len(X_test):,} ({groups.iloc[te_idx].nunique():,} orders)")

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_features),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_features),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=500, random_state=42, n_jobs=-1),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=30, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_leaf=10, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, subsample=0.85, colsample_bytree=0.85, eval_metric="logloss", random_state=42, n_jobs=-1),
}

results = []
fitted = {}
for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred), 4),
        "Recall": round(recall_score(y_test, pred), 4),
        "F1-Score": round(f1_score(y_test, pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, prob), 4),
        "PR-AUC": round(average_precision_score(y_test, prob), 4),
    })
    fitted[name] = pipe

comp_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
display(comp_df)
""")

code("""
best_name = comp_df.loc[0, "Model"]
best_pipe = fitted[best_name]
best_pred = best_pipe.predict(X_test)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
cm = confusion_matrix(y_test, best_pred)
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False,
            xticklabels=["Pred: On-Time", "Pred: Late"],
            yticklabels=["Actual: On-Time", "Actual: Late"], ax=axes[0])
axes[0].set_title(f"{best_name} — Confusion Matrix")

feat_names = num_features + list(best_pipe.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"].get_feature_names_out(cat_features))
clf = best_pipe.named_steps["clf"]
imp = clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.abs(clf.coef_[0])
fi = pd.DataFrame({"Feature": feat_names, "Importance": imp}).sort_values("Importance", ascending=False).head(12).sort_values("Importance")
axes[1].barh(fi["Feature"], fi["Importance"], color="#008080")
axes[1].set_title(f"{best_name} — Top 12 Features")
plt.tight_layout()
plt.show()
""")

md("""
## 10. Business Recommendations & Conclusion

1. **Immediate (0–30 days): Recalibrate First Class & Second Class SLAs & Dispatch Cutoffs** — Over **95%** of First Class orders and **~77%** of Second Class orders miss their promised windows, making SLA misalignment the single largest operational root cause.
2. **Short-Term (1–3 months): Deploy the Risk Scoring Model in Order Management** — Flag `Critical` / `High` risk orders at placement to reroute inventory, prioritize pick-pack queues, or proactively communicate updated ETAs.
3. **Medium-Term (3–6 months): Carrier & Regional Hub Audits** — Renegotiate carrier SLAs in top delayed corridors and evaluate regional fulfillment positioning / buffer stock for high-profit, high-risk categories.
4. **Data Governance & Margin Protection** — Fix duplicate `Category Id` mapping (`Electronics`), review deep-discount loss-making orders, and separate fraud/cancellation workflows from carrier delay KPIs.

*See `SUPPLY_CHAIN_REPORT.md` for the full executive report with exact verified metrics and financial impact sizing.*
""")

nb.cells = cells
out_path = Path(__file__).resolve().parent / "supply_chain_analysis.ipynb"
nbf.write(nb, out_path)
print(f"Notebook written to {out_path} ({len(cells)} cells)")
