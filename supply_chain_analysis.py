"""
End-to-End Supply Chain Analysis Project (DataCo Smart Supply Chain Dataset)
===========================================================================
Mirrors the workflow covered in:
"End-to-End Supply Chain Analysis Project Using Python | Data Analyst Portfolio Project"
(https://www.youtube.com/watch?v=Np65Lymn0ZI)

Stages:
  1. Business Context & Data Loading
  2. Data Cleaning & Preprocessing
  3. Feature Engineering
  4. Exploratory Data Analysis (EDA)
  5. Profitability & Financial Impact Analysis
  6. Operational Bottleneck Detection
  7. Root Cause Analysis (Statistical Tests & Drivers)
  8. Time Series & Temporal Trend Analysis
  9. Machine Learning: Predicting At-Risk Orders (Leakage-Free)
 10. Artifact & Metrics Export
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration & Styling
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_RAW_PATH = PROJECT_ROOT / "data" / "DataCoSupplyChainDataset.csv"
DATA_CLEAN_PATH = PROJECT_ROOT / "data" / "cleaned_supply_chain.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Consistent executive color palette
PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "steel": "#4A7C9D",
    "coral": "#E05A47",
    "amber": "#E8A838",
    "sage": "#5B9A6F",
    "slate": "#6C7A89",
    "light_bg": "#F8F9FA",
    "grid": "#E2E6EA",
}

sns.set_theme(style="whitegrid", context="notebook", font_scale=0.98)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#CCCCCC",
    "axes.titleweight": "bold",
    "axes.titlesize": 12.5,
    "axes.labelsize": 10.5,
    "grid.color": PALETTE["grid"],
    "grid.linewidth": 0.7,
    "savefig.dpi": 180,
    "savefig.bbox": "tight",
})


def save_fig(filename: str) -> None:
    path = FIG_DIR / filename
    plt.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  [Saved] {path.name}")


# ---------------------------------------------------------------------------
# 1. Data Loading
# ---------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    print("\n" + "=" * 72)
    print("STAGE 1: DATA LOADING")
    print("=" * 72)
    df = pd.read_csv(path, encoding="latin1")
    print(f"Loaded raw dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Duplicate rows: {df.duplicated().sum():,}")
    return df


# ---------------------------------------------------------------------------
# 2. Data Cleaning & Preprocessing
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    print("\n" + "=" * 72)
    print("STAGE 2: DATA CLEANING & PREPROCESSING")
    print("=" * 72)

    raw_shape = list(df.shape)
    nulls_before = df.isna().sum()
    nulls_report = {k: int(v) for k, v in nulls_before[nulls_before > 0].items()}
    print("Columns with missing values before cleaning:")
    for col, cnt in nulls_report.items():
        print(f"  - {col}: {cnt:,} ({cnt / len(df) * 100:.2f}%)")

    # Columns to drop: PII, masked/constant, empty, mostly null, URLs, exact duplicates
    pii_cols = [
        "Customer Email",
        "Customer Password",
        "Customer Fname",
        "Customer Lname",
        "Customer Street",
    ]
    empty_constant_cols = [
        "Product Description",  # 100% null
        "Product Status",       # constant (0)
        "Product Image",        # URL strings not useful for analytics
        "Order Zipcode",        # 86.2% missing
    ]
    redundant_cols = [
        "Order Profit Per Order",   # identical to Benefit per order
        "Order Item Total",         # identical to Sales per customer
        "Order Customer Id",        # identical to Customer Id
        "Product Category Id",      # identical to Category Id
        "Order Item Cardprod Id",   # identical to Product Card Id
        "Order Item Product Price", # identical to Product Price
    ]
    drop_cols = pii_cols + empty_constant_cols + redundant_cols

    df_clean = df.drop(columns=drop_cols).copy()
    print(f"Dropped {len(drop_cols)} irrelevant / PII / empty / redundant columns.")

    # Trim whitespace in object columns
    for col in df_clean.select_dtypes(include="object").columns:
        df_clean[col] = df_clean[col].astype(str).str.strip()

    # Handle minor missing values in Customer Zipcode (3 rows)
    cust_zip_nulls = int(df_clean["Customer Zipcode"].isna().sum())
    if cust_zip_nulls > 0:
        df_clean["Customer Zipcode"] = df_clean["Customer Zipcode"].fillna(-1).astype(int).astype(str)
        df_clean.loc[df_clean["Customer Zipcode"] == "-1", "Customer Zipcode"] = "Unknown"
    else:
        df_clean["Customer Zipcode"] = df_clean["Customer Zipcode"].astype(int).astype(str)

    # Parse datetime columns
    df_clean["order date (DateOrders)"] = pd.to_datetime(df_clean["order date (DateOrders)"])
    df_clean["shipping date (DateOrders)"] = pd.to_datetime(df_clean["shipping date (DateOrders)"])

    # Remove exact duplicates if any
    dupes_removed = int(df_clean.duplicated().sum())
    if dupes_removed > 0:
        df_clean = df_clean.drop_duplicates().reset_index(drop=True)

    # Note Category Name collision check
    cat_collisions = df_clean.groupby("Category Name")["Category Id"].nunique()
    multi_id_cats = cat_collisions[cat_collisions > 1].index.tolist()

    cleaning_info = {
        "raw_shape": raw_shape,
        "after_drop_shape": list(df_clean.shape),
        "dropped_columns": drop_cols,
        "nulls_before": nulls_report,
        "customer_zipcode_imputed": cust_zip_nulls,
        "duplicates_removed": dupes_removed,
        "multi_id_categories": multi_id_cats,
        "date_range_start": str(df_clean["order date (DateOrders)"].min()),
        "date_range_end": str(df_clean["order date (DateOrders)"].max()),
        "unique_orders": int(df_clean["Order Id"].nunique()),
        "unique_customers": int(df_clean["Customer Id"].nunique()),
        "unique_products": int(df_clean["Product Name"].nunique()),
        "unique_categories": int(df_clean["Category Name"].nunique()),
    }
    print(f"Cleaned dataset: {df_clean.shape[0]:,} rows x {df_clean.shape[1]} columns | Remaining nulls: {df_clean.isna().sum().sum()}")
    print(f"Order date span: {cleaning_info['date_range_start']} to {cleaning_info['date_range_end']}")
    print(f"Multi-ID Category Names noted: {multi_id_cats}")
    return df_clean, cleaning_info


# ---------------------------------------------------------------------------
# 3. Feature Engineering
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 72)
    print("STAGE 3: FEATURE ENGINEERING")
    print("=" * 72)
    df = df.copy()

    # Core supply chain delay & processing metrics
    df["Order Processing Time (Days)"] = (
        df["shipping date (DateOrders)"] - df["order date (DateOrders)"]
    ).dt.total_seconds() / 86400.0
    df["Order Processing Time (Hours)"] = df["Order Processing Time (Days)"] * 24.0

    df["Delivery Delay (Days)"] = (
        df["Days for shipping (real)"] - df["Days for shipment (scheduled)"]
    )

    df["Delay Status"] = np.where(
        df["Delivery Delay (Days)"] > 0,
        "Delayed",
        np.where(df["Delivery Delay (Days)"] == 0, "On Time", "Early"),
    )
    df["Is_Delayed"] = (df["Delivery Delay (Days)"] > 0).astype(int)

    # Canceled / suspected fraud flag (cannot be fulfilled normally)
    df["Is_Canceled_Or_Fraud"] = df["Order Status"].isin(["CANCELED", "SUSPECTED_FRAUD"]).astype(int)

    # Delay severity buckets
    conditions = [
        df["Delivery Delay (Days)"] < 0,
        df["Delivery Delay (Days)"] == 0,
        df["Delivery Delay (Days)"] == 1,
        df["Delivery Delay (Days)"] == 2,
        df["Delivery Delay (Days)"] >= 3,
    ]
    labels = ["Early (<0d)", "On Time (0d)", "Minor (+1d)", "Moderate (+2d)", "Severe (3+d)"]
    df["Delay Severity"] = np.select(conditions, labels, default="Unknown")

    # Financial metrics
    df["Profit Margin %"] = np.where(
        df["Sales per customer"] > 0,
        (df["Benefit per order"] / df["Sales per customer"]) * 100.0,
        0.0,
    )
    df["Is_Profitable"] = (df["Benefit per order"] > 0).astype(int)
    df["Discount Amount Check"] = df["Sales"] - df["Sales per customer"]

    # Temporal features from order date
    od = df["order date (DateOrders)"]
    df["Order Year"] = od.dt.year
    df["Order Month"] = od.dt.month
    df["Order Month Name"] = od.dt.strftime("%b")
    df["Order Year-Month"] = od.dt.to_period("M").astype(str)
    df["Order Quarter"] = "Q" + od.dt.quarter.astype(str)
    df["Order Day"] = od.dt.day
    df["Order DayOfWeek"] = od.dt.day_name()
    df["Order DayOfWeek Num"] = od.dt.dayofweek
    df["Order Hour"] = od.dt.hour
    df["Is_Weekend"] = od.dt.dayofweek.isin([5, 6]).astype(int)

    # Shipping temporal features
    sd = df["shipping date (DateOrders)"]
    df["Shipping Hour"] = sd.dt.hour
    df["Shipping DayOfWeek"] = sd.dt.day_name()

    # Save cleaned & enriched dataset
    df.to_csv(DATA_CLEAN_PATH, index=False)
    print(f"Engineered features added. Final shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Saved enriched dataset to: {DATA_CLEAN_PATH}")
    return df


# ---------------------------------------------------------------------------
# 4. Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> dict:
    print("\n" + "=" * 72)
    print("STAGE 4: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 72)

    active = df[df["Is_Canceled_Or_Fraud"] == 0].copy()

    # Verify relationship between Is_Delayed and Late_delivery_risk
    late_risk_total = int(df["Late_delivery_risk"].sum())
    late_risk_pct = float(df["Late_delivery_risk"].mean() * 100)
    active_late_pct = float(active["Late_delivery_risk"].mean() * 100)
    actual_delay_pct = float(df["Is_Delayed"].mean() * 100)
    active_actual_delay_pct = float(active["Is_Delayed"].mean() * 100)
    avg_delay_all = float(df["Delivery Delay (Days)"].mean())
    avg_delay_late_only = float(df.loc[df["Late_delivery_risk"] == 1, "Delivery Delay (Days)"].mean())

    # Figure 1: Delivery Status, Late Risk & Order Status
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ds_counts = df["Delivery Status"].value_counts()
    ds_colors = [
        PALETTE["coral"] if "Late" in s else PALETTE["sage"] if "Advance" in s else PALETTE["steel"] if "time" in s else PALETTE["slate"]
        for s in ds_counts.index
    ]
    bars = axes[0].bar(ds_counts.index, ds_counts.values, color=ds_colors, edgecolor="white", linewidth=0.8)
    axes[0].set_title("Delivery Status Distribution")
    axes[0].set_ylabel("Number of Order Line Items")
    axes[0].tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, ds_counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 1500, f"{val:,}\n({val/len(df)*100:.1f}%)",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, ds_counts.max() * 1.18)

    risk_counts = df["Late_delivery_risk"].value_counts().sort_index()
    wedges, texts, autotexts = axes[1].pie(
        risk_counts.values,
        labels=["On Time / Early /\nCanceled (0)", "Late Delivery\nRisk (1)"],
        autopct=lambda p: f"{p:.1f}%\n({int(round(p*len(df)/100)):,})",
        pctdistance=0.73,
        colors=[PALETTE["teal"], PALETTE["coral"]],
        startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 2, "width": 0.55},
        textprops={"fontsize": 9},
    )
    for at in autotexts:
        at.set_fontweight("bold")
        at.set_color("white")
    axes[1].set_title("Overall Late Delivery Risk Share")

    os_counts = df["Order Status"].value_counts().sort_values(ascending=True)
    os_colors = [PALETTE["coral"] if s in ("CANCELED", "SUSPECTED_FRAUD") else PALETTE["navy"] for s in os_counts.index]
    axes[2].barh(os_counts.index, os_counts.values, color=os_colors)
    axes[2].set_title("Order Status Breakdown")
    axes[2].set_xlabel("Order Line Items")
    for i, val in enumerate(os_counts.values):
        axes[2].text(val + 700, i, f"{val:,}", va="center", fontsize=8.2)
    axes[2].set_xlim(0, os_counts.max() * 1.18)

    fig.suptitle("DataCo Supply Chain: Delivery Performance & Order Status Overview (n = 180,519)",
                 fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig("01_delivery_status_and_risk.png")

    # Figure 2: Categorical Distributions
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    cat_specs = [
        ("Market", "Orders by Market"),
        ("Shipping Mode", "Orders by Shipping Mode"),
        ("Customer Segment", "Orders by Customer Segment"),
        ("Type", "Orders by Payment Type"),
    ]
    for ax, (col, title) in zip(axes.flat, cat_specs):
        ct = df.groupby(col).agg(
            total=("Order Item Id", "count"),
            late_rate=("Late_delivery_risk", "mean"),
        ).sort_values("total", ascending=False)
        x = np.arange(len(ct))
        bars = ax.bar(x, ct["total"], color=PALETTE["steel"], alpha=0.88, label="Order Volume")
        ax.set_xticks(x)
        ax.set_xticklabels(ct.index, rotation=15, ha="right")
        ax.set_ylabel("Order Line Items")
        ax.set_title(title)
        ax2 = ax.twinx()
        ax2.plot(x, ct["late_rate"] * 100, color=PALETTE["coral"], marker="o", linewidth=2.2, markersize=7, label="Late Risk %")
        ax2.set_ylabel("Late Delivery Risk (%)", color=PALETTE["coral"])
        ax2.tick_params(axis="y", labelcolor=PALETTE["coral"])
        ax2.set_ylim(0, 110)
        for xi, lr in zip(x, ct["late_rate"] * 100):
            ax2.text(xi, lr + 3.5, f"{lr:.1f}%", ha="center", va="bottom", fontsize=8.5, color=PALETTE["coral"], fontweight="bold")
        ax.grid(axis="x", visible=False)
        ax2.grid(False)

    fig.suptitle("Categorical Volume Distributions & Associated Late Delivery Risk (%)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig("02_categorical_distributions.png")

    eda_stats = {
        "total_rows": int(len(df)),
        "active_rows_excl_canceled_fraud": int(len(active)),
        "canceled_or_fraud_rows": int(df["Is_Canceled_Or_Fraud"].sum()),
        "canceled_rows": int((df["Order Status"] == "CANCELED").sum()),
        "suspected_fraud_rows": int((df["Order Status"] == "SUSPECTED_FRAUD").sum()),
        "late_delivery_risk_count": late_risk_total,
        "late_delivery_risk_pct_all": round(late_risk_pct, 2),
        "late_delivery_risk_pct_active": round(active_late_pct, 2),
        "delay_days_gt0_pct_all": round(actual_delay_pct, 2),
        "delay_days_gt0_pct_active": round(active_actual_delay_pct, 2),
        "avg_delay_days_all": round(avg_delay_all, 3),
        "avg_delay_days_late_only": round(avg_delay_late_only, 3),
        "avg_processing_days": round(float(df["Order Processing Time (Days)"].mean()), 3),
        "delivery_status_counts": {k: int(v) for k, v in df["Delivery Status"].value_counts().items()},
        "delay_severity_counts": {k: int(v) for k, v in df["Delay Severity"].value_counts().items()},
        "order_status_counts": {k: int(v) for k, v in df["Order Status"].value_counts().items()},
    }
    print(f"Overall Late_delivery_risk: {late_risk_total:,} / {len(df):,} ({late_risk_pct:.2f}%)")
    print(f"Active orders Late_delivery_risk (excl. canceled/fraud): {active_late_pct:.2f}%")
    print(f"Average delay (all orders): {avg_delay_all:.3f} days | (late orders only): {avg_delay_late_only:.3f} days")
    return eda_stats


# ---------------------------------------------------------------------------
# 5. Profitability & Financial Impact Analysis
# ---------------------------------------------------------------------------
def run_profitability_analysis(df: pd.DataFrame) -> dict:
    print("\n" + "=" * 72)
    print("STAGE 5: PROFITABILITY & FINANCIAL IMPACT ANALYSIS")
    print("=" * 72)

    total_sales_gross = float(df["Sales"].sum())
    total_sales_net = float(df["Sales per customer"].sum())
    total_discount = float(df["Order Item Discount"].sum())
    total_profit = float(df["Benefit per order"].sum())
    overall_margin = total_profit / total_sales_net * 100.0

    loss_orders = df[df["Benefit per order"] < 0]
    loss_count = int(len(loss_orders))
    loss_amount = float(loss_orders["Benefit per order"].sum())

    # Compare Late vs Non-Late (active orders only for fair operational comparison)
    active = df[df["Is_Canceled_Or_Fraud"] == 0]
    fin_by_risk = active.groupby("Late_delivery_risk").agg(
        orders=("Order Item Id", "count"),
        sales=("Sales per customer", "sum"),
        profit=("Benefit per order", "sum"),
        avg_profit=("Benefit per order", "mean"),
        avg_margin=("Profit Margin %", "mean"),
        avg_discount_rate=("Order Item Discount Rate", "mean"),
    )

    # Top categories by sales & profit
    cat_fin = df.groupby("Category Name").agg(
        orders=("Order Item Id", "count"),
        sales=("Sales per customer", "sum"),
        profit=("Benefit per order", "sum"),
        late_rate=("Late_delivery_risk", "mean"),
        avg_margin=("Profit Margin %", "mean"),
    ).sort_values("sales", ascending=False)

    # Department financials
    dept_fin = df.groupby("Department Name").agg(
        orders=("Order Item Id", "count"),
        sales=("Sales per customer", "sum"),
        profit=("Benefit per order", "sum"),
        late_rate=("Late_delivery_risk", "mean"),
    ).sort_values("sales", ascending=False)

    # Market financials
    mkt_fin = df.groupby("Market").agg(
        orders=("Order Item Id", "count"),
        sales=("Sales per customer", "sum"),
        profit=("Benefit per order", "sum"),
        late_rate=("Late_delivery_risk", "mean"),
    ).sort_values("sales", ascending=False)

    # Figure 3: Profitability & Financial Impact
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    top10_cat = cat_fin.head(10).sort_values("sales", ascending=True)
    y = np.arange(len(top10_cat))
    axes[0, 0].barh(y + 0.18, top10_cat["sales"] / 1e6, height=0.35, color=PALETTE["navy"], label="Net Sales ($M)")
    axes[0, 0].barh(y - 0.18, top10_cat["profit"] / 1e6, height=0.35, color=PALETTE["teal"], label="Total Profit ($M)")
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels(top10_cat.index)
    axes[0, 0].set_xlabel("USD (Millions)")
    axes[0, 0].set_title("Top 10 Categories: Net Sales vs. Profit")
    axes[0, 0].legend(loc="lower right")

    mkt_sorted = mkt_fin.sort_values("sales", ascending=True)
    y2 = np.arange(len(mkt_sorted))
    axes[0, 1].barh(y2 + 0.18, mkt_sorted["sales"] / 1e6, height=0.35, color=PALETTE["steel"], label="Net Sales ($M)")
    axes[0, 1].barh(y2 - 0.18, mkt_sorted["profit"] / 1e6, height=0.35, color=PALETTE["sage"], label="Total Profit ($M)")
    axes[0, 1].set_yticks(y2)
    axes[0, 1].set_yticklabels(mkt_sorted.index)
    axes[0, 1].set_xlabel("USD (Millions)")
    axes[0, 1].set_title("Market Performance: Net Sales vs. Profit")
    axes[0, 1].legend(loc="lower right")

    # Profit distribution clipped for readability
    clipped_profit = df["Benefit per order"].clip(-250, 250)
    axes[1, 0].hist(clipped_profit[clipped_profit >= 0], bins=45, color=PALETTE["teal"], alpha=0.8, label="Profitable Orders")
    axes[1, 0].hist(clipped_profit[clipped_profit < 0], bins=35, color=PALETTE["coral"], alpha=0.85, label="Loss-Making Orders")
    axes[1, 0].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1, 0].set_title("Benefit per Order Distribution (Clipped ±$250)")
    axes[1, 0].set_xlabel("Benefit / Profit per Order ($)")
    axes[1, 0].set_ylabel("Order Line Items")
    axes[1, 0].legend()
    axes[1, 0].text(0.03, 0.85, f"Loss-making orders: {loss_count:,}\n({loss_count/len(df)*100:.1f}% of all lines)\nTotal losses: ${loss_amount/1e6:.2f}M",
                    transform=axes[1, 0].transAxes, fontsize=8.8, bbox=dict(boxstyle="round", facecolor="#FFF5F3", edgecolor=PALETTE["coral"]))

    # Sales & Profit at risk (Late vs On-Time)
    labels_risk = ["On-Time / Early\n(Active Orders)", "Late Delivery\n(Active Orders)"]
    sales_risk = [fin_by_risk.loc[0, "sales"] / 1e6, fin_by_risk.loc[1, "sales"] / 1e6]
    profit_risk = [fin_by_risk.loc[0, "profit"] / 1e6, fin_by_risk.loc[1, "profit"] / 1e6]
    xr = np.arange(2)
    b1 = axes[1, 1].bar(xr - 0.18, sales_risk, width=0.35, color=PALETTE["navy"], label="Net Sales ($M)")
    b2 = axes[1, 1].bar(xr + 0.18, profit_risk, width=0.35, color=PALETTE["amber"], label="Total Profit ($M)")
    axes[1, 1].set_xticks(xr)
    axes[1, 1].set_xticklabels(labels_risk)
    axes[1, 1].set_ylabel("USD (Millions)")
    axes[1, 1].set_title("Revenue & Profit Exposure to Late Deliveries")
    axes[1, 1].legend()
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[1, 1].text(b.get_x() + b.get_width()/2, h + 0.35, f"${h:.2f}M", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1, 1].set_ylim(0, max(sales_risk) * 1.18)

    fig.suptitle("Financial Performance & Revenue Exposure to Shipping Delays",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig("03_profitability_and_sales.png")

    prof_stats = {
        "total_sales_gross": round(total_sales_gross, 2),
        "total_sales_net": round(total_sales_net, 2),
        "total_discount": round(total_discount, 2),
        "total_profit": round(total_profit, 2),
        "overall_profit_margin_pct": round(overall_margin, 2),
        "avg_order_profit": round(float(df["Benefit per order"].mean()), 2),
        "loss_making_orders": loss_count,
        "loss_making_pct": round(loss_count / len(df) * 100, 2),
        "total_loss_amount": round(loss_amount, 2),
        "late_orders_net_sales": round(float(fin_by_risk.loc[1, "sales"]), 2),
        "late_orders_profit": round(float(fin_by_risk.loc[1, "profit"]), 2),
        "late_orders_avg_profit": round(float(fin_by_risk.loc[1, "avg_profit"]), 2),
        "ontime_orders_avg_profit": round(float(fin_by_risk.loc[0, "avg_profit"]), 2),
        "top_5_categories_by_sales": {
            k: {"sales": round(float(r["sales"]), 2), "profit": round(float(r["profit"]), 2), "late_rate_pct": round(float(r["late_rate"]*100), 2)}
            for k, r in cat_fin.head(5).iterrows()
        },
        "market_summary": {
            k: {"orders": int(r["orders"]), "sales": round(float(r["sales"]), 2), "profit": round(float(r["profit"]), 2), "late_rate_pct": round(float(r["late_rate"]*100), 2)}
            for k, r in mkt_fin.iterrows()
        },
        "department_summary": {
            k: {"orders": int(r["orders"]), "sales": round(float(r["sales"]), 2), "profit": round(float(r["profit"]), 2), "late_rate_pct": round(float(r["late_rate"]*100), 2)}
            for k, r in dept_fin.iterrows()
        },
    }
    print(f"Total Gross Sales: ${total_sales_gross:,.2f} | Net Sales: ${total_sales_net:,.2f}")
    print(f"Total Profit: ${total_profit:,.2f} ({overall_margin:.2f}% net margin)")
    print(f"Loss-making order lines: {loss_count:,} ({loss_count/len(df)*100:.2f}%) totaling ${loss_amount:,.2f}")
    print(f"Net Sales tied up in LATE deliveries: ${fin_by_risk.loc[1, 'sales']:,.2f}")
    return prof_stats


# ---------------------------------------------------------------------------
# 6. Operational Bottleneck Detection
# ---------------------------------------------------------------------------
def run_bottleneck_detection(df: pd.DataFrame) -> dict:
    print("\n" + "=" * 72)
    print("STAGE 6: OPERATIONAL BOTTLENECK DETECTION")
    print("=" * 72)

    active = df[df["Is_Canceled_Or_Fraud"] == 0].copy()

    # Shipping Mode analysis
    mode_order = ["Same Day", "First Class", "Second Class", "Standard Class"]
    ship_mode_stats = active.groupby("Shipping Mode").agg(
        orders=("Order Item Id", "count"),
        scheduled_days=("Days for shipment (scheduled)", "mean"),
        real_days=("Days for shipping (real)", "mean"),
        avg_delay=("Delivery Delay (Days)", "mean"),
        late_rate=("Late_delivery_risk", "mean"),
        sales=("Sales per customer", "sum"),
        profit=("Benefit per order", "sum"),
    ).reindex(mode_order)

    # Figure 4: Shipping Mode Bottlenecks
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    xm = np.arange(len(mode_order))
    axes[0].bar(xm - 0.18, ship_mode_stats["scheduled_days"], width=0.35, color=PALETTE["teal"], label="Scheduled Days")
    axes[0].bar(xm + 0.18, ship_mode_stats["real_days"], width=0.35, color=PALETTE["coral"], label="Actual Shipping Days")
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(mode_order, rotation=15)
    axes[0].set_ylabel("Average Days")
    axes[0].set_title("Scheduled vs. Actual Shipping Days")
    axes[0].legend()
    for xi, (s, r) in enumerate(zip(ship_mode_stats["scheduled_days"], ship_mode_stats["real_days"])):
        axes[0].text(xi - 0.18, s + 0.08, f"{s:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        axes[0].text(xi + 0.18, r + 0.08, f"{r:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, ship_mode_stats["real_days"].max() * 1.25)

    bar_colors = [PALETTE["coral"] if v > 0.6 else PALETTE["amber"] if v > 0.45 else PALETTE["teal"] for v in ship_mode_stats["late_rate"]]
    bars = axes[1].bar(xm, ship_mode_stats["late_rate"] * 100, color=bar_colors)
    axes[1].axhline(active["Late_delivery_risk"].mean() * 100, color=PALETTE["navy"], linestyle="--", linewidth=1.3,
                    label=f"Active Avg ({active['Late_delivery_risk'].mean()*100:.1f}%)")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(mode_order, rotation=15)
    axes[1].set_ylabel("Late Delivery Rate (%)")
    axes[1].set_title("Late Rate by Shipping Mode (Active Orders)")
    axes[1].set_ylim(0, 115)
    axes[1].legend(loc="upper right")
    for b, val in zip(bars, ship_mode_stats["late_rate"] * 100):
        axes[1].text(b.get_x() + b.get_width()/2, val + 2, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    # Stacked delay severity by Shipping Mode
    sev_cols = ["Early (<0d)", "On Time (0d)", "Minor (+1d)", "Moderate (+2d)", "Severe (3+d)"]
    sev_ct = pd.crosstab(active["Shipping Mode"], active["Delay Severity"], normalize="index").reindex(index=mode_order, columns=sev_cols, fill_value=0) * 100
    sev_colors = [PALETTE["sage"], PALETTE["teal"], PALETTE["amber"], "#E67E22", PALETTE["coral"]]
    sev_ct.plot(kind="bar", stacked=True, ax=axes[2], color=sev_colors, edgecolor="white", linewidth=0.5)
    axes[2].set_title("Delay Severity Composition by Mode")
    axes[2].set_ylabel("Share of Active Orders (%)")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=15)
    axes[2].legend(title="Severity", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)

    fig.suptitle("Shipping Mode Bottleneck Analysis (Active Orders, Excl. Canceled & Fraud)",
                 fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig("04_shipping_mode_bottlenecks.png")

    # Regional & Country bottlenecks
    reg_stats = active.groupby("Order Region").agg(
        orders=("Order Item Id", "count"),
        late_rate=("Late_delivery_risk", "mean"),
        avg_delay=("Delivery Delay (Days)", "mean"),
        sales=("Sales per customer", "sum"),
        profit=("Benefit per order", "sum"),
    ).sort_values("late_rate", ascending=False)

    country_stats = active.groupby("Order Country").agg(
        orders=("Order Item Id", "count"),
        late_rate=("Late_delivery_risk", "mean"),
        avg_delay=("Delivery Delay (Days)", "mean"),
        sales=("Sales per customer", "sum"),
    )
    country_filtered = country_stats[country_stats["orders"] >= 200].sort_values("late_rate", ascending=False)

    # Heatmap Market x Shipping Mode
    mkt_mode_hm = active.pivot_table(
        index="Market", columns="Shipping Mode", values="Late_delivery_risk", aggfunc="mean"
    ).reindex(columns=mode_order) * 100

    # Figure 5: Regional Bottlenecks
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2))

    top12_reg = reg_stats.head(12).sort_values("late_rate", ascending=True)
    axes[0].barh(top12_reg.index, top12_reg["late_rate"] * 100, color=PALETTE["coral"], alpha=0.88)
    axes[0].axvline(active["Late_delivery_risk"].mean() * 100, color=PALETTE["navy"], linestyle="--", linewidth=1.2)
    axes[0].set_title("Top 12 Highest-Risk Order Regions")
    axes[0].set_xlabel("Late Delivery Rate (%)")
    axes[0].set_xlim(0, 72)
    for i, (lr, cnt) in enumerate(zip(top12_reg["late_rate"] * 100, top12_reg["orders"])):
        axes[0].text(lr + 0.6, i, f"{lr:.1f}% (n={cnt:,})", va="center", fontsize=7.8)

    top12_ctry = country_filtered.head(12).sort_values("late_rate", ascending=True)
    axes[1].barh(top12_ctry.index, top12_ctry["late_rate"] * 100, color=PALETTE["amber"], alpha=0.92)
    axes[1].axvline(active["Late_delivery_risk"].mean() * 100, color=PALETTE["navy"], linestyle="--", linewidth=1.2)
    axes[1].set_title("Top 12 Delayed Countries (n ≥ 200 orders)")
    axes[1].set_xlabel("Late Delivery Rate (%)")
    axes[1].set_xlim(0, 78)
    for i, (lr, cnt) in enumerate(zip(top12_ctry["late_rate"] * 100, top12_ctry["orders"])):
        axes[1].text(lr + 0.6, i, f"{lr:.1f}% (n={cnt:,})", va="center", fontsize=7.8)

    sns.heatmap(mkt_mode_hm, annot=True, fmt=".1f", cmap="YlOrRd", vmin=30, vmax=100,
                cbar_kws={"label": "Late Rate (%)"}, ax=axes[2], linewidths=0.5)
    axes[2].set_title("Late Delivery Rate (%): Market × Mode")
    axes[2].set_ylabel("")
    axes[2].set_xlabel("")

    fig.suptitle("Geographic & Corridor Bottleneck Analysis (Active Orders)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig("05_regional_bottlenecks.png")

    # Category & Product risk (min volume filter)
    cat_risk = active.groupby("Category Name").agg(
        orders=("Order Item Id", "count"),
        late_rate=("Late_delivery_risk", "mean"),
        avg_delay=("Delivery Delay (Days)", "mean"),
        sales=("Sales per customer", "sum"),
        profit=("Benefit per order", "sum"),
    )
    cat_risk_filt = cat_risk[cat_risk["orders"] >= 200].sort_values("late_rate", ascending=False)

    prod_risk = active.groupby("Product Name").agg(
        orders=("Order Item Id", "count"),
        late_rate=("Late_delivery_risk", "mean"),
        avg_delay=("Delivery Delay (Days)", "mean"),
        sales=("Sales per customer", "sum"),
    )
    prod_risk_filt = prod_risk[prod_risk["orders"] >= 200].sort_values("late_rate", ascending=False)

    # Figure 6: Category & Product Risk
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))

    top15_cat = cat_risk_filt.head(15).sort_values("late_rate", ascending=True)
    axes[0].barh(top15_cat.index, top15_cat["late_rate"] * 100, color=PALETTE["steel"])
    axes[0].axvline(active["Late_delivery_risk"].mean() * 100, color=PALETTE["coral"], linestyle="--", linewidth=1.3)
    axes[0].set_title("Top 15 Categories by Late Rate (n ≥ 200)")
    axes[0].set_xlabel("Late Delivery Rate (%)")
    axes[0].set_xlim(0, 76)
    for i, lr in enumerate(top15_cat["late_rate"] * 100):
        axes[0].text(lr + 0.6, i, f"{lr:.1f}%", va="center", fontsize=8)

    top15_prod = prod_risk_filt.head(15).sort_values("late_rate", ascending=True)
    short_names = [n[:38] + "…" if len(n) > 39 else n for n in top15_prod.index]
    axes[1].barh(short_names, top15_prod["late_rate"] * 100, color=PALETTE["coral"], alpha=0.88)
    axes[1].axvline(active["Late_delivery_risk"].mean() * 100, color=PALETTE["navy"], linestyle="--", linewidth=1.3)
    axes[1].set_title("Top 15 Products by Late Rate (n ≥ 200)")
    axes[1].set_xlabel("Late Delivery Rate (%)")
    axes[1].set_xlim(0, 80)
    for i, lr in enumerate(top15_prod["late_rate"] * 100):
        axes[1].text(lr + 0.6, i, f"{lr:.1f}%", va="center", fontsize=8)

    fig.suptitle("Product & Category Late-Delivery Risk Ranking (Active Orders)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig("06_category_and_product_risk.png")

    bottlenecks = {
        "shipping_mode": {
            k: {
                "orders": int(r["orders"]),
                "scheduled_days": round(float(r["scheduled_days"]), 2),
                "real_days": round(float(r["real_days"]), 2),
                "avg_delay": round(float(r["avg_delay"]), 2),
                "late_rate_pct": round(float(r["late_rate"] * 100), 2),
                "sales": round(float(r["sales"]), 2),
                "profit": round(float(r["profit"]), 2),
            }
            for k, r in ship_mode_stats.iterrows()
        },
        "top_5_regions": {
            k: {"orders": int(r["orders"]), "late_rate_pct": round(float(r["late_rate"] * 100), 2), "avg_delay": round(float(r["avg_delay"]), 2)}
            for k, r in reg_stats.head(5).iterrows()
        },
        "bottom_5_regions": {
            k: {"orders": int(r["orders"]), "late_rate_pct": round(float(r["late_rate"] * 100), 2), "avg_delay": round(float(r["avg_delay"]), 2)}
            for k, r in reg_stats.tail(5).iterrows()
        },
        "top_5_countries_min200": {
            k: {"orders": int(r["orders"]), "late_rate_pct": round(float(r["late_rate"] * 100), 2), "avg_delay": round(float(r["avg_delay"]), 2)}
            for k, r in country_filtered.head(5).iterrows()
        },
        "top_5_categories_min200": {
            k: {"orders": int(r["orders"]), "late_rate_pct": round(float(r["late_rate"] * 100), 2)}
            for k, r in cat_risk_filt.head(5).iterrows()
        },
        "top_5_products_min200": {
            k: {"orders": int(r["orders"]), "late_rate_pct": round(float(r["late_rate"] * 100), 2)}
            for k, r in prod_risk_filt.head(5).iterrows()
        },
    }
    print("Top Shipping Mode Late Rates (Active Orders):")
    for m, v in bottlenecks["shipping_mode"].items():
        print(f"  - {m:15s}: {v['late_rate_pct']:5.2f}% late | avg delay = {v['avg_delay']:+.2f}d | sched={v['scheduled_days']:.2f}d vs real={v['real_days']:.2f}d")
    print("Top 3 Delayed Regions:", list(bottlenecks["top_5_regions"].items())[:3])
    return bottlenecks


# ---------------------------------------------------------------------------
# 7. Root Cause Analysis
# ---------------------------------------------------------------------------
def run_root_cause_analysis(df: pd.DataFrame) -> dict:
    print("\n" + "=" * 72)
    print("STAGE 7: ROOT CAUSE ANALYSIS")
    print("=" * 72)

    active = df[df["Is_Canceled_Or_Fraud"] == 0].copy()

    # Numerical correlation heatmap
    num_cols = [
        "Late_delivery_risk",
        "Delivery Delay (Days)",
        "Days for shipping (real)",
        "Days for shipment (scheduled)",
        "Order Processing Time (Days)",
        "Benefit per order",
        "Sales per customer",
        "Order Item Quantity",
        "Order Item Discount Rate",
        "Profit Margin %",
        "Order Hour",
        "Order Month",
    ]
    corr = active[num_cols].corr()

    # Chi-square association tests for categorical drivers vs Late_delivery_risk
    cat_drivers = ["Shipping Mode", "Market", "Order Region", "Customer Segment", "Type", "Department Name"]
    chi2_results = {}
    for col in cat_drivers:
        ct = pd.crosstab(active[col], active["Late_delivery_risk"])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        # Cramér's V effect size
        n = ct.sum().sum()
        min_dim = min(ct.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0.0
        chi2_results[col] = {
            "chi2": round(float(chi2), 2),
            "p_value": float(f"{p_val:.3e}"),
            "cramers_v": round(float(cramers_v), 4),
        }
        print(f"  Chi-square [{col:16s}]: chi2={chi2:10.1f}, p={p_val:.2e}, Cramér's V={cramers_v:.4f}")

    # Discount bucket vs late rate
    active["Discount Bucket"] = pd.cut(
        active["Order Item Discount Rate"] * 100,
        bins=[-0.1, 0, 5, 10, 15, 20, 30],
        labels=["0%", "1-5%", "6-10%", "11-15%", "16-20%", "21%+"],
    )
    disc_late = active.groupby("Discount Bucket", observed=False).agg(
        orders=("Order Item Id", "count"),
        late_rate=("Late_delivery_risk", "mean"),
        avg_profit=("Benefit per order", "mean"),
    )

    # Scheduled days vs actual days matrix
    sched_real_ct = pd.crosstab(active["Days for shipment (scheduled)"], active["Days for shipping (real)"], normalize="index") * 100

    # Figure 7: Root Cause Analysis
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11))

    short_labels = [
        "Late Risk", "Delay (d)", "Real Ship (d)", "Sched Ship (d)",
        "Proc Time (d)", "Benefit", "Net Sales", "Qty", "Disc Rate", "Margin %", "Hour", "Month"
    ]
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                xticklabels=short_labels, yticklabels=short_labels, ax=axes[0, 0], annot_kws={"size": 7.5})
    axes[0, 0].set_title("Correlation Matrix (Active Orders)")

    # Cramér's V ranking
    cv_s = pd.Series({k: v["cramers_v"] for k, v in chi2_results.items()}).sort_values(ascending=True)
    cv_colors = [PALETTE["coral"] if v > 0.2 else PALETTE["amber"] if v > 0.03 else PALETTE["steel"] for v in cv_s.values]
    axes[0, 1].barh(cv_s.index, cv_s.values, color=cv_colors)
    axes[0, 1].set_title("Categorical Driver Strength vs. Late Risk (Cramér's V)")
    axes[0, 1].set_xlabel("Cramér's V Effect Size")
    axes[0, 1].set_xlim(0, max(cv_s.values) * 1.22)
    for i, val in enumerate(cv_s.values):
        axes[0, 1].text(val + 0.008, i, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")

    # Actual vs Scheduled shipping matrix (THE core operational root cause!)
    sns.heatmap(sched_real_ct, annot=True, fmt=".1f", cmap="YlOrRd", ax=axes[1, 0],
                cbar_kws={"label": "% of Orders"}, linewidths=0.5)
    axes[1, 0].set_title("Actual vs. Scheduled Shipping Days (% Row Share)")
    axes[1, 0].set_xlabel("Actual Days for Shipping (Real)")
    axes[1, 0].set_ylabel("Scheduled Days for Shipment")

    # Discount rate vs Late Risk & Avg Profit
    xd = np.arange(len(disc_late))
    axes[1, 1].bar(xd, disc_late["avg_profit"], color=PALETTE["teal"], alpha=0.82, label="Avg Profit ($)")
    axes[1, 1].set_xticks(xd)
    axes[1, 1].set_xticklabels(disc_late.index)
    axes[1, 1].set_ylabel("Avg Profit per Order ($)", color=PALETTE["teal"])
    axes[1, 1].set_xlabel("Order Item Discount Rate Bucket")
    axes[1, 1].set_title("Discount Rate vs. Average Profit & Late Risk")
    ax_twin = axes[1, 1].twinx()
    ax_twin.plot(xd, disc_late["late_rate"] * 100, color=PALETTE["coral"], marker="o", linewidth=2.2, label="Late Rate (%)")
    ax_twin.set_ylabel("Late Delivery Rate (%)", color=PALETTE["coral"])
    ax_twin.set_ylim(45, 70)
    ax_twin.grid(False)
    for xi, lr in zip(xd, disc_late["late_rate"] * 100):
        ax_twin.text(xi, lr + 1.4, f"{lr:.1f}%", ha="center", va="bottom", fontsize=8.3, color=PALETTE["coral"], fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))

    fig.suptitle("Root Cause Analysis: Operational & Statistical Drivers of Late Deliveries",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig("07_root_cause_analysis.png")

    # Exact breakdown of First Class & Second Class real shipping days
    fc_dist = active[active["Shipping Mode"] == "First Class"]["Days for shipping (real)"].value_counts(normalize=True).sort_index()
    sc_dist = active[active["Shipping Mode"] == "Second Class"]["Days for shipping (real)"].value_counts(normalize=True).sort_index()
    sd_dist = active[active["Shipping Mode"] == "Same Day"]["Days for shipping (real)"].value_counts(normalize=True).sort_index()

    # Exact Same Day hourly cutoff check
    sd_active = active[active["Shipping Mode"] == "Same Day"]
    sd_before_noon_late = float(sd_active[sd_active["Order Hour"] < 12]["Late_delivery_risk"].mean() * 100)
    sd_after_noon_late = float(sd_active[sd_active["Order Hour"] >= 12]["Late_delivery_risk"].mean() * 100)

    root_causes = {
        "chi2_cramers_v": chi2_results,
        "corr_with_late_risk": {
            k: round(float(v), 4)
            for k, v in corr["Late_delivery_risk"].drop("Late_delivery_risk").sort_values(key=abs, ascending=False).items()
        },
        "first_class_real_days_pct": {str(int(k)): round(float(v * 100), 2) for k, v in fc_dist.items()},
        "second_class_real_days_pct": {str(int(k)): round(float(v * 100), 2) for k, v in sc_dist.items()},
        "same_day_real_days_pct": {str(int(k)): round(float(v * 100), 2) for k, v in sd_dist.items()},
        "same_day_cutoff_check": {
            "orders_00_to_11_late_pct": round(sd_before_noon_late, 2),
            "orders_12_to_23_late_pct": round(sd_after_noon_late, 2),
        },
        "discount_bucket_avg_profit": {str(k): round(float(v), 2) for k, v in disc_late["avg_profit"].items()},
        "discount_bucket_late_rate_pct": {str(k): round(float(v * 100), 2) for k, v in disc_late["late_rate"].items()},
    }
    print("First Class actual shipping days distribution (%):", root_causes["first_class_real_days_pct"])
    print(f"Same Day 12:00 PM cutoff: 00-11h = {sd_before_noon_late:.2f}% late | 12-23h = {sd_after_noon_late:.2f}% late")
    return root_causes


# ---------------------------------------------------------------------------
# 8. Time Series & Temporal Trend Analysis
# ---------------------------------------------------------------------------
def run_time_series_analysis(df: pd.DataFrame) -> dict:
    print("\n" + "=" * 72)
    print("STAGE 8: TIME SERIES & TEMPORAL TREND ANALYSIS")
    print("=" * 72)

    active = df[df["Is_Canceled_Or_Fraud"] == 0].copy()

    monthly = active.groupby("Order Year-Month").agg(
        orders=("Order Item Id", "count"),
        late_rate=("Late_delivery_risk", "mean"),
        avg_delay=("Delivery Delay (Days)", "mean"),
        sales=("Sales per customer", "sum"),
    ).sort_index()

    yearly = active.groupby("Order Year").agg(
        orders=("Order Item Id", "count"),
        late_rate=("Late_delivery_risk", "mean"),
        avg_delay=("Delivery Delay (Days)", "mean"),
        sales=("Sales per customer", "sum"),
        profit=("Benefit per order", "sum"),
    )

    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_stats = active.groupby("Order DayOfWeek").agg(
        orders=("Order Item Id", "count"),
        late_rate=("Late_delivery_risk", "mean"),
        avg_delay=("Delivery Delay (Days)", "mean"),
    ).reindex(dow_order)

    hour_stats = active.groupby("Order Hour").agg(
        orders=("Order Item Id", "count"),
        late_rate=("Late_delivery_risk", "mean"),
        avg_delay=("Delivery Delay (Days)", "mean"),
    )

    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    # Month x DayOfWeek heatmap
    m_dow_hm = active.pivot_table(
        index="Order Month Name", columns="Order DayOfWeek", values="Late_delivery_risk", aggfunc="mean"
    ).reindex(index=month_order, columns=dow_order) * 100

    # Figure 8: Time Series Trends
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # Monthly trend
    x_m = np.arange(len(monthly))
    axes[0, 0].bar(x_m, monthly["orders"], color=PALETTE["steel"], alpha=0.45, label="Order Volume")
    axes[0, 0].set_ylabel("Order Line Items", color=PALETTE["steel"])
    axes[0, 0].set_xticks(x_m[::3])
    axes[0, 0].set_xticklabels(monthly.index[::3], rotation=35, ha="right")
    axes[0, 0].set_title("Monthly Order Volume & Late Delivery Rate (2015–Jan 2018)")
    ax_m2 = axes[0, 0].twinx()
    ax_m2.plot(x_m, monthly["late_rate"] * 100, color=PALETTE["coral"], marker="o", markersize=3.5, linewidth=2, label="Late Rate (%)")
    ax_m2.set_ylabel("Late Delivery Rate (%)", color=PALETTE["coral"])
    ax_m2.set_ylim(45, 70)
    ax_m2.grid(False)

    # Day of week pattern
    axes[0, 1].plot(dow_order, dow_stats["late_rate"] * 100, color=PALETTE["coral"], marker="o", linewidth=2.4, markersize=8)
    axes[0, 1].fill_between(dow_order, dow_stats["late_rate"] * 100, 50, color=PALETTE["coral"], alpha=0.12)
    axes[0, 1].set_title("Late Delivery Rate by Order Day of Week")
    axes[0, 1].set_ylabel("Late Delivery Rate (%)")
    axes[0, 1].set_ylim(54, 61)
    axes[0, 1].tick_params(axis="x", rotation=20)
    for i, val in enumerate(dow_stats["late_rate"] * 100):
        axes[0, 1].text(i, val + 0.3, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Hour of day pattern
    axes[1, 0].plot(hour_stats.index, hour_stats["late_rate"] * 100, color=PALETTE["navy"], marker="o", linewidth=2.2, markersize=5)
    axes[1, 0].axhline(active["Late_delivery_risk"].mean() * 100, color=PALETTE["coral"], linestyle="--", linewidth=1.2, label="Active Average")
    axes[1, 0].set_title("Late Delivery Rate by Order Hour of Day")
    axes[1, 0].set_xlabel("Order Hour (0–23)")
    axes[1, 0].set_ylabel("Late Delivery Rate (%)")
    axes[1, 0].set_xticks(range(0, 24, 2))
    axes[1, 0].set_ylim(53, 62)
    axes[1, 0].legend()

    # Heatmap Month x Day of Week
    sns.heatmap(m_dow_hm, annot=True, fmt=".1f", cmap="YlOrRd", ax=axes[1, 1],
                cbar_kws={"label": "Late Rate (%)"}, linewidths=0.4, annot_kws={"size": 7.5})
    axes[1, 1].set_title("Late Delivery Rate (%) Heatmap: Month × Day of Week")
    axes[1, 1].set_xlabel("")
    axes[1, 1].set_ylabel("")

    fig.suptitle("Temporal & Time-Series Patterns in Shipping Delays (Active Orders)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig("08_time_series_trends.png")

    ts_stats = {
        "yearly_summary": {
            str(int(k)): {
                "orders": int(r["orders"]),
                "late_rate_pct": round(float(r["late_rate"] * 100), 2),
                "avg_delay": round(float(r["avg_delay"]), 2),
                "sales": round(float(r["sales"]), 2),
                "profit": round(float(r["profit"]), 2),
            }
            for k, r in yearly.iterrows()
        },
        "peak_late_month": str(monthly["late_rate"].idxmax()),
        "peak_late_month_pct": round(float(monthly["late_rate"].max() * 100), 2),
        "lowest_late_month": str(monthly["late_rate"].idxmin()),
        "lowest_late_month_pct": round(float(monthly["late_rate"].min() * 100), 2),
        "peak_dow": str(dow_stats["late_rate"].idxmax()),
        "peak_dow_pct": round(float(dow_stats["late_rate"].max() * 100), 2),
        "lowest_dow": str(dow_stats["late_rate"].idxmin()),
        "lowest_dow_pct": round(float(dow_stats["late_rate"].min() * 100), 2),
        "peak_hour": int(hour_stats["late_rate"].idxmax()),
        "peak_hour_pct": round(float(hour_stats["late_rate"].max() * 100), 2),
        "lowest_hour": int(hour_stats["late_rate"].idxmin()),
        "lowest_hour_pct": round(float(hour_stats["late_rate"].min() * 100), 2),
        "note_2018": "2018 covers January only (partial year, 2,000+ lines).",
    }
    print(f"Peak late month: {ts_stats['peak_late_month']} ({ts_stats['peak_late_month_pct']:.2f}%) | Lowest: {ts_stats['lowest_late_month']} ({ts_stats['lowest_late_month_pct']:.2f}%)")
    print(f"Peak DOW: {ts_stats['peak_dow']} ({ts_stats['peak_dow_pct']:.2f}%) | Peak Hour: {ts_stats['peak_hour']}:00 ({ts_stats['peak_hour_pct']:.2f}%)")
    return ts_stats


# ---------------------------------------------------------------------------
# 9. Machine Learning: Predicting At-Risk Orders (Strict Leakage Prevention)
# ---------------------------------------------------------------------------
def run_ml_modeling(df: pd.DataFrame) -> dict:
    print("\n" + "=" * 72)
    print("STAGE 9: MACHINE LEARNING — PREDICTING AT-RISK ORDERS")
    print("=" * 72)

    # Filter to active (non-canceled, non-fraud) orders so model predicts
    # genuine shipping delay risk rather than fraud/cancellation artifacts.
    ml_df = df[df["Is_Canceled_Or_Fraud"] == 0].copy()

    # STRICT PRE-SHIPMENT FEATURES ONLY (ZERO TARGET LEAKAGE)
    # Excluded leaked columns: Delivery Status, Days for shipping (real),
    # shipping date (DateOrders), Order Processing Time, Delivery Delay (Days),
    # Delay Status, Is_Delayed, Delay Severity, Order Status.
    numeric_features = [
        "Days for shipment (scheduled)",
        "Product Price",
        "Order Item Quantity",
        "Order Item Discount Rate",
        "Sales",
        "Order Month",
        "Order DayOfWeek Num",
        "Order Hour",
        "Is_Weekend",
        "Latitude",
        "Longitude",
    ]
    categorical_features = [
        "Shipping Mode",
        "Type",
        "Market",
        "Order Region",
        "Customer Segment",
        "Department Name",
        "Category Name",
    ]

    X = ml_df[numeric_features + categorical_features]
    y = ml_df["Late_delivery_risk"].astype(int)
    groups = ml_df["Order Id"]

    # Order-level GroupShuffleSplit prevents multi-item Order Id leakage
    # (all line items within an Order Id share identical Late_delivery_risk).
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    print(f"Order-level GroupShuffleSplit | Train: {len(X_train):,} rows ({groups.iloc[train_idx].nunique():,} orders) | Test: {len(X_test):,} rows ({groups.iloc[test_idx].nunique():,} orders)")
    print(f"Train positive rate: {y_train.mean()*100:.2f}% | Test positive rate: {y_test.mean()*100:.2f}%")

    # Preprocessing pipelines
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, categorical_features),
    ])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=30, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=16, min_samples_leaf=10, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = []
    fitted_pipes = {}
    roc_data = {}
    pr_data = {}

    for name, clf in models.items():
        print(f"  Training {name}...")
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)

        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(auc, 4),
            "PR-AUC": round(ap, 4),
        })
        fitted_pipes[name] = pipe
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, auc)
        p_c, r_c, _ = precision_recall_curve(y_test, y_prob)
        pr_data[name] = (r_c, p_c, ap)
        print(f"    -> Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f} | ROC-AUC={auc:.4f}")

    comp_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    comp_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    best_name = comp_df.loc[0, "Model"]
    best_pipe = fitted_pipes[best_name]
    joblib.dump(best_pipe, OUTPUT_DIR / "best_late_delivery_model.joblib")
    print(f"\n  Best Model (by ROC-AUC): {best_name} | AUC = {comp_df.loc[0, 'ROC-AUC']:.4f}")

    # Baseline comparison: Simple Shipping-Mode rule only (for honest benchmarking!)
    mode_only_pipe = Pipeline([
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ("lr", LogisticRegression(max_iter=200)),
    ])
    mode_only_pipe.fit(X_train[["Shipping Mode"]], y_train)
    mode_prob = mode_only_pipe.predict_proba(X_test[["Shipping Mode"]])[:, 1]
    mode_pred = mode_only_pipe.predict(X_test[["Shipping Mode"]])
    mode_baseline = {
        "Accuracy": round(float(accuracy_score(y_test, mode_pred)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_test, mode_prob)), 4),
        "F1-Score": round(float(f1_score(y_test, mode_pred)), 4),
    }
    print(f"  Shipping-Mode-Only Baseline -> Acc={mode_baseline['Accuracy']:.4f} | ROC-AUC={mode_baseline['ROC-AUC']:.4f}")

    # Figure 9: Model Comparison & ROC/PR Curves
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # ROC Curves
    curve_colors = [PALETTE["coral"], PALETTE["navy"], PALETTE["teal"], PALETTE["amber"]]
    for (name, (fpr, tpr, auc)), c in zip(roc_data.items(), curve_colors):
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2.1, color=c)
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    axes[0].set_title("ROC Curves (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    # PR Curves
    for (name, (r_c, p_c, ap)), c in zip(pr_data.items(), curve_colors):
        axes[1].plot(r_c, p_c, label=f"{name} (AP = {ap:.3f})", linewidth=2.1, color=c)
    axes[1].axhline(y_test.mean(), linestyle="--", color="gray", linewidth=1, label=f"Baseline ({y_test.mean():.2f})")
    axes[1].set_title("Precision–Recall Curves (Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.2)

    # Grouped metric bar chart
    metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    m_df = comp_df.set_index("Model")[metrics_to_plot]
    m_df.plot(kind="bar", ax=axes[2], color=[PALETTE["navy"], PALETTE["steel"], PALETTE["teal"], PALETTE["amber"], PALETTE["coral"]], width=0.78)
    axes[2].set_title("Performance Metric Comparison")
    axes[2].set_ylabel("Score")
    axes[2].set_ylim(0.50, 0.90)
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].legend(fontsize=7.8, loc="lower right")

    fig.suptitle("Machine Learning Benchmark: Predicting Late Delivery Risk (Leakage-Free)",
                 fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig("09_ml_model_comparison.png")

    # Best model Confusion Matrix & Feature Importance
    best_pred = best_pipe.predict(X_test)
    best_prob = best_pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, best_pred)

    # Extract feature names and importances
    prep_fitted = best_pipe.named_steps["prep"]
    clf_fitted = best_pipe.named_steps["clf"]
    feature_names = numeric_features + list(
        prep_fitted.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_features)
    )
    if hasattr(clf_fitted, "feature_importances_"):
        importances = clf_fitted.feature_importances_
    else:
        importances = np.abs(clf_fitted.coef_[0])
    fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values("Importance", ascending=False)
    fi_df.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    # Aggregate importances back to raw feature group for business clarity
    def map_group(feat: str) -> str:
        for cf in categorical_features:
            if feat.startswith(cf + "_"):
                return cf
        return feat

    fi_grouped = fi_df.copy()
    fi_grouped["Group"] = fi_grouped["Feature"].map(map_group)
    fi_group_sum = fi_grouped.groupby("Group")["Importance"].sum().sort_values(ascending=False)

    # Figure 10: Confusion Matrix & Feature Importances
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

    cm_pct = cm / cm.sum() * 100
    annot_labels = np.array([[f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])
    sns.heatmap(cm, annot=annot_labels, fmt="", cmap="Blues", cbar=False,
                xticklabels=["Pred: On-Time (0)", "Pred: Late (1)"],
                yticklabels=["Actual: On-Time (0)", "Actual: Late (1)"],
                annot_kws={"fontsize": 12, "fontweight": "bold"}, ax=axes[0])
    axes[0].set_title(f"{best_name} — Confusion Matrix (Test Set)")

    top_fi = fi_df.head(15).sort_values("Importance", ascending=True)
    axes[1].barh(top_fi["Feature"], top_fi["Importance"], color=PALETTE["teal"])
    axes[1].set_title(f"{best_name} — Top 15 Predictive Features")
    axes[1].set_xlabel("Relative Feature Importance")

    fig.suptitle(f"Best Model Diagnostics & Feature Drivers ({best_name})",
                 fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig("10_ml_confusion_and_features.png")

    # Export scored sample predictions with risk tiers
    scored_sample = ml_df.loc[X_test.index, [
        "Order Id", "Order Item Id", "order date (DateOrders)", "Market",
        "Order Region", "Shipping Mode", "Category Name", "Sales per customer",
        "Benefit per order", "Late_delivery_risk"
    ]].copy()
    scored_sample["Predicted_Late_Prob"] = np.round(best_prob, 4)
    scored_sample["Predicted_Label"] = best_pred
    scored_sample["Risk_Tier"] = pd.cut(
        scored_sample["Predicted_Late_Prob"],
        bins=[-0.01, 0.35, 0.55, 0.75, 1.01],
        labels=["Low", "Medium", "High", "Critical"],
    )
    risk_tier_summary = scored_sample.groupby("Risk_Tier", observed=False).agg(
        count=("Order Item Id", "count"),
        actual_late_rate=("Late_delivery_risk", "mean"),
        sales_at_risk=("Sales per customer", "sum"),
    )
    scored_sample.head(500).to_csv(OUTPUT_DIR / "high_risk_orders_sample.csv", index=False)

    # Figure 11: Strategic Risk x Profitability Matrix (by Category, n>=200)
    cat_quad = ml_df.groupby("Category Name").agg(
        orders=("Order Item Id", "count"),
        sales=("Sales per customer", "sum"),
        profit=("Benefit per order", "sum"),
        late_rate=("Late_delivery_risk", "mean"),
        avg_margin=("Profit Margin %", "mean"),
    )
    cat_quad = cat_quad[cat_quad["orders"] >= 200].copy()
    cat_quad["late_rate_pct"] = cat_quad["late_rate"] * 100

    fig, ax = plt.subplots(figsize=(11, 6.8))
    scatter = ax.scatter(
        cat_quad["late_rate_pct"],
        cat_quad["profit"] / 1e3,
        s=np.clip(cat_quad["sales"] / 8000, 40, 1200),
        c=cat_quad["avg_margin"],
        cmap="RdYlGn",
        alpha=0.82,
        edgecolors=PALETTE["navy"],
        linewidth=0.8,
    )
    med_late = cat_quad["late_rate_pct"].median()
    med_prof = (cat_quad["profit"] / 1e3).median()
    ax.axvline(med_late, color="gray", linestyle="--", linewidth=1)
    ax.axhline(med_prof, color="gray", linestyle="--", linewidth=1)

    # Annotate top categories by sales or extreme risk with clean non-overlapping offsets
    label_offsets = {
        "Fishing": (8, -2),
        "Cleats": (8, 4),
        "Camping & Hiking": (8, 4),
        "Cardio Equipment": (8, 2),
        "Women's Apparel": (8, 0),
        "Water Sports": (-78, 8),
        "Indoor/Outdoor Games": (8, -10),
        "Cameras": (-4, 10),
        "Accessories": (-68, 6),
        "Pet Supplies": (-60, -14),
        "Lacrosse": (-24, 10),
    }
    to_label = set(cat_quad.nlargest(7, "sales").index) | set(cat_quad.nlargest(4, "late_rate_pct").index)
    for name in to_label:
        row = cat_quad.loc[name]
        ox, oy = label_offsets.get(name, (5, 5))
        ax.annotate(name, (row["late_rate_pct"], row["profit"] / 1e3),
                    xytext=(ox, oy), textcoords="offset points", fontsize=8.3, fontweight="bold")

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Avg Profit Margin (%)")
    ax.set_xlabel("Late Delivery Rate (%)")
    ax.set_ylabel("Total Profit ($ Thousands)")
    ax.set_title("Strategic Priority Matrix: Category Late-Delivery Risk vs. Profit Impact\n(Bubble Size = Net Sales | Active Orders, n ≥ 200)",
                 fontsize=13, fontweight="bold")
    ax.text(0.98, 0.96, "PRIORITY 1:\nHigh Profit, High Risk", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, fontweight="bold", color=PALETTE["coral"],
            bbox=dict(boxstyle="round", facecolor="#FFF5F3", edgecolor=PALETTE["coral"], alpha=0.9))
    ax.text(0.02, 0.96, "PROTECT:\nHigh Profit, Lower Risk", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, fontweight="bold", color=PALETTE["teal"],
            bbox=dict(boxstyle="round", facecolor="#F0FAF8", edgecolor=PALETTE["teal"], alpha=0.9))
    save_fig("11_risk_segment_matrix.png")

    ml_stats = {
        "split_method": "GroupShuffleSplit (grouped by Order Id, 80/20)",
        "unique_train_orders": int(groups.iloc[train_idx].nunique()),
        "unique_test_orders": int(groups.iloc[test_idx].nunique()),
        "best_model": best_name,
        "features_numeric": numeric_features,
        "features_categorical": categorical_features,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "model_comparison": results,
        "shipping_mode_only_baseline": mode_baseline,
        "best_confusion_matrix": cm.tolist(),
        "top_10_features": [
            {"feature": r["Feature"], "importance": round(float(r["Importance"]), 4)}
            for _, r in fi_df.head(10).iterrows()
        ],
        "top_feature_groups": {k: round(float(v), 4) for k, v in fi_group_sum.head(8).items()},
        "risk_tier_calibration": {
            str(k): {
                "orders": int(r["count"]),
                "actual_late_rate_pct": round(float(r["actual_late_rate"] * 100), 2),
                "sales_usd": round(float(r["sales_at_risk"]), 2),
            }
            for k, r in risk_tier_summary.iterrows()
        },
        "classification_report": classification_report(y_test, best_pred, output_dict=True),
    }
    return ml_stats


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main() -> None:
    df_raw = load_data(DATA_RAW_PATH)
    df_clean, cleaning_info = clean_data(df_raw)
    df_feat = engineer_features(df_clean)

    eda_stats = run_eda(df_feat)
    prof_stats = run_profitability_analysis(df_feat)
    bottleneck_stats = run_bottleneck_detection(df_feat)
    root_cause_stats = run_root_cause_analysis(df_feat)
    ts_stats = run_time_series_analysis(df_feat)
    ml_stats = run_ml_modeling(df_feat)

    summary = {
        "cleaning": cleaning_info,
        "eda": eda_stats,
        "profitability": prof_stats,
        "bottlenecks": bottleneck_stats,
        "root_causes": root_cause_stats,
        "time_series": ts_stats,
        "ml_modeling": ml_stats,
    }
    summary_path = OUTPUT_DIR / "metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print("PIPELINE COMPLETE!")
    print("=" * 72)
    print(f"Summary metrics : {summary_path}")
    print(f"Charts generated: {len(list(FIG_DIR.glob('*.png')))} PNGs in {FIG_DIR}")
    print(f"Cleaned data    : {DATA_CLEAN_PATH}")


if __name__ == "__main__":
    main()
