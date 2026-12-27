"""
Interactive Supply Chain Analytics & Late-Delivery Risk Dashboard (Streamlit)
=============================================================================
DataCo Smart Supply Chain Dataset | End-to-End Portfolio Project

Works in two modes:
  - Full Interactive Mode: when `data/cleaned_supply_chain.csv` exists locally
    (live cross-filtering across all 180,519 order lines).
  - Showcase Mode: when cloned from GitHub without the large CSV, cleanly uses
    `outputs/metrics_summary.json`, `outputs/*.csv`, `outputs/figures/*.png`,
    and the trained XGBoost model (`outputs/best_late_delivery_model.joblib`).

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Paths & Theme Config
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_CLEAN_PATH = ROOT / "data" / "cleaned_supply_chain.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
METRICS_PATH = OUT_DIR / "metrics_summary.json"
MODEL_COMP_PATH = OUT_DIR / "model_comparison.csv"
FI_PATH = OUT_DIR / "feature_importance.csv"
SAMPLE_SCORED_PATH = OUT_DIR / "high_risk_orders_sample.csv"
MODEL_PATH = OUT_DIR / "best_late_delivery_model.joblib"
REPORT_PATH = ROOT / "SUPPLY_CHAIN_REPORT.md"

NAVY = "#1B365D"
TEAL = "#008080"
STEEL = "#4A7C9D"
CORAL = "#E05A47"
AMBER = "#E8A838"
SAGE = "#5B9A6F"

st.set_page_config(
    page_title="DataCo Supply Chain Analytics",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
      div[data-testid="stMetric"] {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
      }
      .risk-badge {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
        color: white;
      }
      .callout-box {
        background: #FFF5F3;
        border-left: 4px solid #E05A47;
        padding: 0.75rem 1rem;
        border-radius: 6px;
        margin: 0.5rem 0 1rem 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_metrics() -> dict:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path, low_memory=False)
    return None


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


metrics = load_metrics()
df_full = load_csv_if_exists(DATA_CLEAN_PATH)
model_comp = load_csv_if_exists(MODEL_COMP_PATH)
fi_df = load_csv_if_exists(FI_PATH)
scored_sample = load_csv_if_exists(SAMPLE_SCORED_PATH)
ml_model = load_model()

has_full_data = df_full is not None

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.title("📦 DataCo Control Panel")
if has_full_data:
    st.sidebar.success("Full Dataset Loaded (180,519 rows)")
    exclude_canceled = st.sidebar.toggle("Exclude Canceled & Fraud", value=True)
    markets = sorted(df_full["Market"].unique())
    sel_markets = st.sidebar.multiselect("Market", markets, default=markets)
    modes = ["Same Day", "First Class", "Second Class", "Standard Class"]
    sel_modes = st.sidebar.multiselect("Shipping Mode", modes, default=modes)
    years = sorted(df_full["Order Year"].unique())
    sel_years = st.sidebar.multiselect("Order Year", years, default=years)
    segs = sorted(df_full["Customer Segment"].unique())
    sel_segs = st.sidebar.multiselect("Customer Segment", segs, default=segs)

    mask = (
        df_full["Market"].isin(sel_markets)
        & df_full["Shipping Mode"].isin(sel_modes)
        & df_full["Order Year"].isin(sel_years)
        & df_full["Customer Segment"].isin(sel_segs)
    )
    if exclude_canceled:
        mask &= df_full["Is_Canceled_Or_Fraud"] == 0
    dff = df_full.loc[mask].copy()
    st.sidebar.caption(f"Showing **{len(dff):,}** order line items")
else:
    st.sidebar.info(
        "Showcase Mode: showing precomputed metrics, charts & live ML predictor. "
        "Place `data/cleaned_supply_chain.csv` locally (via `python supply_chain_analysis.py`) "
        "to enable full cross-filtering."
    )
    dff = None

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Links**\n"
    "- [GitHub Repo](https://github.com/indradevk9836/supply-chain-analysis)\n"
    "- [Tutorial Video](https://www.youtube.com/watch?v=Np65Lymn0ZI)"
)

# ---------------------------------------------------------------------------
# Header & KPI Row
# ---------------------------------------------------------------------------
st.title("DataCo Global Supply Chain Analytics & Risk Predictor")
st.caption(
    "End-to-end diagnostic analysis of shipping delays, profitability exposure, "
    "operational bottlenecks, and leakage-free XGBoost risk scoring (2015–Jan 2018)."
)

if has_full_data and dff is not None and len(dff) > 0:
    kpi_orders = len(dff)
    kpi_late = dff["Late_delivery_risk"].mean() * 100
    kpi_delay = dff["Delivery Delay (Days)"].mean()
    kpi_sales = dff["Sales per customer"].sum()
    kpi_profit = dff["Benefit per order"].sum()
    kpi_margin = (kpi_profit / kpi_sales * 100) if kpi_sales else 0.0
    kpi_loss_pct = (dff["Benefit per order"] < 0).mean() * 100
else:
    kpi_orders = metrics["eda"]["active_rows_excl_canceled_fraud"]
    kpi_late = metrics["eda"]["late_delivery_risk_pct_active"]
    kpi_delay = metrics["eda"]["avg_delay_days_all"]
    kpi_sales = metrics["profitability"]["total_sales_net"]
    kpi_profit = metrics["profitability"]["total_profit"]
    kpi_margin = metrics["profitability"]["overall_profit_margin_pct"]
    kpi_loss_pct = metrics["profitability"]["loss_making_pct"]

best_auc = metrics["ml_modeling"]["model_comparison"][-1]["ROC-AUC"]
if model_comp is not None and not model_comp.empty:
    best_auc = float(model_comp["ROC-AUC"].max())

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Order Line Items", f"{kpi_orders:,}")
c2.metric("Late Delivery Rate", f"{kpi_late:.2f}%", delta=f"{kpi_delay:+.2f}d avg delay", delta_color="inverse")
c3.metric("Net Sales", f"${kpi_sales / 1e6:.2f}M")
c4.metric("Total Profit", f"${kpi_profit / 1e6:.2f}M", delta=f"{kpi_margin:.1f}% margin")
c5.metric("Loss-Making Lines", f"{kpi_loss_pct:.1f}%")
c6.metric("XGBoost ROC-AUC", f"{best_auc:.4f}", delta="Order-level split")

st.markdown("---")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview & Financials",
    "🚨 Bottlenecks & Root Causes",
    "📈 Time Series Trends",
    "🤖 Live ML Risk Predictor",
    "📝 Executive Report",
])

# === TAB 1: Overview & Financials ===
with tab1:
    if has_full_data and dff is not None and len(dff) > 0:
        col_a, col_b = st.columns(2)
        with col_a:
            ds = dff["Delivery Status"].value_counts().reset_index()
            ds.columns = ["Delivery Status", "Count"]
            fig = px.pie(
                ds, names="Delivery Status", values="Count", hole=0.52,
                title="Delivery Status Breakdown",
                color="Delivery Status",
                color_discrete_map={
                    "Late delivery": CORAL,
                    "Advance shipping": SAGE,
                    "Shipping on time": STEEL,
                    "Shipping canceled": "#7F8C8D",
                },
            )
            fig.update_layout(height=360, margin=dict(t=45, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            os_df = dff["Order Status"].value_counts().sort_values().reset_index()
            os_df.columns = ["Order Status", "Count"]
            fig = px.bar(
                os_df, x="Count", y="Order Status", orientation="h",
                title="Order Status Distribution",
                color_discrete_sequence=[NAVY],
            )
            fig.update_layout(height=360, margin=dict(t=45, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)

        col_c, col_d = st.columns(2)
        with col_c:
            mkt = dff.groupby("Market", as_index=False).agg(
                Sales=("Sales per customer", "sum"),
                Profit=("Benefit per order", "sum"),
                Late_Rate=("Late_delivery_risk", lambda s: s.mean() * 100),
            )
            fig = go.Figure()
            fig.add_bar(name="Net Sales ($)", x=mkt["Market"], y=mkt["Sales"], marker_color=NAVY)
            fig.add_bar(name="Profit ($)", x=mkt["Market"], y=mkt["Profit"], marker_color=TEAL)
            fig.update_layout(barmode="group", title="Net Sales & Profit by Market", height=360)
            st.plotly_chart(fig, use_container_width=True)

        with col_d:
            top_cat = (
                dff.groupby("Category Name", as_index=False)
                .agg(Sales=("Sales per customer", "sum"), Profit=("Benefit per order", "sum"))
                .nlargest(10, "Sales")
                .sort_values("Sales")
            )
            fig = go.Figure()
            fig.add_bar(name="Net Sales ($)", y=top_cat["Category Name"], x=top_cat["Sales"], orientation="h", marker_color=STEEL)
            fig.add_bar(name="Profit ($)", y=top_cat["Category Name"], x=top_cat["Profit"], orientation="h", marker_color=SAGE)
            fig.update_layout(barmode="group", title="Top 10 Categories by Net Sales & Profit", height=360)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.image(str(FIG_DIR / "01_delivery_status_and_risk.png"), use_container_width=True)
        st.image(str(FIG_DIR / "03_profitability_and_sales.png"), use_container_width=True)

# === TAB 2: Bottlenecks & Root Causes ===
with tab2:
    st.markdown(
        '<div class="callout-box"><strong>#1 Root Cause — Systemic SLA Misalignment (Cramér\'s V = 0.4815):</strong> '
        '<strong>100.0%</strong> of active First Class orders take exactly 2 days vs. a 1-day promise; '
        'Second Class averages <strong>3.99 days</strong> (identical to Standard Class); '
        'and Same Day has a hard <strong>12:00 PM cutoff</strong> (0.0% late before noon vs. 100.0% late from noon onward).</div>',
        unsafe_allow_html=True,
    )

    if has_full_data and dff is not None and len(dff) > 0:
        mode_order = [m for m in ["Same Day", "First Class", "Second Class", "Standard Class"] if m in dff["Shipping Mode"].unique()]
        col1, col2 = st.columns(2)
        with col1:
            sm = (
                dff.groupby("Shipping Mode")
                .agg(
                    Scheduled=("Days for shipment (scheduled)", "mean"),
                    Actual=("Days for shipping (real)", "mean"),
                    Late_Rate=("Late_delivery_risk", lambda s: s.mean() * 100),
                )
                .reindex(mode_order)
                .reset_index()
            )
            fig = go.Figure()
            fig.add_bar(name="Scheduled Days", x=sm["Shipping Mode"], y=sm["Scheduled"], marker_color=TEAL)
            fig.add_bar(name="Actual Days", x=sm["Shipping Mode"], y=sm["Actual"], marker_color=CORAL)
            fig.update_layout(barmode="group", title="Scheduled vs. Actual Shipping Days", height=360)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.bar(
                sm, x="Shipping Mode", y="Late_Rate", text=sm["Late_Rate"].map(lambda v: f"{v:.1f}%"),
                title="Late Delivery Rate (%) by Shipping Mode",
                color="Late_Rate", color_continuous_scale=["#008080", "#E8A838", "#E05A47"],
                range_y=[0, 112],
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(height=360, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            hm = (
                dff.pivot_table(index="Market", columns="Shipping Mode", values="Late_delivery_risk", aggfunc="mean")
                .reindex(columns=mode_order) * 100
            )
            fig = px.imshow(
                hm, text_auto=".1f", color_continuous_scale="YlOrRd", zmin=30, zmax=100,
                title="Late Delivery Rate (%): Market × Shipping Mode",
                aspect="auto",
            )
            fig.update_layout(height=360)
            st.plotly_chart(fig, use_container_width=True)

        with col4:
            hr_mode = (
                dff.groupby(["Order Hour", "Shipping Mode"], as_index=False)["Late_delivery_risk"]
                .mean()
            )
            hr_mode["Late_Rate"] = hr_mode["Late_delivery_risk"] * 100
            fig = px.line(
                hr_mode, x="Order Hour", y="Late_Rate", color="Shipping Mode", markers=True,
                title="Hourly Late Rate by Mode (Spot the Same Day Noon Cliff!)",
                color_discrete_map={
                    "Same Day": AMBER, "First Class": CORAL,
                    "Second Class": STEEL, "Standard Class": TEAL,
                },
            )
            fig.add_vline(x=11.5, line_dash="dash", line_color=NAVY, annotation_text="12:00 Cutoff")
            fig.update_layout(height=360, yaxis_title="Late Delivery Rate (%)")
            st.plotly_chart(fig, use_container_width=True)

        # Top delayed regions table
        reg = (
            dff.groupby("Order Region", as_index=False)
            .agg(Orders=("Order Item Id", "count"), Late_Rate_Pct=("Late_delivery_risk", lambda s: round(s.mean() * 100, 2)), Avg_Delay=("Delivery Delay (Days)", lambda s: round(s.mean(), 2)))
            .sort_values("Late_Rate_Pct", ascending=False)
        )
        st.subheader("Regional Delay Breakdown")
        st.dataframe(reg, use_container_width=True, hide_index=True)
    else:
        st.image(str(FIG_DIR / "04_shipping_mode_bottlenecks.png"), use_container_width=True)
        st.image(str(FIG_DIR / "05_regional_bottlenecks.png"), use_container_width=True)
        st.image(str(FIG_DIR / "07_root_cause_analysis.png"), use_container_width=True)

# === TAB 3: Time Series Trends ===
with tab3:
    if has_full_data and dff is not None and len(dff) > 0:
        monthly = (
            dff.groupby("Order Year-Month", as_index=False)
            .agg(Orders=("Order Item Id", "count"), Late_Rate=("Late_delivery_risk", lambda s: s.mean() * 100))
            .sort_values("Order Year-Month")
        )
        fig = go.Figure()
        fig.add_bar(x=monthly["Order Year-Month"], y=monthly["Orders"], name="Order Lines", marker_color=STEEL, opacity=0.45, yaxis="y")
        fig.add_scatter(x=monthly["Order Year-Month"], y=monthly["Late_Rate"], name="Late Rate (%)", mode="lines+markers", line=dict(color=CORAL, width=2.5), yaxis="y2")
        fig.update_layout(
            title="Monthly Order Volume & Late Delivery Rate (2015–Jan 2018)",
            yaxis=dict(title="Order Line Items"),
            yaxis2=dict(title="Late Delivery Rate (%)", overlaying="y", side="right", range=[40, 75]),
            height=400, legend=dict(orientation="h", y=1.08),
        )
        st.plotly_chart(fig, use_container_width=True)

        c_d1, c_d2 = st.columns(2)
        dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        with c_d1:
            dow = dff.groupby("Order DayOfWeek")["Late_delivery_risk"].mean().reindex(dow_order).dropna() * 100
            fig = px.line(x=dow.index, y=dow.values, markers=True, title="Late Delivery Rate by Day of Week", labels={"x": "Day", "y": "Late Rate (%)"})
            fig.update_traces(line_color=CORAL, line_width=2.5, marker_size=8)
            fig.update_layout(height=340)
            st.plotly_chart(fig, use_container_width=True)

        with c_d2:
            hr = dff.groupby("Order Hour")["Late_delivery_risk"].mean() * 100
            fig = px.line(x=hr.index, y=hr.values, markers=True, title="Late Delivery Rate by Order Hour (0–23)", labels={"x": "Hour", "y": "Late Rate (%)"})
            fig.update_traces(line_color=NAVY, line_width=2.5)
            fig.add_vline(x=11.5, line_dash="dash", line_color=CORAL, annotation_text="12:00 PM")
            fig.update_layout(height=340)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.image(str(FIG_DIR / "08_time_series_trends.png"), use_container_width=True)

# === TAB 4: Live ML Risk Predictor ===
with tab4:
    st.subheader("Order-Level Late-Delivery Risk Model (Leakage-Free)")
    st.caption(
        "Trained with `GroupShuffleSplit` grouped by `Order Id` (50,317 train orders / 12,580 test orders). "
        "All post-order leakage columns (`Delivery Status`, `Days for shipping (real)`, `shipping date`, etc.) are excluded."
    )

    col_m1, col_m2 = st.columns([1.2, 1])
    with col_m1:
        if model_comp is not None:
            st.markdown("**Model Benchmark (Test Set)**")
            st.dataframe(model_comp, use_container_width=True, hide_index=True)
    with col_m2:
        tier_data = pd.DataFrame([
            {"Risk Tier": k, "Orders": v["orders"], "Actual Late %": v["actual_late_rate_pct"], "Net Sales ($)": v["sales_usd"]}
            for k, v in metrics["ml_modeling"]["risk_tier_calibration"].items()
        ])
        fig = px.bar(
            tier_data, x="Risk Tier", y="Actual Late %",
            text=tier_data["Actual Late %"].map(lambda x: f"{x:.1f}%"),
            color="Risk Tier",
            color_discrete_map={"Low": SAGE, "Medium": STEEL, "High": AMBER, "Critical": CORAL},
            title="Test-Set Risk Tier Calibration",
            range_y=[0, 108],
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(height=280, showlegend=False, margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("🔮 Score a New Order at Placement Time")

    if ml_model is not None:
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            in_mode = st.selectbox("Shipping Mode", ["Standard Class", "Second Class", "First Class", "Same Day"])
            sched_defaults = {"Same Day": 0, "First Class": 1, "Second Class": 2, "Standard Class": 4}
            in_sched = st.number_input("Scheduled Ship Days", min_value=0, max_value=4, value=sched_defaults[in_mode])
            in_type = st.selectbox("Payment Type", ["DEBIT", "TRANSFER", "PAYMENT", "CASH"])
        with p2:
            in_market = st.selectbox("Market", ["Europe", "LATAM", "Pacific Asia", "USCA", "Africa"])
            in_region = st.selectbox("Order Region", [
                "Western Europe", "Central America", "South America", "Oceania", "Northern Europe",
                "Southeast Asia", "Southern Europe", "East of USA", "West of USA", "US Center",
                "South of  USA", "Caribbean", "South Asia", "East Africa", "Central Africa",
                "West Africa", "North Africa", "Southern Africa", "Eastern Europe", "West Asia",
                "Eastern Asia", "Central Asia", "Canada",
            ])
            in_seg = st.selectbox("Customer Segment", ["Consumer", "Corporate", "Home Office"])
        with p3:
            in_dept = st.selectbox("Department", ["Fan Shop", "Apparel", "Golf", "Footwear", "Outdoors", "Technology", "Fitness", "Pet Shop"])
            in_cat = st.selectbox("Category", ["Fishing", "Cleats", "Camping & Hiking", "Cardio Equipment", "Women's Apparel", "Water Sports", "Men's Footwear", "Indoor/Outdoor Games", "Electronics", "Accessories"])
            in_price = st.number_input("Product Price ($)", min_value=1.0, max_value=2000.0, value=120.0, step=10.0)
        with p4:
            in_qty = st.slider("Quantity", 1, 5, 2)
            in_disc = st.slider("Discount Rate (%)", 0, 25, 10) / 100.0
            in_hour = st.slider("Order Hour (0–23)", 0, 23, 14)
            in_month = st.slider("Order Month", 1, 12, 6)
            in_dow = st.slider("Day of Week (0=Mon, 6=Sun)", 0, 6, 2)

        market_coords = {
            "USCA": (34.0, -98.0),
            "Europe": (48.8, 10.0),
            "LATAM": (-12.0, -60.0),
            "Pacific Asia": (14.5, 115.0),
            "Africa": (2.0, 20.0),
        }
        lat, lon = market_coords[in_market]
        input_row = pd.DataFrame([{
            "Days for shipment (scheduled)": in_sched,
            "Product Price": in_price,
            "Order Item Quantity": in_qty,
            "Order Item Discount Rate": in_disc,
            "Sales": in_price * in_qty,
            "Order Month": in_month,
            "Order DayOfWeek Num": in_dow,
            "Order Hour": in_hour,
            "Is_Weekend": int(in_dow in (5, 6)),
            "Latitude": lat,
            "Longitude": lon,
            "Shipping Mode": in_mode,
            "Type": in_type,
            "Market": in_market,
            "Order Region": in_region,
            "Customer Segment": in_seg,
            "Department Name": in_dept,
            "Category Name": in_cat,
        }])

        prob = float(ml_model.predict_proba(input_row)[0, 1])
        if prob >= 0.75:
            tier, badge_color, action = "CRITICAL", CORAL, "Immediate intervention: prioritize pick-pack queue & send proactive delay alert."
        elif prob >= 0.55:
            tier, badge_color, action = "HIGH", AMBER, "Route to expedited dispatch monitoring and verify carrier pickup slot."
        elif prob >= 0.35:
            tier, badge_color, action = "MEDIUM", STEEL, "Standard tracking with automated ETA check-in."
        else:
            tier, badge_color, action = "LOW", SAGE, "Normal fulfillment workflow."

        r1, r2 = st.columns([1, 2])
        with r1:
            st.metric("Predicted Late Delivery Probability", f"{prob * 100:.1f}%")
            st.markdown(f'<span class="risk-badge" style="background:{badge_color};">Risk Tier: {tier}</span>', unsafe_allow_html=True)
        with r2:
            st.info(f"**Recommended Action:** {action}")
            if in_mode == "Same Day" and in_hour >= 12:
                st.warning("Notice: `Same Day` orders placed at or after **12:00 PM** historically miss SLA **100.0%** of the time.")
            elif in_mode == "First Class":
                st.warning("Notice: Active `First Class` orders historically take **2 days** vs. the **1-day** SLA (**100.0%** late).")
    else:
        st.warning("Model file `outputs/best_late_delivery_model.joblib` not found.")

    if scored_sample is not None:
        st.markdown("---")
        st.subheader("Sample Scored Test Orders")
        tier_filter = st.multiselect(
            "Filter by Risk Tier",
            ["Critical", "High", "Medium", "Low"],
            default=["Critical", "High"],
        )
        view_df = scored_sample[scored_sample["Risk_Tier"].isin(tier_filter)]
        st.dataframe(view_df.head(50), use_container_width=True, hide_index=True)

# === TAB 5: Executive Report ===
with tab5:
    if REPORT_PATH.exists():
        st.markdown(REPORT_PATH.read_text(encoding="utf-8"))
    st.markdown("---")
    st.subheader("Generated High-Resolution Figure Gallery")
    gallery_files = sorted(FIG_DIR.glob("*.png"))
    for i in range(0, len(gallery_files), 2):
        cols = st.columns(2)
        for col, fp in zip(cols, gallery_files[i : i + 2]):
            col.image(str(fp), caption=fp.name, use_container_width=True)
