# End-to-End Supply Chain Analysis Project (DataCo)

A portfolio-ready, end-to-end **supply chain analytics & machine learning project** built in Python using the **DataCo Smart Supply Chain Dataset** (`180,519` order line items, `2015–Jan 2018`).

Inspired by and structured along:
- **YouTube Tutorial:** [End-to-End Supply Chain Analysis Project Using Python | Data Analyst Portfolio Project](https://www.youtube.com/watch?v=Np65Lymn0ZI)

---

## Business Problem

Frequent **shipping delays deviating from scheduled delivery windows** hurt customer trust, increase service overhead, and expose millions in revenue and profit. This project diagnoses **where**, **why**, and **when** delays occur—and builds a **leakage-free ML model** to flag high-risk orders *at placement time*.

---

## Key Highlights & Verified Findings

- **54.83% overall late delivery rate** (`57.29%` on active orders excluding `7,754` canceled/fraud lines), exposing **\$18.08M** in net sales.
- **Systemic SLA misalignment is the #1 root cause** (`Shipping Mode` Cramér's V = **`0.4815`**, p ≈ 0):
  - **First Class:** `100.00%` of active orders take exactly `2` days vs. `1`-day SLA.
  - **Second Class:** `79.83%` late; averages `3.99` actual days—identical to **Standard Class** (`3.99` days).
  - **Same Day:** Exact **12:00 PM cutoff** (`0.00%` late `00:00–11:59` vs. `100.00%` late `12:00–23:59`).
- **Profitability leak:** `18.71%` of lines (`33,784`) lose money (`-\$3.88M` total loss) on `\$33.05M` net sales (`\$3.97M` total profit, `12.00%` margin).
- **Leakage-free ML (`GroupShuffleSplit` by `Order Id`):** **XGBoost** achieves **`ROC-AUC = 0.7738`**, **`Precision = 86.54%`**, and **`F1 = 0.7053`** on unseen orders (`12,580` test orders), cleanly isolating a `Critical` tier with an **`89.80%` actual late rate**.
  - *Rigor note:* Naive row-level splits leak multi-item orders across train/test and falsely inflate XGBoost ROC-AUC to `0.8283`; grouping by `Order Id` gives an honest production estimate.

---

## Visual Highlights

### Shipping Mode Bottlenecks & SLA Mismatch
![Shipping Mode Bottlenecks](outputs/figures/04_shipping_mode_bottlenecks.png)

### Root Cause Analysis & Actual vs. Scheduled Transit Matrix
![Root Cause Analysis](outputs/figures/07_root_cause_analysis.png)

### Machine Learning Benchmark (Order-Level `GroupShuffleSplit`)
![ML Model Comparison](outputs/figures/09_ml_model_comparison.png)

### Strategic Priority Matrix (Risk × Profitability)
![Strategic Priority Matrix](outputs/figures/11_risk_segment_matrix.png)

---

## Project Structure

```text
supply-chain-analysis/
├── app.py                                # Interactive Streamlit dashboard & live ML predictor
├── data/
│   ├── DataCoSupplyChainDataset.csv      # Raw dataset (ignored via .gitignore)
│   └── cleaned_supply_chain.csv          # Cleaned & engineered dataset (ignored via .gitignore)
├── outputs/
│   ├── figures/                          # 11 publication-quality charts (PNG, 180 DPI)
│   │   ├── 01_delivery_status_and_risk.png
│   │   ├── 02_categorical_distributions.png
│   │   ├── 03_profitability_and_sales.png
│   │   ├── 04_shipping_mode_bottlenecks.png
│   │   ├── 05_regional_bottlenecks.png
│   │   ├── 06_category_and_product_risk.png
│   │   ├── 07_root_cause_analysis.png
│   │   ├── 08_time_series_trends.png
│   │   ├── 09_ml_model_comparison.png
│   │   ├── 10_ml_confusion_and_features.png
│   │   └── 11_risk_segment_matrix.png
│   ├── best_late_delivery_model.joblib   # Trained XGBoost pipeline
│   ├── feature_importance.csv            # Ranked predictive features
│   ├── high_risk_orders_sample.csv       # Scored test orders with Risk Tiers
│   ├── metrics_summary.json              # All verified metrics & statistics
│   └── model_comparison.csv              # Benchmark comparison table
├── build_notebook.py                     # Generates the Jupyter Notebook
├── supply_chain_analysis.ipynb           # Interactive, executed portfolio notebook
├── supply_chain_analysis.py              # Reproducible end-to-end Python pipeline
├── SUPPLY_CHAIN_REPORT.md                # Full executive report & recommendations
└── README.md
```

---

## How to Reproduce

### Dataset Setup
Because the raw and cleaned CSV files are large (~91 MB and ~83 MB), they are excluded via `.gitignore`.
1. Download the **DataCo Smart Supply Chain Dataset** from Kaggle (`DataCoSupplyChainDataset.csv`).
2. Place it at `data/DataCoSupplyChainDataset.csv`.

### Requirements
Install dependencies:
```bash
pip install -r requirements.txt
```

### Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```

### Run the Full Pipeline
```bash
python supply_chain_analysis.py
```

### Run / View the Notebook
```bash
jupyter notebook supply_chain_analysis.ipynb
```

---

## Stages Covered
1. **Business Context & Data Loading** — Define KPIs, load Latin-1 CSV, audit duplicates.
2. **Data Cleaning & Preprocessing** — Drop PII, empty, constant, high-null, and exact duplicate columns; parse dates; handle missing zip codes; flag multi-ID category anomaly (`Electronics`).
3. **Feature Engineering** — `Order Processing Time`, `Delivery Delay (Days)`, `Delay Status`, `Delay Severity`, `Profit Margin %`, temporal features.
4. **Exploratory Data Analysis (EDA)** — Delivery/order status distributions and categorical risk profiles.
5. **Profitability & Financial Impact** — Net sales, discount erosion, loss-making lines, and revenue exposed to late deliveries.
6. **Bottleneck Detection** — Shipping modes, markets, regions, countries, categories, and SKUs.
7. **Root Cause Analysis** — Chi-square + Cramér's V effect sizes, scheduled vs. actual transit matrix, and the `Same Day` noon cutoff discovery.
8. **Time Series & Temporal Trends** — Monthly, yearly, day-of-week, and hourly patterns (2015–Jan 2018).
9. **Predictive ML Modeling** — Order-level `GroupShuffleSplit`, baseline comparison, Logistic Regression / Decision Tree / Random Forest / XGBoost benchmark, risk-tier calibration.
10. **Strategic Recommendations** — Read [SUPPLY_CHAIN_REPORT.md](SUPPLY_CHAIN_REPORT.md) for the full prioritized action plan.
