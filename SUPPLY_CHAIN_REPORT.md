# DataCo Global Supply Chain Analysis — Executive Report

**Prepared for:** Supply Chain Operations & Executive Leadership  
**Dataset:** DataCo Smart Supply Chain (`180,519` order line items | `65,752` unique orders | `Jan 2015 – Jan 2018`)  
**Project Reference:** *End-to-End Supply Chain Analysis Project Using Python* ([YouTube Tutorial](https://www.youtube.com/watch?v=Np65Lymn0ZI))

---

## 1. Executive Summary

DataCo is experiencing a **systemic delivery-SLA breakdown** rather than isolated regional or seasonal disruptions:

- **54.83%** of all order line items (`98,977 / 180,519`) are delivered late—rising to **57.29%** of active/shipped orders once `7,754` canceled or suspected-fraud lines are excluded.
- **\$18.08M in net sales** and **\$2.14M in profit** from active orders are exposed to late deliveries, averaging **+1.62 days late** on delayed shipments (`+0.57 days` across all orders).
- **Root cause is overwhelmingly operational SLA misalignment (`Shipping Mode`, Cramér's V = `0.4815`, p ≈ `0`)**:
  - **First Class** (`scheduled = 1 day`): **100.00% of active orders take exactly 2 days** (+1 day late every time).
  - **Second Class** (`scheduled = 2 days`): **79.83% late** (actual shipping uniformly distributed across 2–6 days; avg **3.99 days**, **+1.99 days late**).
  - **Same Day** (`scheduled = 0 days`): Exact **12:00 PM order cutoff**—orders placed `00:00–11:59` are **0.00% late**, while orders placed `12:00–23:59` are **100.00% late**.
  - **Standard Class** (`scheduled = 4 days`): **39.77% late** (actual shipping uniformly distributed across 2–6 days; avg **3.99 days**, **-0.01 days** avg delay).
- **Financial leakage beyond shipping:** **18.71%** of all order lines (`33,784`) are **loss-making**, totaling **-\$3.88M** in losses—nearly matching total net profit of **\$3.97M** (`12.00%` net margin on `\$33.05M` net sales).
- **Predictive ML capability:** A **leakage-free, order-level XGBoost model** (`GroupShuffleSplit` on `Order Id`) achieves **ROC-AUC = `0.7738`** and **Precision = `86.54%`** (`F1 = 0.7053`), outperforming the Shipping-Mode-Only baseline (`ROC-AUC = 0.7384`) and cleanly flagging a **`Critical` risk tier** with an **89.80% actual late rate** (`\$2.20M` in test-set net sales).

---

## 2. Key KPI Snapshot

| Metric | Value | Notes |
| --- | ---: | --- |
| Total Order Line Items | `180,519` | `65,752` unique orders, `20,652` unique customers |
| Active (Non-Canceled / Non-Fraud) Lines | `172,765` | Excludes `3,692` CANCELED + `4,062` SUSPECTED_FRAUD |
| Overall Late Delivery Risk | `54.83%` | `98,977` late delivery lines (`Late_delivery_risk == 1`) |
| Active Orders Late Delivery Rate | `57.29%` | Fair operational SLA benchmark |
| Average Order Processing Time | `3.50 days` | `shipping date - order date` |
| Average Delay (Late Orders Only) | `+1.62 days` | `+0.57 days` across all lines |
| Total Gross Sales | `\$36,784,735.01` | Pre-discount |
| Total Discounts Granted | `\$3,730,378.40` | ~10.1% blended discount rate |
| Total Net Sales | `\$33,054,402.38` | `Sales per customer` |
| Total Profit (`Benefit per order`) | `\$3,966,902.97` | **12.00%** net margin (`\$21.97` avg/line) |
| Loss-Making Order Lines | `33,784 (18.71%)` | Total loss: **`-\$3,883,547.35`** |
| Net Sales Exposed to Late Deliveries | `\$18,082,555.30` | Active late orders (`\$2,140,051.68` profit) |

---

## 3. Data Quality & Hygiene Findings

During preprocessing (`180,519 × 53` → `180,519 × 38` cleaned → `60` engineered features):

- **Dropped 15 columns:**
  - **5 PII / masked fields:** `Customer Email`, `Customer Password`, `Customer Fname`, `Customer Lname` (8 nulls), `Customer Street`
  - **4 empty / constant / non-analytical fields:** `Product Description` (100% null), `Product Status` (constant `0`), `Product Image` (URLs), `Order Zipcode` (86.24% null)
  - **6 exact duplicate columns** (verified max absolute difference = `0.000000`): `Order Profit Per Order`, `Order Item Total`, `Order Customer Id`, `Product Category Id`, `Order Item Cardprod Id`, `Order Item Product Price`
- **Imputed:** `Customer Zipcode` (3 missing values → `"Unknown"`).
- **Duplicates:** `0` exact duplicate rows removed.
- **Catalog governance issue identified:** `Category Name = "Electronics"` maps to **2 distinct `Category Id` values**.
- **Date coverage note:** Dataset spans `2015-01-01` through `2018-01-31`. Order volume drops sharply starting October 2017 (~5,000 lines/month → ~2,000 lines/month), and **2018 contains January only** (`2,037` active lines).

---

## 4. Operational Bottlenecks & Financial Exposure

### 4.1 Shipping Mode Performance (Active Orders)

| Shipping Mode | Active Orders | Scheduled (d) | Actual (d) | Avg Delay (d) | Late Rate | Net Sales | Profit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **First Class** | `26,513` | `1.00` | `2.00` | **`+1.00`** | **`100.00%`** | `\$4.86M` | `\$0.62M` |
| **Second Class** | `33,806` | `2.00` | `3.99` | **`+1.99`** | **`79.83%`** | `\$6.16M` | `\$0.72M` |
| **Same Day** | `9,293` | `0.00` | `0.48` | `+0.48` | `47.93%` | `\$1.67M` | `\$0.19M` |
| **Standard Class** | `103,153` | `4.00` | `3.99` | `-0.01` | `39.77%` | `\$18.96M` | `\$2.27M` |

> **Key insight:** `First Class` and `Second Class` together represent `34.9%` of active orders (`60,319` lines, `\$11.02M` net sales), yet **fail SLA targets 88.7% of the time** combined. Notably, `Second Class` and `Standard Class` share the **exact same 3.99-day average actual transit time**, meaning customers paying for expedited `Second Class` receive no faster delivery than `Standard Class`!

### 4.2 Geographic & Market Consistency
- Every major market exhibits virtually identical delay patterns across shipping modes:
  - **First Class:** `100.0%` late across Africa, Europe, LATAM, Pacific Asia, and USCA.
  - **Second Class:** `79.1% – 80.4%` late across all 5 markets.
  - **Standard Class:** `39.5% – 40.0%` late across all 5 markets.
- Highest-risk regions (minor variance above the `57.29%` active average): **Central Africa** (`60.15%`, n=`1,616`), **Western Europe** (`58.53%`, n=`25,867`), **South of USA** (`58.52%`, n=`3,855`), **South Asia** (`58.35%`, n=`7,455`).
- Highest-risk countries (n ≥ 200): **Ecuador** (`70.61%`), **Mozambique** (`65.55%`), **Irlanda** (`63.68%`), **Malasia** (`62.95%`), **Chile** (`62.71%`).

### 4.3 Top Revenue Categories & Discount Margin Erosion
- Top 5 categories by net sales: **Fishing** (`\$6.23M` sales, `\$756K` profit), **Cleats** (`\$3.98M`, `\$495K`), **Camping & Hiking** (`\$3.70M`, `\$427K`), **Cardio Equipment** (`\$3.32M`, `\$383K`), **Women's Apparel** (`\$2.83M`, `\$350K`). All cluster near `54.5%–55.0%` overall late risk.
- **Discount rate does NOT drive late delivery** (late rate stays flat between `56.7%` and `58.3%`), **but strongly erodes average profit per order**: `0%` discount averages **`\$26.42`** profit vs. `21%+` discount averaging **`\$18.88`** (`-28.5%`).

---

## 5. Statistical Root Cause Analysis

### 5.1 Chi-Square & Cramér's V Association with `Late_delivery_risk`

| Factor | χ² Statistic | p-value | Cramér's V | Interpretation |
| --- | ---: | ---: | ---: | --- |
| **Shipping Mode** | `40,058.67` | `< 1e-300` | **`0.4815`** | **Strong / Dominant Driver** |
| **Order Region** | `76.59` | `5.85e-08` | `0.0211` | Statistically significant, **~23× weaker** |
| Market | `7.81` | `0.099` | `0.0067` | Not significant |
| Department Name | `6.87` | `0.738` | `0.0063` | Not significant |
| Payment Type (`Type`) | `5.20` | `0.158` | `0.0055` | Not significant |
| Customer Segment | `2.10` | `0.350` | `0.0035` | Not significant |

### 5.2 Exact Operational Mechanisms Discovered
1. **Hard 12:00 PM Cutoff for `Same Day` Orders:**
   - Ordered `00:00 – 11:59`: **`0.00%` late** (100% ship day 0)
   - Ordered `12:00 – 23:59`: **`100.00%` late** (100% ship day 1)
2. **Broken `First Class` Promise:** `100.0%` of active orders take exactly `2` days despite a `1`-day scheduled SLA.
3. **Un-differentiated `Second Class` Fulfillment:** Actual transit times are uniformly ~20% each across `2, 3, 4, 5, and 6 days`—identical to `Standard Class`.

### 5.3 Temporal Trends
- Late delivery rates remain remarkably stable year over year: **2015** (`57.33%`), **2016** (`57.48%`), **2017** (`56.96%`), **Jan 2018** (`58.66%`).
- Peak monthly late rate: **`2016-06` (`59.31%`)**; lowest: **`2016-07` (`55.17%`)**.
- Day-of-week variation is minimal (`Monday` peak `57.81%` vs. `Tuesday` low `56.59%`).
- Hour-of-day jumps sharply at **`12:00` (`62.38%` peak vs. `52.84%` at `06:00`)**, directly caused by the `Same Day` noon cutoff.

---

## 6. Predictive Modeling: Identifying At-Risk Orders

### 6.1 Leakage-Free Methodology & Validation Integrity
- **Feature leakage excluded:** All post-order outcomes (`Delivery Status`, `Days for shipping (real)`, `shipping date`, `Order Processing Time`, `Delivery Delay (Days)`, `Delay Status`, `Order Status`) were strictly excluded so the model operates **at order placement time**.
- **Order-level split integrity (`GroupShuffleSplit` on `Order Id`):** Every line item within a given `Order Id` shares the **exact same `Late_delivery_risk`** (`0` mixed orders across `62,897` active orders). A naive row-level split leaks sibling order items between train and test and artificially inflates XGBoost ROC-AUC from **`0.7738` → `0.8283`**. All metrics reported below use the **strict, honest order-level split** (`50,317` train orders / `12,580` test orders).

### 6.2 Model Benchmark (Test Set: `34,272` Active Order Lines)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipping-Mode-Only Baseline | `0.6919` | — | — | `0.6671` | `0.7384` | — |
| Logistic Regression | `0.7067` | `0.8864` | `0.5624` | `0.6882` | `0.7448` | `0.8369` |
| Decision Tree | `0.7141` | `0.8789` | `0.5837` | `0.7015` | `0.7687` | `0.8268` |
| Random Forest | **`0.7186`** | **`0.8902`** | `0.5829` | `0.7045` | `0.7704` | `0.8528` |
| **XGBoost (Selected Best)** | `0.7138` | `0.8654` | **`0.5951`** | **`0.7053`** | **`0.7738`** | **`0.8551`** |

- **Top Predictive Feature Groups (XGBoost):** `Days for shipment (scheduled)` (`42.6%`), `Shipping Mode` (`31.9%`), `Order Region` (`8.0%`), `Category Name` (`6.6%`), `Order Hour` (`2.3%`).
- **Confusion Matrix (XGBoost, Test Set):** TN = `12,725`, FP = `1,825`, FN = `7,985`, TP = `11,737`.
- **Actionable Risk-Tier Calibration (Test Set):**

| Risk Tier (Predicted Prob) | Orders | Actual Late Rate | Net Sales in Tier | Recommended Action |
| --- | ---: | ---: | ---: | --- |
| **Low** (`0.00–0.35`) | `4,000` | **`29.25%`** | `\$747K` | Standard workflow |
| **Medium** (`0.35–0.55`) | `17,145` | **`40.73%`** | `\$3.16M` | Automated ETA monitoring |
| **High** (`0.55–0.75`) | `1,113` | **`70.17%`** | `\$204K` | Priority pick-pack queue |
| **Critical** (`0.75–1.00`) | `12,014` | **`89.80%`** | `\$2.20M` | Immediate intervention / proactive alert |

---

## 7. Prioritized Strategic Recommendations

### Immediate (0–30 Days) — Fix Broken SLA Promises
1. **Enforce a visible 12:00 PM cutoff for `Same Day` checkout:** Display dynamic next-day ETA after 11:59 AM or extend warehouse afternoon carrier pickup windows. *Expected impact: eliminates up to **100%** of post-noon `Same Day` SLA misses (~4,454 active lines).*
2. **Recalibrate or re-engineer `First Class` SLA:** Either upgrade carrier routing to truly hit 1-day transit or reset the promised window to **2 business days** while investigating the systemic 1-day bottleneck. *Expected impact: resolves **26,513** consistently late `First Class` lines (`\$4.86M` net sales).*
3. **Differentiate `Second Class` fulfillment from `Standard Class`:** Audit why both average `3.99 days`; either grant `Second Class` priority dispatch slots or discontinue premium pricing until SLAs match performance. *Expected impact: protects **\$6.16M** in `Second Class` revenue.*

### Short-Term (1–3 Months) — Deploy Risk Scoring & Margin Guardrails
4. **Integrate the XGBoost Risk Scorer into Order Management:** Score orders at placement; route `Critical` (`89.8%` late rate) and `High` (`70.2%` late rate) orders to priority fulfillment queues and trigger proactive customer ETA notifications.
5. **Audit Deep-Discount & Loss-Making SKUs:** Review the `33,784` loss-making lines (`-\$3.88M` loss) and cap unapproved discounting above 15–20% where avg profit per order drops from `\$26.42` to `\$18.88`.

### Medium-Term (3–6 Months) — Network & Data Governance
6. **Target Corridor Carrier Reviews:** Conduct carrier scorecards in slightly elevated-risk regions (**Central Africa `60.2%`**, **Western Europe `58.5%`**, **Ecuador `70.6%`**, **Mozambique `65.6%`**) and evaluate hub placement for high-profit categories (`Fishing`, `Cleats`, `Camping & Hiking`).
7. **Fix Data Governance & KPI Separation:** Resolve the duplicate `Category Id` mapping for `Electronics`, separate `CANCELED`/`SUSPECTED_FRAUD` metrics from carrier on-time delivery KPIs, and investigate the post-October 2017 order-volume drop.

---

*All metrics are automatically generated and verifiable in [metrics_summary.json](outputs/metrics_summary.json) and visual figures in [outputs/figures/](outputs/figures/).*
