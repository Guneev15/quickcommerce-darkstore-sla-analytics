# ⚡ 10-Minute Delivery Dark-Store SLA & Rider Bottleneck Analyzer

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://quickcommerce-darkstore-sl-gigqtc7ptagcxvxl97t4zd.streamlit.app/)
**Live Demo:** https://quickcommerce-darkstore-sl-gigqtc7ptagcxvxl97t4zd.streamlit.app/

An end-to-end Quick-Commerce Operations & Supply Chain Analytics project built with **Python 3.12, SQLite, Pandas, Plotly, and Streamlit**.  
It diagnoses *why* 10-minute grocery deliveries miss their **12-minute SLA threshold**, isolates store-level bottlenecks (**Pickers vs. Riders vs. Rain/Transit**), identifies inventory profit leaks (**Stockouts vs. Spoilage**), and quantifies staffing ROI via an interactive **What-If Simulator**.

---

## 🎯 Business Problem
In 10-minute quick-commerce (Blinkit / Zepto / Instacart style dark stores), looking only at **average delivery time** hides operational failures:
- Overall **Mean delivery time is 10.86 min** and **P50 (median) is 10.20 min**, which looks close to target.
- Yet **32.37% of orders (5,826 / 18,000)** breach the **12-minute SLA**, and **P90 tail latency hits 16.21 min**—causing customer churn, late-delivery coupons, and rider burnout.

Operations leaders need to know **which stage** broke (`Pick & Pack`, `Rider Wait`, or `Last-Mile Transit`), **which store** has which bottleneck, and **how much SLA improvement** hiring extra pickers or riders actually buys.

---

## 📊 Key Findings (Verified on 18,000 Orders / 60 Days)

### 1. Stage-by-Stage Delivery Decomposition
| Stage | Mean (min) | P50 (min) | P90 (min) | Share of Mean Time |
|---|---:|---:|---:|---:|
| **1. Pick & Pack** | 3.67 | 3.21 | 6.46 | 33.8% |
| **2. Rider Wait** | 2.66 | 1.96 | 5.55 | 24.5% |
| **3. Last-Mile Transit** | 4.54 | 4.21 | 7.01 | 41.7% |
| **Total Delivery Time** | **10.86** | **10.20** | **16.21** | **100.0%** |

### 2. Store Bottleneck Attribution
| Store | Zone | Orders | SLA Breach % | P50 (m) | P90 (m) | #1 Bottleneck |
|---|---|---:|---:|---:|---:|---|
| **Powai Dark Store** (`DS-MUM-POW`) | Central Zone | 2,694 | 46.70% | 11.64 | 19.14 | Rider Dispatch Queue (75.8% of excess) |
| **Koramangala Dark Store** (`DS-BLR-KOR`) | South Zone | 3,725 | 40.38% | 11.10 | 16.85 | Picker Understaffing (90.3% of excess) |
| **Andheri West Dark Store** (`DS-MUM-AND`) | West Zone | 3,440 | 39.48% | 11.00 | 16.54 | Transit & Weather Friction (62.0% of excess) |
| **HITEC City Dark Store** (`DS-HYD-HIT`) | Tech Zone | 2,504 | 38.82% | 10.86 | 16.72 | Picker Understaffing (49.8% of excess) |
| **Greater Kailash 2** (`DS-DEL-GK2`) | North Zone | 2,548 | 17.66% | 8.84 | 13.51 | Picker Understaffing (40.0% of excess) |
| **Indiranagar Dark Store** (`DS-BLR-IND`) | East Zone | 3,089 | **9.19%** | **8.17** | **11.86** | Balanced / On-Target (Benchmark) |

### 3. Weather Stress & Inventory Leaks
- **Weather Impact:** SLA breach jumps from **27.27%** in `Clear` weather (4.17m avg transit) to **41.88%** in `Light Rain` (5.17m) and **55.40%** in `Heavy Rain` (6.31m).
- **SKU Inventory Quadrant (120 SKUs):** Splitting by catalog medians (**₹4,377** stockout lost GMV; **₹749.50** spoilage cost) exposes **34 Critical Dual-Leak SKUs** losing **₹4,11,080** in stockout GMV alongside **₹1,18,908** in spoilage waste.
- **What-If Staffing Impact (+25% Pickers, +20% Riders):** Cuts SLA breach from **32.37% → 22.16%** (-10.21 pp / **31.5% relative reduction**), lowers P90 from **16.21m → 14.37m**, saves **1,837 late orders**, and protects **₹1,10,298** in GMV.

---

## 🏗️ Project Structure
```text
quickcommerce-darkstore-sla-analytics/
├── .streamlit/config.toml        # Dark slate executive theme
├── data/
│   ├── darkstore.db              # SQLite DB (stores, skus, orders)
│   ├── stores.csv
│   ├── skus.csv
│   └── orders.csv
├── notebooks/
│   └── walkthrough.ipynb         # Executed analytical walkthrough
├── src/
│   ├── __init__.py
│   ├── data_generator.py         # Deterministic (seed=42) data pipeline
│   └── analytics.py              # SQLite queries, P50/P90, quadrant & simulator
├── tests/
│   └── test_core.py              # unittest suite
├── app.py                        # 4-tab Streamlit + Plotly dashboard
├── INTERVIEW_GUIDE.md            # Plain-English concepts & interview Q&A
├── requirements.txt
└── README.md
```

---

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate deterministic SQLite + CSV dataset (seed=42)
python -m src.data_generator

# 3. Run unit tests
python -m unittest discover -s tests -v

# 4. Launch interactive Streamlit dashboard
streamlit run app.py
```

---

## 🖥️ Dashboard Walkthrough (4 Tabs)
1. **SLA Bottleneck Breakdown:** Plotly Waterfall decomposing Pick & Pack, Rider Wait, and Transit against the 12-min SLA line + P50 vs. P90 grouped bar by store + bottleneck attribution table.
2. **Peak & Weather Stress Map:** Hour × Store SLA breach heatmap + Transit Time by Distance & Weather curves.
3. **Inventory & Spoilage Quadrant:** 4-quadrant bubble scatter of Stockout Lost GMV vs. Spoilage Cost across 120 SKUs.
4. **What-If Ops Simulator & Plain-English Guide:** Live sliders for picker/rider expansion + plain-English explanation of P50/P90 and inspectable SQLite SQL queries.
