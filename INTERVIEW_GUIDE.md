# 🎓 Plain-English Concept & Interview Guide — Dark-Store SLA Analytics

Designed so any data analyst fresher can explain **every metric, SQL query, and chart** confidently in an interview—without jargon.

---

## 1. Plain-English Core Concepts

### What is P50 vs. P90 (and why not just use Average)?
Imagine 10 people waiting for groceries: 9 people get their bag in 9 minutes, and 1 person waits 30 minutes.
- The **Average (Mean)** gets pulled up by extremes and hides whether the problem is rare or widespread.
- **P50 (Median — 10.20 min in our data):** Line up all 18,000 orders from fastest to slowest. The order right in the middle took **10.20 minutes**. Half of customers were faster, half were slower.
- **P90 (90th Percentile — 16.21 min in our data):** 90% of customers got their order within **16.21 minutes**, while the worst 10% waited even longer.  
**Why interviewers love P90:** In operations and tech, **P50 measures your typical promise; P90 measures how badly your system breaks during rush hour**.

### What is SLA Breach Rate (> 12 min)?
An **SLA (Service Level Agreement)** is the promise made to customers. Even if marketing says "10-minute delivery," ops teams set a hard SLA guardrail at **12.0 minutes**. Any order where `total_delivery_min > 12.0` gets `sla_breach_flag = 1`. In our dataset, **32.37%** of orders breached 12 minutes.

### How does Bottleneck Attribution work?
Delivery isn't one black box—it's three stages added together:
$$\text{Total Time} = \text{Pick \& Pack} + \text{Rider Wait} + \text{Last-Mile Transit}$$
We compare each store's median stage time against healthy benchmark targets (`Pick ≤ 2.5m`, `Wait ≤ 1.6m`, `Transit ≤ 3.8m`). Whichever stage has the **largest excess minutes** above benchmark is labeled that store's **Primary Bottleneck**:
- **Powai (`DS-MUM-POW`):** `wait_excess_min = 2.43m` (75.8% of its delay) → **Rider Dispatch Queue** (not enough riders).
- **Koramangala (`DS-BLR-KOR`):** `pick_excess_min = 2.34m` (90.3% of its delay) → **Picker Understaffing** (too few packers inside the store).
- **Andheri West (`DS-MUM-AND`):** `transit_excess_min = 1.61m` (62.0% of its delay) → **Transit & Weather Friction** (large delivery radius + monsoon rain).

### How does the Inventory & Spoilage Quadrant work?
Every SKU can lose money in two opposite ways:
1. **Stockout Lost GMV (Too little stock):** Customers wanted to buy it, shelf was empty → lost sales.
2. **Spoilage Cost (Too much stock):** Perishables (milk, tomatoes, bread) expired before selling → wasted inventory cost.

Splitting all 120 SKUs at the catalog medians (**₹4,377** stockout GMV, **₹749.50** spoilage cost) creates 4 actionable buckets:
- **Critical Dual-Leak (34 SKUs):** High stockouts *and* high spoilage (poor demand timing—order smaller batches more frequently).
- **Under-Stocked Winners (26 SKUs):** High stockouts, low spoilage (raise safety stock immediately!).
- **Over-Stocked Perishables (26 SKUs):** Low stockouts, high spoilage (cut order quantities or run flash markdowns).
- **Healthy Balance (34 SKUs):** Keep current replenishment rules.

---

## 2. How the SQLite Queries Work (Simple Walkthrough)
In `src/analytics.py`, we join `orders` with `stores` and `skus`:
- `AVG(o.sla_breach_flag) * 100.0` computes the exact breach percentage because `sla_breach_flag` is `1` or `0` (the average of 1s and 0s is the proportion!).
- `WHERE s.zone IN (...) AND o.weather_condition IN (...)` uses **parameterized `?` placeholders** so user sidebar filters never risk SQL injection.
- `sqlite3` handles filtering and grouping fast at the database layer, while `pandas` computes exact percentiles (`quantile(0.50)`, `quantile(0.90)`) cleanly since SQLite has no built-in `PERCENTILE_CONT` function.

---

## 3. Top 5 Interview Questions & Crisp Answers

**Q1: Why didn't you just add riders to every slow dark store?**  
> *"Because Koramangala has a 40.38% breach rate caused 90.3% by Pick & Pack delays (2.34m excess), while its rider wait excess is only 0.05m. Adding riders there would just make more riders stand idle outside the store. You have to fix the binding constraint per store: pickers in Koramangala, riders in Powai, and smaller radius/weather surge buffers in Andheri."*

**Q2: Why use SQLite + Pandas instead of pure Pandas or pure SQL?**  
> *"SQLite gives us a normalized relational warehouse (`stores`, `skus`, `orders`) with indexed SQL joins and parameterized filtering, while Pandas excels at exact P50/P90 quantile calculations, pivot heatmaps, and vectorized What-If simulations."*

**Q3: How does your What-If Simulator avoid unrealistic linear assumptions?**  
> *"Adding 25% more pickers doesn't make picking infinitely fast—staff still have to walk aisles. We model diminishing returns (`1 / (1 + 0.85 * pct)`) with a hard physical floor (`0.90 min` for picking, `0.35 min` for rider handoff). At +25% pickers and +20% riders, SLA breaches drop from 32.37% to 22.16% (saving 1,837 orders and ₹1,10,298 in protected GMV), while transit time stays unchanged because indoor staff can't speed up street traffic."*

**Q4: What happens during heavy rain in your analysis?**  
> *"Mean transit time rises from 4.17 min (Clear) to 6.31 min (Heavy Rain), pushing SLA breaches from 27.27% to 55.40%. That tells ops teams to dynamically tighten delivery radius or adjust promised ETA during monsoon hours."*

**Q5: How would you deploy this on real company data?**  
> *"Replace `src/data_generator.py` with an ETL job pulling from the warehouse/WMS order-event stream (Postgres/Snowflake/BigQuery), keep the exact same `analytics.py` contract and unit tests, and schedule daily refreshes."*
