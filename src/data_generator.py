"""Deterministic synthetic data generator for Quick-Commerce Dark-Store SLA Analytics.

Generates 60 days of dark-store fulfillment orders (~18,000 orders), 6 city dark stores,
and 120 SKUs across 5 categories with realistic operational bottlenecks:
- Store-specific picker understaffing (pick_pack_min spikes)
- Peak-hour rider shortages (rider_wait_min spikes)
- Rain & distance transit slowdowns (transit_min spikes)
- Perishability spoilage vs. high-velocity stockout lost GMV

Outputs:
- SQLite database: data/darkstore.db (tables: stores, skus, orders)
- CSV exports: data/stores.csv, data/skus.csv, data/orders.csv
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

SEED = 42
SLA_TARGET_MIN = 12.0
NUM_ORDERS = 18_000
NUM_DAYS = 60
START_DATE = pd.Timestamp("2026-09-01")

STORE_CONFIGS = [
    {
        "store_id": "DS-BLR-KOR",
        "store_name": "Koramangala Dark Store",
        "city": "Bengaluru",
        "zone": "South Zone",
        "picker_count": 6,       # Understaffed: causes high pick_pack_min
        "rider_pool_size": 20,
        "avg_radius_km": 1.65,
        "order_weight": 0.21,
        "pick_base_min": 4.7,
        "wait_base_min": 1.7,
        "rain_prob_mult": 1.0,
    },
    {
        "store_id": "DS-BLR-IND",
        "store_name": "Indiranagar Dark Store",
        "city": "Bengaluru",
        "zone": "East Zone",
        "picker_count": 11,      # Benchmark well-staffed store
        "rider_pool_size": 25,
        "avg_radius_km": 1.50,
        "order_weight": 0.17,
        "pick_base_min": 2.4,
        "wait_base_min": 1.4,
        "rain_prob_mult": 0.9,
    },
    {
        "store_id": "DS-MUM-AND",
        "store_name": "Andheri West Dark Store",
        "city": "Mumbai",
        "zone": "West Zone",
        "picker_count": 9,
        "rider_pool_size": 21,
        "avg_radius_km": 2.35,   # Longer radius + heavy monsoon exposure -> transit bottleneck
        "order_weight": 0.19,
        "pick_base_min": 2.9,
        "wait_base_min": 1.9,
        "rain_prob_mult": 1.8,
    },
    {
        "store_id": "DS-MUM-POW",
        "store_name": "Powai Dark Store",
        "city": "Mumbai",
        "zone": "Central Zone",
        "picker_count": 9,
        "rider_pool_size": 11,   # Under-pooled riders -> peak rider_wait_min bottleneck
        "avg_radius_km": 1.75,
        "order_weight": 0.15,
        "pick_base_min": 2.8,
        "wait_base_min": 4.1,
        "rain_prob_mult": 1.3,
    },
    {
        "store_id": "DS-DEL-GK2",
        "store_name": "Greater Kailash 2 Dark Store",
        "city": "Delhi NCR",
        "zone": "North Zone",
        "picker_count": 10,
        "rider_pool_size": 22,
        "avg_radius_km": 1.70,
        "order_weight": 0.14,
        "pick_base_min": 2.6,
        "wait_base_min": 1.8,
        "rain_prob_mult": 0.6,
    },
    {
        "store_id": "DS-HYD-HIT",
        "store_name": "HITEC City Dark Store",
        "city": "Hyderabad",
        "zone": "Tech Zone",
        "picker_count": 8,
        "rider_pool_size": 17,
        "avg_radius_km": 1.85,
        "order_weight": 0.14,
        "pick_base_min": 3.4,
        "wait_base_min": 2.4,
        "rain_prob_mult": 0.85,
    },
]

CATEGORY_SPECS = {
    "Fresh Produce": {
        "count": 24,
        "price_range": (35, 190),
        "margin_range": (0.24, 0.34),
        "shelf_life_range": (2, 4),
        "is_perishable": 1,
        "demand_weight": 1.35,
    },
    "Dairy & Bakery": {
        "count": 24,
        "price_range": (45, 240),
        "margin_range": (0.20, 0.30),
        "shelf_life_range": (2, 6),
        "is_perishable": 1,
        "demand_weight": 1.45,
    },
    "Snacks & Beverages": {
        "count": 24,
        "price_range": (30, 260),
        "margin_range": (0.25, 0.38),
        "shelf_life_range": (90, 180),
        "is_perishable": 0,
        "demand_weight": 1.25,
    },
    "Packaged Staples": {
        "count": 24,
        "price_range": (80, 520),
        "margin_range": (0.16, 0.25),
        "shelf_life_range": (120, 365),
        "is_perishable": 0,
        "demand_weight": 0.90,
    },
    "Personal & Home Care": {
        "count": 24,
        "price_range": (95, 650),
        "margin_range": (0.28, 0.42),
        "shelf_life_range": (365, 730),
        "is_perishable": 0,
        "demand_weight": 0.65,
    },
}

SKU_PREFIXES = {
    "Fresh Produce": [
        "Organic Tomato", "Baby Spinach", "Hass Avocado", "Red Onion", "Farm Potato",
        "Crisp Cucumber", "Coriander Bunch", "Green Capsicum", "Sweet Corn", "Button Mushroom",
        "Alphonso Mango", "Fuji Apple", "Robusta Banana", "Seedless Grapes", "Pomegranate",
        "Fresh Broccoli", "French Beans", "Red Carrot", "Tender Coconut", "Lemon Pack",
        "Iceberg Lettuce", "Ginger Root", "Garlic Pods", "Mint Leaves",
    ],
    "Dairy & Bakery": [
        "A2 Toned Milk", "Greek Yogurt", "Malai Paneer", "Salted Butter", "Cheddar Slices",
        "Sourdough Loaf", "Multigrain Bread", "Butter Croissant", "Brown Eggs 6pk", "Cold Coffee",
        "Probiotic Curd", "Whipped Cream", "Mozzarella Block", "Brioche Buns", "Almond Milk",
        "Garlic Baguette", "Chocolate Muffin", "Buttermilk", "Ricotta Cup", "Oat Milk",
        "Cheese Spread", "Milk Peda", "Pav Buns 6pk", "Filter Coffee Decoction",
    ],
    "Snacks & Beverages": [
        "Kettle Sea Salt Chips", "Roasted Makhana", "Sparkling Water", "Zero Cola Can", "Dark Chocolate 70%",
        "Peri Peri Nachos", "Matcha Iced Tea", "Protein Shake", "Masala Peanuts", "Cold Brew Can",
        "Baked Pretzels", "Cheese Popcorn", "Electrolyte Drink", "Trail Mix Pouch", "Ginger Ale",
        "Oat Cookies", "Kombucha Berry", "Salted Cashews", "Granola Bar", "Fruit Juice 1L",
        "Pita Chips", "Classic Hummus", "Peanut Butter Crunch", "Instant Ramen",
    ],
    "Packaged Staples": [
        "Basmati Rice 5kg", "Chakki Atta 5kg", "Toor Dal 1kg", "Cold Pressed Olive Oil", "Mustard Oil 1L",
        "Organic Honey", "Rolled Oats 1kg", "Poha Flakes", "Quinoa Pack", "Himalayan Pink Salt",
        "Turmeric Powder", "Kashmiri Chilli", "Moong Dal 1kg", "Kabuli Chana", "Brown Sugar",
        "Desi Ghee 500ml", "Ragi Flour", "Soy Sauce", "Whole Wheat Pasta", "Tomato Puree",
        "Green Tea Bags", "Masala Chai Pack", "Besan Flour", "Semolina Suji",
    ],
    "Personal & Home Care": [
        "Liquid Detergent 1L", "Dishwash Gel", "Floor Cleaner", "Micellar Water", "SPF 50 Sunscreen",
        "Charcoal Face Wash", "Bamboo Toothbrush", "Herbal Shampoo", "Body Lotion", "Hand Wash Refill",
        "Kitchen Towels 2pk", "Garbage Bags 30pk", "Air Freshener", "Fabric Conditioner", "Deodorant Spray",
        "Lip Balm", "Sanitizing Wipes", "Toilet Cleaner", "Glass Spray", "Cotton Pads",
        "Shaving Foam", "Hair Serum", "Mosquito Repellent", "Microfiber Cloths",
    ],
}


def classify_time_window(hour: int) -> str:
    """Map hour of day (0-23) into operational time window."""
    if 7 <= hour <= 10:
        return "Morning Peak"
    if 11 <= hour <= 17:
        return "Midday"
    if 18 <= hour <= 22:
        return "Evening Peak"
    return "Late Night"


def generate_stores_df() -> pd.DataFrame:
    """Build the dark stores dimension table."""
    cols = [
        "store_id", "store_name", "city", "zone",
        "picker_count", "rider_pool_size", "avg_radius_km",
    ]
    return pd.DataFrame(STORE_CONFIGS)[cols]


def generate_skus_base(rng: np.random.Generator) -> pd.DataFrame:
    """Create 120 SKUs across 5 categories with cost, shelf life, and demand weights."""
    rows = []
    idx = 1
    for category, spec in CATEGORY_SPECS.items():
        names = SKU_PREFIXES[category]
        for i in range(spec["count"]):
            price = int(rng.integers(spec["price_range"][0], spec["price_range"][1] + 1))
            margin = float(rng.uniform(*spec["margin_range"]))
            cost = round(price * (1.0 - margin), 2)
            shelf_life = int(rng.integers(spec["shelf_life_range"][0], spec["shelf_life_range"][1] + 1))
            # Heterogeneous velocity multiplier so some SKUs are fast movers & some are slow movers
            velocity_mult = float(rng.lognormal(mean=0.0, sigma=0.55))
            # Overstock vs understock tendency (controls stockout vs spoilage behavior)
            stock_bias = float(rng.uniform(-0.85, 0.85))
            rows.append({
                "sku_id": f"SKU-{idx:03d}",
                "sku_name": names[i],
                "category": category,
                "unit_price_inr": float(price),
                "unit_cost_inr": cost,
                "shelf_life_days": shelf_life,
                "is_perishable": spec["is_perishable"],
                "_demand_weight": spec["demand_weight"] * velocity_mult,
                "_stock_bias": stock_bias,
            })
            idx += 1
    return pd.DataFrame(rows)


def generate_orders_and_sku_metrics(
    rng: np.random.Generator,
    stores_df: pd.DataFrame,
    skus_base: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate ~18,000 orders and synchronized 60-day SKU stockout/spoilage metrics."""
    store_lookup = {s["store_id"]: s for s in STORE_CONFIGS}
    store_ids = [s["store_id"] for s in STORE_CONFIGS]
    store_probs = np.array([s["order_weight"] for s in STORE_CONFIGS])
    store_probs /= store_probs.sum()

    # Realistic hourly demand distribution: morning spike (8-10), evening surge (18-22)
    hour_weights = np.array([
        0.008, 0.005, 0.004, 0.004, 0.006, 0.012,
        0.025, 0.055, 0.072, 0.068, 0.052, 0.045,
        0.044, 0.040, 0.036, 0.038, 0.045, 0.062,
        0.088, 0.105, 0.098, 0.055, 0.023, 0.010,
    ])
    hour_weights /= hour_weights.sum()

    sku_ids = skus_base["sku_id"].to_numpy()
    sku_probs = skus_base["_demand_weight"].to_numpy()
    sku_probs = sku_probs / sku_probs.sum()
    sku_prices = skus_base["unit_price_inr"].to_numpy()

    day_offsets = rng.integers(0, NUM_DAYS, size=NUM_ORDERS)
    hours = rng.choice(np.arange(24), size=NUM_ORDERS, p=hour_weights)
    minutes = rng.integers(0, 60, size=NUM_ORDERS)
    seconds = rng.integers(0, 60, size=NUM_ORDERS)

    order_ts = (
        START_DATE
        + pd.to_timedelta(day_offsets, unit="D")
        + pd.to_timedelta(hours, unit="h")
        + pd.to_timedelta(minutes, unit="m")
        + pd.to_timedelta(seconds, unit="s")
    )

    chosen_stores = rng.choice(store_ids, size=NUM_ORDERS, p=store_probs)
    chosen_sku_idx = rng.choice(len(sku_ids), size=NUM_ORDERS, p=sku_probs)
    quantities = rng.choice([1, 2, 3, 4], size=NUM_ORDERS, p=[0.56, 0.28, 0.11, 0.05])
    order_values = np.round(quantities * sku_prices[chosen_sku_idx], 2)

    weather_conditions = np.empty(NUM_ORDERS, dtype=object)
    distances = np.empty(NUM_ORDERS, dtype=float)
    pick_pack = np.empty(NUM_ORDERS, dtype=float)
    rider_wait = np.empty(NUM_ORDERS, dtype=float)
    transit = np.empty(NUM_ORDERS, dtype=float)

    for i in range(NUM_ORDERS):
        st = store_lookup[chosen_stores[i]]
        hr = int(hours[i])
        day_num = int(day_offsets[i])
        dow = (START_DATE + pd.Timedelta(days=day_num)).dayofweek  # 5,6 = weekend
        is_evening_peak = 18 <= hr <= 21
        is_morning_peak = 8 <= hr <= 10
        is_weekend = dow >= 5

        # Weather probability varies by store rain exposure
        p_heavy = min(0.24, 0.08 * st["rain_prob_mult"])
        p_light = min(0.30, 0.16 * st["rain_prob_mult"])
        p_clear = 1.0 - p_heavy - p_light
        weather = rng.choice(["Clear", "Light Rain", "Heavy Rain"], p=[p_clear, p_light, p_heavy])
        weather_conditions[i] = weather

        # Distance around store's average delivery radius
        dist = float(np.clip(rng.gamma(shape=4.5, scale=st["avg_radius_km"] / 4.5), 0.35, 4.2))
        distances[i] = round(dist, 2)

        # Stage 1: Pick & Pack duration (driven by picker staffing & peak load)
        pick_peak_mult = 1.28 if is_evening_peak else (1.15 if is_morning_peak else 1.0)
        if is_weekend:
            pick_peak_mult *= 1.08
        pick_val = rng.gamma(shape=4.0, scale=(st["pick_base_min"] * pick_peak_mult) / 4.0)
        pick_pack[i] = round(float(np.clip(pick_val, 0.9, 12.5)), 2)

        # Stage 2: Rider Wait duration (driven by rider pool & peak hour surge + rain)
        wait_peak_mult = 1.65 if is_evening_peak else (1.30 if is_morning_peak else 0.72)
        if weather == "Heavy Rain":
            wait_peak_mult *= 1.40
        elif weather == "Light Rain":
            wait_peak_mult *= 1.15
        wait_val = rng.gamma(shape=2.6, scale=(st["wait_base_min"] * wait_peak_mult) / 2.6)
        rider_wait[i] = round(float(np.clip(wait_val, 0.4, 14.0)), 2)

        # Stage 3: Transit duration (driven by distance, speed & weather friction)
        weather_speed_factor = 1.0 if weather == "Clear" else (1.28 if weather == "Light Rain" else 1.68)
        traffic_factor = 1.22 if is_evening_peak else (1.12 if is_morning_peak else 0.95)
        base_transit = 1.35 + dist * 1.48 * weather_speed_factor * traffic_factor
        transit_val = rng.normal(loc=base_transit, scale=0.65)
        transit[i] = round(float(np.clip(transit_val, 1.1, 16.5)), 2)

    total_delivery = np.round(pick_pack + rider_wait + transit, 2)
    sla_breach = (total_delivery > SLA_TARGET_MIN).astype(int)

    orders_df = pd.DataFrame({
        "order_id": [f"ORD-{i + 1:06d}" for i in range(NUM_ORDERS)],
        "order_ts": pd.Series(order_ts).dt.strftime("%Y-%m-%d %H:%M:%S"),
        "order_date": pd.Series(order_ts).dt.strftime("%Y-%m-%d"),
        "order_hour": hours,
        "day_of_week": pd.Series(order_ts).dt.day_name(),
        "time_window": [classify_time_window(int(h)) for h in hours],
        "store_id": chosen_stores,
        "sku_id": sku_ids[chosen_sku_idx],
        "quantity": quantities,
        "order_value_inr": order_values,
        "weather_condition": weather_conditions,
        "distance_km": distances,
        "pick_pack_min": pick_pack,
        "rider_wait_min": rider_wait,
        "transit_min": transit,
        "total_delivery_min": total_delivery,
        "sla_breach_flag": sla_breach,
    })

    orders_df = orders_df.sort_values("order_ts").reset_index(drop=True)
    orders_df["order_id"] = [f"ORD-{i + 1:06d}" for i in range(NUM_ORDERS)]

    # Compute SKU-level sold metrics + stockout lost GMV & spoilage waste over 60 days
    sku_sales = (
        orders_df.groupby("sku_id", as_index=False)
        .agg(units_sold_60d=("quantity", "sum"), revenue_60d_inr=("order_value_inr", "sum"))
    )
    skus_df = skus_base.merge(sku_sales, on="sku_id", how="left")
    skus_df["units_sold_60d"] = skus_df["units_sold_60d"].fillna(0).astype(int)
    skus_df["revenue_60d_inr"] = skus_df["revenue_60d_inr"].fillna(0.0).round(2)

    stockout_events = []
    stockout_lost_gmv = []
    spoilage_units = []
    spoilage_cost = []

    for _, row in skus_df.iterrows():
        sold = max(1, int(row["units_sold_60d"]))
        price = float(row["unit_price_inr"])
        cost = float(row["unit_cost_inr"])
        bias = float(row["_stock_bias"])  # negative -> understocked (stockouts); positive -> overstocked (spoilage)
        perishable = int(row["is_perishable"])
        shelf_life = int(row["shelf_life_days"])

        # Understocked or viral SKUs experience higher stockouts; some perishable items face both!
        understock_factor = np.clip(0.11 - 0.08 * bias + (0.04 if perishable else 0.0), 0.015, 0.24)
        missed_units = int(round(sold * understock_factor * rng.uniform(0.75, 1.35)))
        events = max(1, int(round(missed_units / rng.uniform(1.6, 2.6)))) if missed_units > 0 else 0
        lost_rev = round(missed_units * price, 2)

        # Spoilage depends heavily on perishability & overstock bias
        if perishable:
            overstock_factor = np.clip(0.12 + 0.10 * bias + (0.04 if shelf_life <= 3 else 0.0), 0.02, 0.30)
            spoiled = int(round(sold * overstock_factor * rng.uniform(0.75, 1.35)))
        else:
            # Non-perishables have minimal damage/expiry shrinkage (0.3% to 1.5%)
            overstock_factor = np.clip(0.008 + 0.006 * max(0.0, bias), 0.002, 0.022)
            spoiled = int(round(sold * overstock_factor * rng.uniform(0.6, 1.4)))

        spoil_inr = round(spoiled * cost, 2)

        stockout_events.append(events)
        stockout_lost_gmv.append(lost_rev)
        spoilage_units.append(spoiled)
        spoilage_cost.append(spoil_inr)

    skus_df["stockout_events_60d"] = stockout_events
    skus_df["stockout_lost_gmv_inr"] = stockout_lost_gmv
    skus_df["spoilage_units_60d"] = spoilage_units
    skus_df["spoilage_cost_inr"] = spoilage_cost

    skus_df = skus_df.drop(columns=["_demand_weight", "_stock_bias"])
    return orders_df, skus_df


def build_dataset(output_dir: Path | str = "data", seed: int = SEED) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate and persist stores, skus, and orders to SQLite and CSVs."""
    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    stores_df = generate_stores_df()
    skus_base = generate_skus_base(rng)
    orders_df, skus_df = generate_orders_and_sku_metrics(rng, stores_df, skus_base)

    stores_df.to_csv(out_path / "stores.csv", index=False)
    skus_df.to_csv(out_path / "skus.csv", index=False)
    orders_df.to_csv(out_path / "orders.csv", index=False)

    db_path = out_path / "darkstore.db"
    with closing(sqlite3.connect(db_path)) as conn:
        stores_df.to_sql("stores", conn, if_exists="replace", index=False)
        skus_df.to_sql("skus", conn, if_exists="replace", index=False)
        orders_df.to_sql("orders", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_orders_store ON orders(store_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_orders_hour ON orders(order_hour);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_orders_weather ON orders(weather_condition);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_orders_sku ON orders(sku_id);")
        conn.commit()

    return stores_df, skus_df, orders_df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    stores, skus, orders = build_dataset(data_dir, seed=SEED)
    breach_rate = orders["sla_breach_flag"].mean() * 100
    p50 = orders["total_delivery_min"].quantile(0.50)
    p90 = orders["total_delivery_min"].quantile(0.90)
    print(f"Generated {len(stores)} stores, {len(skus)} SKUs, {len(orders):,} orders in {data_dir}")
    print(f"Overall SLA Breach (>12m): {breach_rate:.2f}% | P50: {p50:.2f}m | P90: {p90:.2f}m")
