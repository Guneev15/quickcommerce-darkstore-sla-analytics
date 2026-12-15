"""SQLite + Pandas analytics engine for Quick-Commerce Dark-Store SLA Analytics.

Provides:
- SQLite query loaders with safe parameterized filtering
- SLA stage decomposition (P50, P90, Mean, Breach Rate > 12 min)
- Store x Hour SLA breach matrix & primary bottleneck attribution
- SKU Stockout Lost GMV vs. Spoilage Cost 4-quadrant classification
- Actionable What-If Ops Intervention Simulator (picker & rider capacity scaling)
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SLA_TARGET_MIN = 12.0
STAGE_COLUMNS = ["pick_pack_min", "rider_wait_min", "transit_min", "total_delivery_min"]

# Benchmark healthy-store stage medians used to attribute primary excess delay
STAGE_BENCHMARKS_MIN = {
    "pick_pack_min": 2.5,
    "rider_wait_min": 1.6,
    "transit_min": 3.8,
}

SQL_STORE_SLA_SUMMARY = """
SELECT
    s.store_id,
    s.store_name,
    s.city,
    s.zone,
    s.picker_count,
    s.rider_pool_size,
    s.avg_radius_km,
    COUNT(o.order_id) AS total_orders,
    ROUND(AVG(o.pick_pack_min), 2) AS avg_pick_pack_min,
    ROUND(AVG(o.rider_wait_min), 2) AS avg_rider_wait_min,
    ROUND(AVG(o.transit_min), 2) AS avg_transit_min,
    ROUND(AVG(o.total_delivery_min), 2) AS avg_total_min,
    ROUND(AVG(o.sla_breach_flag) * 100.0, 2) AS sla_breach_pct,
    ROUND(SUM(o.order_value_inr), 2) AS total_gmv_inr
FROM orders o
JOIN stores s ON o.store_id = s.store_id
GROUP BY
    s.store_id, s.store_name, s.city, s.zone,
    s.picker_count, s.rider_pool_size, s.avg_radius_km
ORDER BY sla_breach_pct DESC;
"""

SQL_SKU_QUADRANT_BASE = """
SELECT
    k.sku_id,
    k.sku_name,
    k.category,
    k.unit_price_inr,
    k.unit_cost_inr,
    k.shelf_life_days,
    k.is_perishable,
    k.units_sold_60d,
    k.revenue_60d_inr,
    k.stockout_events_60d,
    k.stockout_lost_gmv_inr,
    k.spoilage_units_60d,
    k.spoilage_cost_inr,
    COUNT(o.order_id) AS fulfilled_orders_60d
FROM skus k
LEFT JOIN orders o ON k.sku_id = o.sku_id
GROUP BY
    k.sku_id, k.sku_name, k.category, k.unit_price_inr, k.unit_cost_inr,
    k.shelf_life_days, k.is_perishable, k.units_sold_60d, k.revenue_60d_inr,
    k.stockout_events_60d, k.stockout_lost_gmv_inr, k.spoilage_units_60d, k.spoilage_cost_inr
ORDER BY k.stockout_lost_gmv_inr DESC;
"""


def get_connection(db_path: Path | str) -> sqlite3.Connection:
    """Open a read-friendly SQLite connection."""
    return sqlite3.connect(str(db_path))


def _build_in_clause(column: str, values: Optional[Sequence[str]], params: List[Any]) -> Optional[str]:
    if not values:
        return None
    placeholders = ", ".join(["?"] * len(values))
    params.extend(values)
    return f"{column} IN ({placeholders})"


def load_filtered_orders(
    db_path: Path | str,
    zones: Optional[Sequence[str]] = None,
    weather_conditions: Optional[Sequence[str]] = None,
    time_windows: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load orders joined with store & SKU metadata from SQLite using parameterized filters."""
    where_clauses: List[str] = []
    params: List[Any] = []

    for clause in (
        _build_in_clause("s.zone", zones, params),
        _build_in_clause("o.weather_condition", weather_conditions, params),
        _build_in_clause("o.time_window", time_windows, params),
    ):
        if clause:
            where_clauses.append(clause)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    query = f"""
    SELECT
        o.order_id,
        o.order_ts,
        o.order_date,
        o.order_hour,
        o.day_of_week,
        o.time_window,
        o.store_id,
        s.store_name,
        s.city,
        s.zone,
        s.picker_count,
        s.rider_pool_size,
        o.sku_id,
        k.sku_name,
        k.category,
        o.quantity,
        o.order_value_inr,
        o.weather_condition,
        o.distance_km,
        o.pick_pack_min,
        o.rider_wait_min,
        o.transit_min,
        o.total_delivery_min,
        o.sla_breach_flag
    FROM orders o
    JOIN stores s ON o.store_id = s.store_id
    JOIN skus k ON o.sku_id = k.sku_id
    {where_sql}
    """
    with closing(get_connection(db_path)) as conn:
        return pd.read_sql_query(query, conn, params=params)


def load_stores(db_path: Path | str) -> pd.DataFrame:
    """Load the dark store dimension table from SQLite."""
    with closing(get_connection(db_path)) as conn:
        return pd.read_sql_query("SELECT * FROM stores ORDER BY store_id;", conn)


def load_skus(db_path: Path | str) -> pd.DataFrame:
    """Load the SKU table enriched with order counts via SQLite."""
    with closing(get_connection(db_path)) as conn:
        return pd.read_sql_query(SQL_SKU_QUADRANT_BASE, conn)


def compute_sla_stage_decomposition(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Mean, P50, P90, and share of total time for each delivery stage."""
    if orders_df.empty:
        return pd.DataFrame(
            columns=["stage_key", "stage_label", "mean_min", "p50_min", "p90_min", "share_of_total_pct"]
        )

    labels = {
        "pick_pack_min": "1. Pick & Pack",
        "rider_wait_min": "2. Rider Wait",
        "transit_min": "3. Last-Mile Transit",
        "total_delivery_min": "Total Delivery Time",
    }
    total_mean = float(orders_df["total_delivery_min"].mean())
    rows = []
    for col in STAGE_COLUMNS:
        series = orders_df[col]
        mean_val = float(series.mean())
        share = 100.0 if col == "total_delivery_min" else (mean_val / total_mean * 100.0 if total_mean > 0 else 0.0)
        rows.append({
            "stage_key": col,
            "stage_label": labels[col],
            "mean_min": round(mean_val, 2),
            "p50_min": round(float(series.quantile(0.50)), 2),
            "p90_min": round(float(series.quantile(0.90)), 2),
            "share_of_total_pct": round(share, 1),
        })
    return pd.DataFrame(rows)


def compute_store_sla_summary(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate P50, P90, stage averages, and SLA breach rate per dark store."""
    if orders_df.empty:
        return pd.DataFrame()

    grouped = (
        orders_df.groupby(["store_id", "store_name", "city", "zone"], as_index=False)
        .agg(
            total_orders=("order_id", "count"),
            gmv_inr=("order_value_inr", "sum"),
            pick_p50_min=("pick_pack_min", lambda s: float(s.quantile(0.50))),
            pick_p90_min=("pick_pack_min", lambda s: float(s.quantile(0.90))),
            wait_p50_min=("rider_wait_min", lambda s: float(s.quantile(0.50))),
            wait_p90_min=("rider_wait_min", lambda s: float(s.quantile(0.90))),
            transit_p50_min=("transit_min", lambda s: float(s.quantile(0.50))),
            transit_p90_min=("transit_min", lambda s: float(s.quantile(0.90))),
            total_p50_min=("total_delivery_min", lambda s: float(s.quantile(0.50))),
            total_p90_min=("total_delivery_min", lambda s: float(s.quantile(0.90))),
            sla_breach_rate_pct=("sla_breach_flag", lambda s: float(s.mean() * 100.0)),
            breached_orders=("sla_breach_flag", "sum"),
        )
    )
    numeric_cols = [c for c in grouped.columns if c.endswith("_min") or c.endswith("_pct") or c == "gmv_inr"]
    grouped[numeric_cols] = grouped[numeric_cols].round(2)
    return grouped.sort_values("sla_breach_rate_pct", ascending=False).reset_index(drop=True)


def compute_store_bottleneck_attribution(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Attribute each store's #1 operational bottleneck using excess P50/mean delay above healthy benchmarks."""
    if orders_df.empty:
        return pd.DataFrame()

    stage_labels = {
        "pick_pack_min": "Picker Understaffing (Pick & Pack)",
        "rider_wait_min": "Rider Dispatch Queue (Rider Wait)",
        "transit_min": "Transit & Weather Friction (Last-Mile)",
    }

    rows = []
    for (store_id, store_name, zone), grp in orders_df.groupby(["store_id", "store_name", "zone"]):
        excess = {}
        for col, bench in STAGE_BENCHMARKS_MIN.items():
            excess[col] = max(0.0, float(grp[col].quantile(0.50)) - bench)

        primary_col = max(excess, key=lambda k: excess[k])
        total_excess = sum(excess.values())
        primary_share = (excess[primary_col] / total_excess * 100.0) if total_excess > 0 else 0.0

        rows.append({
            "store_id": store_id,
            "store_name": store_name,
            "zone": zone,
            "total_orders": int(len(grp)),
            "sla_breach_rate_pct": round(float(grp["sla_breach_flag"].mean() * 100.0), 2),
            "total_p50_min": round(float(grp["total_delivery_min"].quantile(0.50)), 2),
            "total_p90_min": round(float(grp["total_delivery_min"].quantile(0.90)), 2),
            "pick_excess_min": round(excess["pick_pack_min"], 2),
            "wait_excess_min": round(excess["rider_wait_min"], 2),
            "transit_excess_min": round(excess["transit_min"], 2),
            "primary_bottleneck": stage_labels[primary_col] if total_excess > 0.2 else "Balanced / On-Target",
            "primary_excess_share_pct": round(primary_share, 1),
        })

    return pd.DataFrame(rows).sort_values("sla_breach_rate_pct", ascending=False).reset_index(drop=True)


def compute_store_hour_breach_matrix(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Return a pivot table of Store x Hour SLA breach rate (%)."""
    if orders_df.empty:
        return pd.DataFrame()

    agg = (
        orders_df.groupby(["store_name", "order_hour"], as_index=False)
        .agg(breach_pct=("sla_breach_flag", lambda s: round(float(s.mean() * 100.0), 1)))
    )
    matrix = agg.pivot(index="store_name", columns="order_hour", values="breach_pct").fillna(0.0)
    # Ensure all 0-23 hours appear cleanly in order
    for hr in range(24):
        if hr not in matrix.columns:
            matrix[hr] = 0.0
    matrix = matrix[sorted(matrix.columns)]
    return matrix


def classify_sku_inventory_quadrant(skus_df: pd.DataFrame) -> Tuple[pd.DataFrame, float, float]:
    """Classify SKUs into 4 Stockout Lost GMV vs. Spoilage Cost quadrants using median split."""
    if skus_df.empty:
        return skus_df.copy(), 0.0, 0.0

    df = skus_df.copy()
    stockout_thr = float(df["stockout_lost_gmv_inr"].median())
    spoilage_thr = float(df["spoilage_cost_inr"].median())

    def _label(row: pd.Series) -> str:
        high_stockout = row["stockout_lost_gmv_inr"] >= stockout_thr
        high_spoilage = row["spoilage_cost_inr"] >= spoilage_thr
        if high_stockout and high_spoilage:
            return "Critical Dual-Leak"
        if high_stockout and not high_spoilage:
            return "Under-Stocked Winners"
        if not high_stockout and high_spoilage:
            return "Over-Stocked Perishables"
        return "Healthy Balance"

    df["quadrant"] = df.apply(_label, axis=1)
    df["total_leak_inr"] = (df["stockout_lost_gmv_inr"] + df["spoilage_cost_inr"]).round(2)
    return df, round(stockout_thr, 2), round(spoilage_thr, 2)


def simulate_ops_intervention(
    df: pd.DataFrame,
    extra_pickers_pct: float = 0.0,
    extra_riders_pct: float = 0.0,
    sla_target_min: float = SLA_TARGET_MIN,
) -> Dict[str, Any]:
    """Simulate the SLA impact of adding picker capacity and rider pool capacity.

    Capacity scaling uses diminishing-returns elasticity:
    - Pick & Pack time scales inversely with (1 + 0.85 * extra_pickers_pct / 100),
      floored at 0.9 min physical shelf traversal minimum.
    - Rider Wait time scales inversely with (1 + 1.15 * extra_riders_pct / 100),
      floored at 0.35 min handoff minimum (queueing theory: utilization relief has super-linear wait drop).
    - Transit time remains unchanged by in-store staffing.
    - GMV protected assumes breached orders incur 18% churn/compensation value risk.
    """
    if df.empty:
        return {
            "total_orders": 0,
            "baseline_p50_min": 0.0,
            "projected_p50_min": 0.0,
            "baseline_p90_min": 0.0,
            "projected_p90_min": 0.0,
            "p90_reduction_min": 0.0,
            "baseline_breach_pct": 0.0,
            "projected_breach_pct": 0.0,
            "breach_reduction_pp": 0.0,
            "breach_relative_drop_pct": 0.0,
            "baseline_breached_orders": 0,
            "projected_breached_orders": 0,
            "orders_saved": 0,
            "gmv_protected_inr": 0.0,
        }

    pick_pct = max(0.0, float(extra_pickers_pct)) / 100.0
    rider_pct = max(0.0, float(extra_riders_pct)) / 100.0

    pick_factor = 1.0 / (1.0 + 0.85 * pick_pct)
    rider_factor = 1.0 / (1.0 + 1.15 * rider_pct)

    new_pick = np.maximum(0.90, df["pick_pack_min"].to_numpy() * pick_factor)
    new_wait = np.maximum(0.35, df["rider_wait_min"].to_numpy() * rider_factor)
    transit = df["transit_min"].to_numpy()

    baseline_total = df["total_delivery_min"].to_numpy()
    projected_total = new_pick + new_wait + transit

    baseline_breach = baseline_total > sla_target_min
    projected_breach = projected_total > sla_target_min

    baseline_breach_pct = float(baseline_breach.mean() * 100.0)
    projected_breach_pct = float(projected_breach.mean() * 100.0)
    breach_reduction_pp = baseline_breach_pct - projected_breach_pct
    rel_drop = (breach_reduction_pp / baseline_breach_pct * 100.0) if baseline_breach_pct > 0 else 0.0

    saved_mask = baseline_breach & (~projected_breach)
    orders_saved = int(saved_mask.sum())
    # Estimate 18% of order value protected from SLA-breach coupon/churn leakage
    gmv_protected = float(df.loc[saved_mask, "order_value_inr"].sum() * 0.18)

    baseline_p50 = float(np.quantile(baseline_total, 0.50))
    projected_p50 = float(np.quantile(projected_total, 0.50))
    baseline_p90 = float(np.quantile(baseline_total, 0.90))
    projected_p90 = float(np.quantile(projected_total, 0.90))

    return {
        "total_orders": int(len(df)),
        "baseline_p50_min": round(baseline_p50, 2),
        "projected_p50_min": round(projected_p50, 2),
        "baseline_p90_min": round(baseline_p90, 2),
        "projected_p90_min": round(projected_p90, 2),
        "p90_reduction_min": round(baseline_p90 - projected_p90, 2),
        "baseline_breach_pct": round(baseline_breach_pct, 2),
        "projected_breach_pct": round(projected_breach_pct, 2),
        "breach_reduction_pp": round(breach_reduction_pp, 2),
        "breach_relative_drop_pct": round(rel_drop, 1),
        "baseline_breached_orders": int(baseline_breach.sum()),
        "projected_breached_orders": int(projected_breach.sum()),
        "orders_saved": orders_saved,
        "gmv_protected_inr": round(gmv_protected, 2),
    }
