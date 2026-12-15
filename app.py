"""Streamlit Executive Dashboard: 10-Minute Delivery Dark-Store SLA & Rider Bottleneck Analyzer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics import (
    SLA_TARGET_MIN,
    SQL_SKU_QUADRANT_BASE,
    SQL_STORE_SLA_SUMMARY,
    classify_sku_inventory_quadrant,
    compute_sla_stage_decomposition,
    compute_store_bottleneck_attribution,
    compute_store_hour_breach_matrix,
    compute_store_sla_summary,
    load_filtered_orders,
    load_skus,
    load_stores,
    simulate_ops_intervention,
)
from src.data_generator import build_dataset

APP_ROOT = Path(__file__).resolve().parent
DATA_DIR = APP_ROOT / "data"
DB_PATH = DATA_DIR / "darkstore.db"

st.set_page_config(
    page_title="Dark-Store SLA & Rider Bottleneck Analyzer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #111827 0%, #0F172A 60%, #1E293B 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.94rem;
        color: #94A3B8;
        margin: 0;
    }
    .kpi-card {
        background: linear-gradient(180deg, #111827 0%, #0F172A 100%);
        border: 1px solid #1E293B;
        border-top: 3px solid #38BDF8;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        box-shadow: 0 4px 16px rgba(2, 6, 23, 0.45);
    }
    .kpi-card.warn {
        border-top-color: #F59E0B;
    }
    .kpi-card.danger {
        border-top-color: #F43F5E;
    }
    .kpi-card.success {
        border-top-color: #10B981;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.35rem;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.80rem;
        color: #CBD5E1;
        margin-top: 0.32rem;
    }
    .insight-box {
        background-color: #111827;
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin: 0.6rem 0 1rem 0;
        color: #E2E8F0;
        font-size: 0.91rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#0F172A",
    font=dict(color="#F8FAFC", family="sans-serif"),
    margin=dict(l=40, r=25, t=50, b=40),
)


def ensure_data_ready() -> None:
    if not DB_PATH.exists():
        build_dataset(DATA_DIR)


@st.cache_data(ttl=300)
def get_dimensions():
    stores = load_stores(DB_PATH)
    skus = load_skus(DB_PATH)
    return stores, skus


@st.cache_data(ttl=300)
def get_orders(zones: tuple[str, ...], weather: tuple[str, ...], windows: tuple[str, ...]) -> pd.DataFrame:
    return load_filtered_orders(
        DB_PATH,
        zones=list(zones) if zones else None,
        weather_conditions=list(weather) if weather else None,
        time_windows=list(windows) if windows else None,
    )


def render_kpi_card(label: str, value: str, delta: str, variant: str = "") -> None:
    css_class = f"kpi-card {variant}".strip()
    st.markdown(
        f"""
        <div class="{css_class}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_inr(amount: float) -> str:
    if amount >= 1e7:
        return f"₹{amount / 1e7:.2f} Cr"
    if amount >= 1e5:
        return f"₹{amount / 1e5:.2f} L"
    return f"₹{amount:,.0f}"


def main() -> None:
    ensure_data_ready()
    stores_df, skus_df = get_dimensions()

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">⚡ 10-Minute Dark-Store SLA & Rider Bottleneck Analyzer</div>
            <div class="hero-subtitle">
                End-to-end fulfillment telemetry across 6 city dark stores, 120 SKUs, and 60 days of 10-minute delivery operations.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Filters
    st.sidebar.header("🎛️ Operational Filters")
    all_zones = sorted(stores_df["zone"].unique().tolist())
    all_weather = ["Clear", "Light Rain", "Heavy Rain"]
    all_windows = ["Morning Peak", "Midday", "Evening Peak", "Late Night"]

    selected_zones = st.sidebar.multiselect("Dark Store Zone", all_zones, default=all_zones)
    selected_weather = st.sidebar.multiselect("Weather Condition", all_weather, default=all_weather)
    selected_windows = st.sidebar.multiselect("Time Window", all_windows, default=all_windows)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"**SLA Target:** ≤ {SLA_TARGET_MIN:.0f} min total delivery\n\n"
        "**Database:** `data/darkstore.db` (SQLite)"
    )

    if not selected_zones or not selected_weather or not selected_windows:
        st.warning("Please select at least one option in each sidebar filter to view analytics.")
        return

    orders_df = get_orders(tuple(selected_zones), tuple(selected_weather), tuple(selected_windows))
    if orders_df.empty:
        st.warning("No orders match the current filter selection.")
        return

    # Top KPI Strip
    total_orders = len(orders_df)
    breach_rate = float(orders_df["sla_breach_flag"].mean() * 100.0)
    breached_count = int(orders_df["sla_breach_flag"].sum())
    p50_total = float(orders_df["total_delivery_min"].quantile(0.50))
    p90_total = float(orders_df["total_delivery_min"].quantile(0.90))
    total_gmv = float(orders_df["order_value_inr"].sum())
    total_leak = float(skus_df["stockout_lost_gmv_inr"].sum() + skus_df["spoilage_cost_inr"].sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Fulfilled Orders", f"{total_orders:,}", f"GMV: {format_inr(total_gmv)}")
    with c2:
        variant = "danger" if breach_rate > 30 else ("warn" if breach_rate > 20 else "success")
        render_kpi_card("SLA Breach (>12m)", f"{breach_rate:.1f}%", f"{breached_count:,} late orders", variant)
    with c3:
        render_kpi_card("P50 Delivery Time", f"{p50_total:.2f} min", "Median customer experience", "success" if p50_total <= 10.5 else "warn")
    with c4:
        render_kpi_card("P90 Delivery Time", f"{p90_total:.2f} min", "Tail-latency stress (worst 10%)", "danger" if p90_total > 15 else "warn")
    with c5:
        render_kpi_card("60d Inventory Leak", format_inr(total_leak), "Stockout GMV + Spoilage Cost", "warn")

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 SLA Bottleneck Breakdown",
        "🔥 Peak & Weather Stress Map",
        "📦 Inventory & Spoilage Quadrant",
        "🧪 What-If Ops Simulator & Plain-English Guide",
    ])

    # ---------------- TAB 1: SLA Bottleneck Breakdown ----------------
    with tab1:
        stage_df = compute_sla_stage_decomposition(orders_df)
        store_summary = compute_store_sla_summary(orders_df)
        bottlenecks = compute_store_bottleneck_attribution(orders_df)

        col_left, col_right = st.columns([1.05, 1.25])

        with col_left:
            st.subheader("Stage-by-Stage Delivery Waterfall (Mean Minutes)")
            stages_only = stage_df[stage_df["stage_key"] != "total_delivery_min"]
            wf_fig = go.Figure(
                go.Waterfall(
                    name="Delivery Time",
                    orientation="v",
                    measure=["relative", "relative", "relative", "total"],
                    x=stages_only["stage_label"].tolist() + ["Total Delivery Time"],
                    y=stages_only["mean_min"].tolist() + [0],
                    text=[f"{v:.2f}m" for v in stages_only["mean_min"]] + [f"{stage_df.iloc[-1]['mean_min']:.2f}m"],
                    textposition="outside",
                    increasing={"marker": {"color": "#38BDF8"}},
                    totals={"marker": {"color": "#818CF8"}},
                    connector={"line": {"color": "#475569", "width": 1.5}},
                )
            )
            wf_fig.add_hline(
                y=SLA_TARGET_MIN,
                line_dash="dash",
                line_color="#F43F5E",
                annotation_text="12.0m SLA Threshold",
                annotation_position="top left",
            )
            wf_fig.update_layout(
                **PLOTLY_LAYOUT,
                height=390,
                yaxis_title="Minutes",
                showlegend=False,
            )
            st.plotly_chart(wf_fig, use_container_width=True)

        with col_right:
            st.subheader("Store Comparison: P50 (Median) vs. P90 (Tail Latency)")
            melted_stores = store_summary.melt(
                id_vars=["store_name", "sla_breach_rate_pct"],
                value_vars=["total_p50_min", "total_p90_min"],
                var_name="Percentile",
                value_name="Minutes",
            )
            melted_stores["Percentile"] = melted_stores["Percentile"].map({
                "total_p50_min": "P50 (Typical Order)",
                "total_p90_min": "P90 (90th Percentile Tail)",
            })
            bar_fig = px.bar(
                melted_stores,
                x="store_name",
                y="Minutes",
                color="Percentile",
                barmode="group",
                text_auto=".1f",
                color_discrete_map={
                    "P50 (Typical Order)": "#38BDF8",
                    "P90 (90th Percentile Tail)": "#F59E0B",
                },
            )
            bar_fig.add_hline(y=SLA_TARGET_MIN, line_dash="dash", line_color="#F43F5E")
            bar_fig.update_layout(
                **PLOTLY_LAYOUT,
                height=390,
                xaxis_title="",
                yaxis_title="Minutes",
                legend_title="",
            )
            bar_fig.update_xaxes(tickangle=-18)
            st.plotly_chart(bar_fig, use_container_width=True)

        st.subheader("Primary Bottleneck Attribution by Dark Store")
        st.markdown(
            "<div class='insight-box'>"
            "Each store's median stage duration is compared against healthy operational benchmarks "
            "(<b>Pick & Pack ≤ 2.5m</b>, <b>Rider Wait ≤ 1.6m</b>, <b>Transit ≤ 3.8m</b>) to pinpoint the #1 root cause."
            "</div>",
            unsafe_allow_html=True,
        )
        display_bn = bottlenecks[[
            "store_id", "store_name", "zone", "total_orders", "sla_breach_rate_pct",
            "total_p50_min", "total_p90_min", "pick_excess_min", "wait_excess_min",
            "transit_excess_min", "primary_bottleneck",
        ]].rename(columns={
            "store_id": "Store ID",
            "store_name": "Dark Store",
            "zone": "Zone",
            "total_orders": "Orders",
            "sla_breach_rate_pct": "SLA Breach %",
            "total_p50_min": "P50 (m)",
            "total_p90_min": "P90 (m)",
            "pick_excess_min": "Pick Excess (m)",
            "wait_excess_min": "Wait Excess (m)",
            "transit_excess_min": "Transit Excess (m)",
            "primary_bottleneck": "Primary Bottleneck",
        })
        st.dataframe(display_bn, use_container_width=True, hide_index=True)

    # ---------------- TAB 2: Peak & Weather Stress Map ----------------
    with tab2:
        st.subheader("Hour × Store SLA Breach Heatmap (% Orders > 12 Minutes)")
        matrix = compute_store_hour_breach_matrix(orders_df)
        hm_fig = px.imshow(
            matrix,
            labels=dict(x="Hour of Day (0–23)", y="Dark Store", color="Breach %"),
            x=[f"{h:02d}:00" for h in matrix.columns],
            y=matrix.index.tolist(),
            color_continuous_scale=["#0F172A", "#0284C7", "#F59E0B", "#EF4444"],
            aspect="auto",
            text_auto=".0f",
        )
        hm_fig.update_layout(**PLOTLY_LAYOUT, height=370)
        st.plotly_chart(hm_fig, use_container_width=True)

        col_w1, col_w2 = st.columns(2)
        with col_w1:
            st.subheader("Transit Time by Distance Bucket & Weather")
            dist_df = orders_df.copy()
            dist_df["distance_bucket"] = pd.cut(
                dist_df["distance_km"],
                bins=[0, 1.0, 1.75, 2.5, 5.0],
                labels=["< 1.0 km", "1.0–1.75 km", "1.75–2.5 km", "> 2.5 km"],
            )
            weather_dist = (
                dist_df.groupby(["distance_bucket", "weather_condition"], observed=False, as_index=False)
                .agg(avg_transit_min=("transit_min", "mean"), orders=("order_id", "count"))
            )
            line_fig = px.line(
                weather_dist,
                x="distance_bucket",
                y="avg_transit_min",
                color="weather_condition",
                markers=True,
                color_discrete_map={
                    "Clear": "#38BDF8",
                    "Light Rain": "#F59E0B",
                    "Heavy Rain": "#F43F5E",
                },
            )
            line_fig.update_layout(
                **PLOTLY_LAYOUT,
                height=340,
                xaxis_title="Delivery Radius Bucket",
                yaxis_title="Avg Transit Time (min)",
                legend_title="Weather",
            )
            st.plotly_chart(line_fig, use_container_width=True)

        with col_w2:
            st.subheader("Weather Impact on SLA Breach & Rider Wait")
            w_summary = (
                orders_df.groupby("weather_condition", as_index=False)
                .agg(
                    breach_pct=("sla_breach_flag", lambda s: round(float(s.mean() * 100), 1)),
                    avg_wait=("rider_wait_min", "mean"),
                    avg_transit=("transit_min", "mean"),
                )
            )
            w_bar = px.bar(
                w_summary,
                x="weather_condition",
                y=["avg_wait", "avg_transit"],
                barmode="stack",
                text_auto=".2f",
                color_discrete_map={"avg_wait": "#F59E0B", "avg_transit": "#38BDF8"},
            )
            w_bar.update_layout(
                **PLOTLY_LAYOUT,
                height=340,
                xaxis_title="Weather Condition",
                yaxis_title="Mean Minutes (Wait + Transit)",
                legend_title="Stage",
            )
            st.plotly_chart(w_bar, use_container_width=True)

    # ---------------- TAB 3: Inventory & Spoilage Quadrant ----------------
    with tab3:
        quad_df, stockout_thr, spoilage_thr = classify_sku_inventory_quadrant(skus_df)

        st.subheader("SKU Inventory Health: Stockout Lost GMV vs. Spoilage Waste (60 Days)")
        st.markdown(
            f"<div class='insight-box'>"
            f"Quadrant thresholds set at catalog medians — <b>Stockout Lost GMV ≥ ₹{stockout_thr:,.0f}</b> and "
            f"<b>Spoilage Cost ≥ ₹{spoilage_thr:,.0f}</b>. Focus replenishment automation on <b>Critical Dual-Leak</b> "
            f"and <b>Under-Stocked Winners</b>."
            f"</div>",
            unsafe_allow_html=True,
        )

        q_fig = px.scatter(
            quad_df,
            x="stockout_lost_gmv_inr",
            y="spoilage_cost_inr",
            color="quadrant",
            size="units_sold_60d",
            hover_name="sku_name",
            hover_data={
                "category": True,
                "shelf_life_days": True,
                "stockout_events_60d": True,
                "spoilage_units_60d": True,
                "units_sold_60d": True,
            },
            color_discrete_map={
                "Critical Dual-Leak": "#F43F5E",
                "Under-Stocked Winners": "#F59E0B",
                "Over-Stocked Perishables": "#A855F7",
                "Healthy Balance": "#10B981",
            },
        )
        q_fig.add_vline(x=stockout_thr, line_dash="dash", line_color="#64748B")
        q_fig.add_hline(y=spoilage_thr, line_dash="dash", line_color="#64748B")
        q_fig.update_layout(
            **PLOTLY_LAYOUT,
            height=440,
            xaxis_title="Stockout Lost GMV (₹, 60d)",
            yaxis_title="Spoilage Waste Cost (₹, 60d)",
            legend_title="Quadrant",
        )
        st.plotly_chart(q_fig, use_container_width=True)

        q_summary = (
            quad_df.groupby("quadrant", as_index=False)
            .agg(
                sku_count=("sku_id", "count"),
                stockout_lost_gmv=("stockout_lost_gmv_inr", "sum"),
                spoilage_cost=("spoilage_cost_inr", "sum"),
                total_leak=("total_leak_inr", "sum"),
            )
            .sort_values("total_leak", ascending=False)
        )
        col_q1, col_q2 = st.columns([1, 1.3])
        with col_q1:
            st.markdown("**Quadrant Financial Summary**")
            st.dataframe(q_summary.round(0), use_container_width=True, hide_index=True)
        with col_q2:
            st.markdown("**Top 10 Highest-Leak SKUs (Action List)**")
            top_leaks = quad_df.sort_values("total_leak_inr", ascending=False).head(10)[[
                "sku_name", "category", "quadrant", "stockout_lost_gmv_inr", "spoilage_cost_inr", "total_leak_inr"
            ]]
            st.dataframe(top_leaks, use_container_width=True, hide_index=True)

    # ---------------- TAB 4: What-If Ops Simulator & Plain-English Guide ----------------
    with tab4:
        st.subheader("🧪 What-If Staffing & Dispatch Capacity Simulator")
        st.write(
            "Adjust picker and rider capacity increases below to estimate how staffing fixes reduce tail latency (P90), "
            "SLA breaches (>12 min), and churn/compensation GMV risk across the currently filtered orders."
        )

        s_col1, s_col2 = st.columns(2)
        with s_col1:
            extra_pickers = st.slider("Add Dark-Store Pickers (%)", min_value=0, max_value=60, value=25, step=5)
        with s_col2:
            extra_riders = st.slider("Add Delivery Rider Pool (%)", min_value=0, max_value=60, value=20, step=5)

        sim = simulate_ops_intervention(orders_df, extra_pickers_pct=extra_pickers, extra_riders_pct=extra_riders)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card(
                "Projected P90 Time",
                f"{sim['projected_p90_min']:.2f} min",
                f"Down {sim['p90_reduction_min']:.2f}m from {sim['baseline_p90_min']:.2f}m",
                "success",
            )
        with m2:
            render_kpi_card(
                "Projected SLA Breach",
                f"{sim['projected_breach_pct']:.1f}%",
                f"-{sim['breach_reduction_pp']:.1f} pp ({sim['breach_relative_drop_pct']:.1f}% relative drop)",
                "success",
            )
        with m3:
            render_kpi_card(
                "Late Orders Eliminated",
                f"{sim['orders_saved']:,}",
                f"Out of {sim['baseline_breached_orders']:,} breached orders",
                "success",
            )
        with m4:
            render_kpi_card(
                "Estimated GMV Protected",
                format_inr(sim["gmv_protected_inr"]),
                "At 18% breach coupon/churn risk",
                "success",
            )

        comp_df = pd.DataFrame({
            "Scenario": ["Baseline", "Baseline", "With Staffing Fix", "With Staffing Fix"],
            "Metric": ["P50 Delivery (min)", "P90 Delivery (min)", "P50 Delivery (min)", "P90 Delivery (min)"],
            "Minutes": [sim["baseline_p50_min"], sim["baseline_p90_min"], sim["projected_p50_min"], sim["projected_p90_min"]],
        })
        sim_fig = px.bar(
            comp_df,
            x="Metric",
            y="Minutes",
            color="Scenario",
            barmode="group",
            text_auto=".2f",
            color_discrete_map={"Baseline": "#64748B", "With Staffing Fix": "#10B981"},
        )
        sim_fig.add_hline(y=SLA_TARGET_MIN, line_dash="dash", line_color="#F43F5E", annotation_text="12m SLA")
        sim_fig.update_layout(**PLOTLY_LAYOUT, height=340, xaxis_title="", yaxis_title="Minutes")
        st.plotly_chart(sim_fig, use_container_width=True)

        st.markdown("---")
        st.subheader("📘 Plain-English Guide: P50 vs. P90 & SQL Logic")
        g1, g2 = st.columns(2)
        with g1:
            st.markdown(
                """
                **Why P50 and P90 matter more than Average (Mean):**
                - **P50 (Median):** Half of customers get their order faster than this time, and half wait longer. It measures the *typical* promise (e.g., ~10 minutes).
                - **P90 (90th Percentile):** 9 out of 10 orders arrive within this time, while the slowest 10% wait longer. Averages hide angry customers; **P90 exposes peak-hour collapses**.
                - **Stage Decomposition:** Splitting delivery into `Pick & Pack + Rider Wait + Transit` proves *who* caused the delay—warehouse staff, rider shortage, or monsoon traffic.
                """
            )
        with g2:
            st.markdown("**Core SQLite Queries Powering This Dashboard**")
            with st.expander("View Store SLA Aggregation SQL"):
                st.code(SQL_STORE_SLA_SUMMARY.strip(), language="sql")
            with st.expander("View SKU Stockout & Spoilage Join SQL"):
                st.code(SQL_SKU_QUADRANT_BASE.strip(), language="sql")


if __name__ == "__main__":
    main()
