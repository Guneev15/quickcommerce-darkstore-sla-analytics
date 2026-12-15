"""Streamlit Dashboard: Dark-Store Delivery SLA Analysis."""

from __future__ import annotations

from pathlib import Path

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
    page_title="Dark-Store SLA Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #FFFFFF;
        color: #111827;
    }
    section[data-testid="stSidebar"] {
        background-color: #F9FAFB;
        border-right: 1px solid #E5E7EB;
    }
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .page-header {
        padding-bottom: 0.9rem;
        margin-bottom: 1.15rem;
        border-bottom: 1px solid #E5E7EB;
    }
    .page-header h1 {
        font-size: 1.6rem;
        font-weight: 600;
        color: #111827;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.02em;
        line-height: 1.25;
    }
    .page-header p {
        font-size: 0.92rem;
        color: #6B7280;
        margin: 0;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        display: flex;
        flex-direction: row;
        gap: 1.75rem;
        border-bottom: 1px solid #E5E7EB;
        padding-bottom: 0;
        margin-bottom: 1.35rem;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label {
        margin: 0 !important;
        padding: 0.5rem 0.1rem 0.65rem 0.1rem !important;
        border-bottom: 2px solid transparent;
        margin-bottom: -1px !important;
        cursor: pointer;
        transition: color 0.15s ease, border-color 0.15s ease;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label p {
        font-size: 0.92rem !important;
        font-weight: 500 !important;
        color: #6B7280 !important;
        margin: 0 !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover p {
        color: #111827 !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
        border-bottom: 2px solid #2563EB !important;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {
        color: #111827 !important;
        font-weight: 600 !important;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        padding: 0.9rem 1rem;
    }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #6B7280;
        margin-bottom: 0.35rem;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.52rem;
        font-weight: 600;
        color: #111827;
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
    }
    .kpi-delta {
        font-size: 0.80rem;
        color: #6B7280;
        margin-top: 0.35rem;
        font-variant-numeric: tabular-nums;
    }
    .kpi-delta.danger {
        color: #DC2626;
    }
    .kpi-delta.success {
        color: #059669;
    }
    .kpi-delta.accent {
        color: #2563EB;
    }
    .note-callout {
        background-color: #F9FAFB;
        border: 1px solid #E5E7EB;
        border-left: 3px solid #2563EB;
        border-radius: 6px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0 1.1rem 0;
        color: #374151;
        font-size: 0.9rem;
    }
    .section-heading {
        font-size: 1.05rem;
        font-weight: 600;
        color: #111827;
        margin: 0.25rem 0 0.65rem 0;
    }
    .spacer-md {
        height: 1.1rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FFFFFF",
    font=dict(color="#111827", family="sans-serif", size=12),
    margin=dict(l=40, r=24, t=40, b=40),
    xaxis=dict(showgrid=False, linecolor="#E5E7EB", tickfont=dict(color="#6B7280")),
    yaxis=dict(gridcolor="#F3F4F6", zerolinecolor="#E5E7EB", tickfont=dict(color="#6B7280")),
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


def render_kpi_card(label: str, value: str, delta: str, delta_tone: str = "") -> None:
    delta_cls = f"kpi-delta {delta_tone}".strip()
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="{delta_cls}">{delta}</div>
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
        <div class="page-header">
            <h1>Dark-Store Delivery SLA Analysis</h1>
            <p>Fulfillment latency, stage bottlenecks, and inventory losses across 6 dark stores and 120 SKUs over 60 days.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Filters
    st.sidebar.header("Filters")
    all_zones = sorted(stores_df["zone"].unique().tolist())
    all_weather = ["Clear", "Light Rain", "Heavy Rain"]
    all_windows = ["Morning Peak", "Midday", "Evening Peak", "Late Night"]

    selected_zones = st.sidebar.multiselect("Dark Store Zone", all_zones, default=all_zones)
    selected_weather = st.sidebar.multiselect("Weather Condition", all_weather, default=all_weather)
    selected_windows = st.sidebar.multiselect("Time Window", all_windows, default=all_windows)

    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"SLA Threshold: <= {SLA_TARGET_MIN:.0f} min total delivery\n\n"
        "Source: `data/darkstore.db`"
    )

    if not selected_zones or not selected_weather or not selected_windows:
        st.warning("Select at least one option in each sidebar filter to view results.")
        return

    orders_df = get_orders(tuple(selected_zones), tuple(selected_weather), tuple(selected_windows))
    if orders_df.empty:
        st.warning("No orders match the current filter selection.")
        return

    # Top Navigation (renders only the active view)
    active_view = st.radio(
        "Navigation",
        ["Overview", "Time & Weather", "Inventory & What-If", "Notes"],
        horizontal=True,
        label_visibility="collapsed",
    )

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
        tone = "danger" if breach_rate > 25 else "success"
        render_kpi_card("SLA Breach (>12m)", f"{breach_rate:.1f}%", f"{breached_count:,} late orders", tone)
    with c3:
        render_kpi_card("P50 Delivery Time", f"{p50_total:.2f} min", "Median order time", "success" if p50_total <= 10.5 else "")
    with c4:
        render_kpi_card("P90 Delivery Time", f"{p90_total:.2f} min", "Slowest 10% threshold", "danger" if p90_total > 14 else "")
    with c5:
        render_kpi_card("60d Inventory Leak", format_inr(total_leak), "Stockout GMV + Spoilage")

    st.markdown("<div class='spacer-md'></div>", unsafe_allow_html=True)

    # ---------------- VIEW 1: Overview ----------------
    if active_view == "Overview":
        stage_df = compute_sla_stage_decomposition(orders_df)
        store_summary = compute_store_sla_summary(orders_df)
        bottlenecks = compute_store_bottleneck_attribution(orders_df)

        col_left, col_right = st.columns([1.05, 1.25], gap="large")

        with col_left:
            st.markdown("<div class='section-heading'>Stage-by-Stage Delivery Waterfall (Mean Minutes)</div>", unsafe_allow_html=True)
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
                    increasing={"marker": {"color": "#1F2937"}},
                    totals={"marker": {"color": "#2563EB"}},
                    connector={"line": {"color": "#CBD5E1", "width": 1.2}},
                )
            )
            wf_fig.add_hline(
                y=SLA_TARGET_MIN,
                line_dash="dash",
                line_color="#DC2626",
                annotation_text="12.0m SLA Threshold",
                annotation_position="top left",
                annotation_font_color="#DC2626",
            )
            wf_fig.update_layout(
                **PLOTLY_LAYOUT,
                height=380,
                yaxis_title="Minutes",
                showlegend=False,
            )
            st.plotly_chart(wf_fig, use_container_width=True)

        with col_right:
            st.markdown("<div class='section-heading'>Store Comparison: P50 (Median) vs. P90 (Tail Latency)</div>", unsafe_allow_html=True)
            melted_stores = store_summary.melt(
                id_vars=["store_name", "sla_breach_rate_pct"],
                value_vars=["total_p50_min", "total_p90_min"],
                var_name="Percentile",
                value_name="Minutes",
            )
            melted_stores["Percentile"] = melted_stores["Percentile"].map({
                "total_p50_min": "P50 (Median)",
                "total_p90_min": "P90 (90th Percentile)",
            })
            bar_fig = px.bar(
                melted_stores,
                x="store_name",
                y="Minutes",
                color="Percentile",
                barmode="group",
                text_auto=".1f",
                color_discrete_map={
                    "P50 (Median)": "#94A3B8",
                    "P90 (90th Percentile)": "#2563EB",
                },
            )
            bar_fig.add_hline(y=SLA_TARGET_MIN, line_dash="dash", line_color="#DC2626")
            bar_fig.update_layout(
                **PLOTLY_LAYOUT,
                height=380,
                xaxis_title="",
                yaxis_title="Minutes",
                legend_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            bar_fig.update_xaxes(tickangle=-16)
            st.plotly_chart(bar_fig, use_container_width=True)

        st.markdown("<div class='spacer-md'></div>", unsafe_allow_html=True)
        st.markdown("<div class='section-heading'>Primary Bottleneck by Dark Store</div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='note-callout'>"
            "Each store's median stage duration is compared against healthy operational benchmarks "
            "(<strong>Pick &amp; Pack &lt;= 2.5m</strong>, <strong>Rider Wait &lt;= 1.6m</strong>, <strong>Transit &lt;= 3.8m</strong>) "
            "to identify the primary source of delay."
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

    # ---------------- VIEW 2: Time & Weather ----------------
    elif active_view == "Time & Weather":
        st.markdown("<div class='section-heading'>Hour x Store SLA Breach Rate (% Orders &gt; 12 Minutes)</div>", unsafe_allow_html=True)
        matrix = compute_store_hour_breach_matrix(orders_df)
        hm_fig = px.imshow(
            matrix,
            labels=dict(x="Hour of Day (00-23)", y="Dark Store", color="Breach %"),
            x=[f"{h:02d}:00" for h in matrix.columns],
            y=matrix.index.tolist(),
            color_continuous_scale=["#F9FAFB", "#DBEAFE", "#2563EB", "#DC2626"],
            aspect="auto",
            text_auto=".0f",
        )
        hm_fig.update_layout(
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(color="#111827", family="sans-serif", size=12),
            margin=dict(l=40, r=24, t=24, b=40),
            height=360,
        )
        st.plotly_chart(hm_fig, use_container_width=True)

        st.markdown("<div class='spacer-md'></div>", unsafe_allow_html=True)
        col_w1, col_w2 = st.columns(2, gap="large")
        with col_w1:
            st.markdown("<div class='section-heading'>Transit Time by Distance Bucket & Weather</div>", unsafe_allow_html=True)
            dist_df = orders_df.copy()
            dist_df["distance_bucket"] = pd.cut(
                dist_df["distance_km"],
                bins=[0, 1.0, 1.75, 2.5, 5.0],
                labels=["< 1.0 km", "1.0-1.75 km", "1.75-2.5 km", "> 2.5 km"],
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
                    "Clear": "#94A3B8",
                    "Light Rain": "#2563EB",
                    "Heavy Rain": "#DC2626",
                },
            )
            line_fig.update_layout(
                **PLOTLY_LAYOUT,
                height=340,
                xaxis_title="Delivery Radius Bucket",
                yaxis_title="Avg Transit Time (min)",
                legend_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(line_fig, use_container_width=True)

        with col_w2:
            st.markdown("<div class='section-heading'>Weather Impact on Rider Wait & Transit</div>", unsafe_allow_html=True)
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
                color_discrete_map={"avg_wait": "#94A3B8", "avg_transit": "#1F2937"},
            )
            w_bar.update_layout(
                **PLOTLY_LAYOUT,
                height=340,
                xaxis_title="Weather Condition",
                yaxis_title="Mean Minutes (Wait + Transit)",
                legend_title="",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(w_bar, use_container_width=True)

    # ---------------- VIEW 3: Inventory & What-If ----------------
    elif active_view == "Inventory & What-If":
        quad_df, stockout_thr, spoilage_thr = classify_sku_inventory_quadrant(skus_df)

        st.markdown("<div class='section-heading'>SKU Inventory Health: Stockout Lost GMV vs. Spoilage Waste (60 Days)</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='note-callout'>"
            f"Quadrant thresholds set at catalog medians: <strong>Stockout Lost GMV &gt;= ₹{stockout_thr:,.0f}</strong> and "
            f"<strong>Spoilage Cost &gt;= ₹{spoilage_thr:,.0f}</strong>. Prioritize replenishment fixes on "
            f"<strong>Critical Dual-Leak</strong> and <strong>Under-Stocked Winners</strong>."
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
                "Critical Dual-Leak": "#DC2626",
                "Under-Stocked Winners": "#2563EB",
                "Over-Stocked Perishables": "#1F2937",
                "Healthy Balance": "#94A3B8",
            },
        )
        q_fig.add_vline(x=stockout_thr, line_dash="dash", line_color="#9CA3AF")
        q_fig.add_hline(y=spoilage_thr, line_dash="dash", line_color="#9CA3AF")
        q_fig.update_layout(
            **PLOTLY_LAYOUT,
            height=420,
            xaxis_title="Stockout Lost GMV (INR, 60d)",
            yaxis_title="Spoilage Waste Cost (INR, 60d)",
            legend_title="",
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
        col_q1, col_q2 = st.columns([1, 1.3], gap="large")
        with col_q1:
            st.markdown("<div class='section-heading'>Quadrant Financial Summary</div>", unsafe_allow_html=True)
            st.dataframe(q_summary.round(0), use_container_width=True, hide_index=True)
        with col_q2:
            st.markdown("<div class='section-heading'>Top 10 Highest-Leak SKUs</div>", unsafe_allow_html=True)
            top_leaks = quad_df.sort_values("total_leak_inr", ascending=False).head(10)[[
                "sku_name", "category", "quadrant", "stockout_lost_gmv_inr", "spoilage_cost_inr", "total_leak_inr"
            ]]
            st.dataframe(top_leaks, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("<div class='section-heading'>Staffing & Dispatch Capacity What-If Simulation</div>", unsafe_allow_html=True)
        st.caption(
            "Adjust picker and rider capacity increases to estimate impacts on tail latency (P90), "
            "SLA breaches (>12 min), and churn/compensation GMV risk across the filtered orders."
        )

        s_col1, s_col2 = st.columns(2, gap="large")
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
                f"-{sim['breach_reduction_pp']:.1f} pp ({sim['breach_relative_drop_pct']:.1f}% relative)",
                "success",
            )
        with m3:
            render_kpi_card(
                "Late Orders Eliminated",
                f"{sim['orders_saved']:,}",
                f"Out of {sim['baseline_breached_orders']:,} breached",
                "accent",
            )
        with m4:
            render_kpi_card(
                "Estimated GMV Protected",
                format_inr(sim["gmv_protected_inr"]),
                "At 18% breach churn/coupon risk",
                "success",
            )

        st.markdown("<div class='spacer-md'></div>", unsafe_allow_html=True)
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
            color_discrete_map={"Baseline": "#94A3B8", "With Staffing Fix": "#2563EB"},
        )
        sim_fig.add_hline(y=SLA_TARGET_MIN, line_dash="dash", line_color="#DC2626", annotation_text="12m SLA")
        sim_fig.update_layout(
            **PLOTLY_LAYOUT,
            height=330,
            xaxis_title="",
            yaxis_title="Minutes",
            legend_title="",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(sim_fig, use_container_width=True)

    # ---------------- VIEW 4: Notes ----------------
    else:
        st.markdown("<div class='section-heading'>Methodology & Metric Definitions</div>", unsafe_allow_html=True)
        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown(
                """
                **Why P50 and P90 matter more than Average (Mean):**
                - **P50 (Median):** Half of customers receive their order faster than this time, and half wait longer. It measures the typical customer promise.
                - **P90 (90th Percentile):** 9 out of 10 orders arrive within this threshold, while the slowest 10% wait longer. Averages hide tail failures; P90 exposes peak-hour strain.
                - **Stage Decomposition:** Splitting total time into `Pick & Pack + Rider Wait + Transit` isolates whether delays come from indoor picking, rider dispatch queues, or street transit.
                """
            )
            st.markdown(
                """
                **What-If Capacity Assumptions:**
                - Staffing additions follow diminishing returns (`1 / (1 + 0.85 * pct)`) with physical floors (`0.90 min` pick & pack, `0.35 min` rider handoff).
                - Street transit time remains unchanged when adding indoor pickers or dispatch riders.
                """
            )
        with g2:
            st.markdown("**Core SQLite Queries**")
            with st.expander("Store SLA Aggregation SQL", expanded=True):
                st.code(SQL_STORE_SLA_SUMMARY.strip(), language="sql")
            with st.expander("SKU Stockout & Spoilage Join SQL"):
                st.code(SQL_SKU_QUADRANT_BASE.strip(), language="sql")


if __name__ == "__main__":
    main()
