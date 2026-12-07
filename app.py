"""Interactive E-Commerce Profitability & Management Decision Support App."""

from __future__ import annotations

import hashlib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    REQUIRED_COLUMNS,
    DatasetValidationError,
    ScenarioParams,
    compute_kpis,
    generate_management_insights,
    goal_seek,
    load_and_clean_csv,
    rank_interventions,
    simulate_scenario,
    summarize_by_dimension,
)

st.set_page_config(
    page_title="E-Commerce Profitability & Decision Support",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _clear_session_data() -> None:
    """Clear session-specific dataset state when upload is removed or replaced."""
    for key in ("uploaded_df", "quality_report", "uploaded_file_sig"):
        st.session_state.pop(key, None)


def _fmt_inr(value: float) -> str:
    return f"₹{value:,.0f}"


def _build_waterfall(kpis: dict[str, float], title: str) -> go.Figure:
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=[
                "absolute",
                "relative",
                "total",
                "relative",
                "total",
                "relative",
                "relative",
                "relative",
                "total",
            ],
            x=[
                "Gross Sales",
                "Discounts",
                "Billed Net Sales",
                "Refunds (Returns)",
                "Kept Revenue",
                "COGS",
                "Delivery Cost",
                "Return Handling",
                "Contribution Profit",
            ],
            y=[
                kpis["gross_sales"],
                -kpis["discount_amount"],
                0,
                -kpis["refunded_sales"],
                0,
                -kpis["cogs"],
                -kpis["delivery_cost"],
                -kpis["return_handling_cost"],
                0,
            ],
            text=[
                _fmt_inr(kpis["gross_sales"]),
                _fmt_inr(-kpis["discount_amount"]),
                _fmt_inr(kpis["net_sales"]),
                _fmt_inr(-kpis["refunded_sales"]),
                _fmt_inr(kpis["kept_revenue"]),
                _fmt_inr(-kpis["cogs"]),
                _fmt_inr(-kpis["delivery_cost"]),
                _fmt_inr(-kpis["return_handling_cost"]),
                _fmt_inr(kpis["contribution_profit"]),
            ],
            textposition="outside",
            connector={"line": {"color": "#94a3b8"}},
            decreasing={"marker": {"color": "#ef4444"}},
            increasing={"marker": {"color": "#22c55e"}},
            totals={"marker": {"color": "#2563eb"}},
        )
    )
    fig.update_layout(
        title=title,
        yaxis_title="Amount (INR)",
        height=440,
        margin=dict(t=50, b=30, l=20, r=20),
        showlegend=False,
    )
    return fig


def main() -> None:
    st.title("E-Commerce Profitability & Management Decision Support")
    st.caption(
        "Interactive diagnostic analytics, P&L reconciliation, what-if simulation, "
        "and goal-seeking for management decision support."
    )

    st.info(
        "**Privacy Notice:** This is a public classroom application. Do not upload "
        "confidential, proprietary, or personal customer data. Uploaded files are "
        "processed strictly in server memory for your current session only and are "
        "not saved to disk or shared across sessions."
    )

    with st.sidebar:
        st.header("1. Upload Dataset")
        uploaded_file = st.file_uploader(
            "Upload order-level CSV file",
            type=["csv"],
            help="Upload any compatible CSV containing the required order, cost, return, and delivery columns.",
        )

        if uploaded_file is None:
            _clear_session_data()
        else:
            raw_bytes = uploaded_file.getvalue()
            file_sig = (uploaded_file.name, len(raw_bytes), hashlib.sha256(raw_bytes).hexdigest())
            if st.session_state.get("uploaded_file_sig") != file_sig:
                _clear_session_data()
                try:
                    df_clean, report = load_and_clean_csv(raw_bytes)
                    st.session_state["uploaded_df"] = df_clean
                    st.session_state["quality_report"] = report
                    st.session_state["uploaded_file_sig"] = file_sig
                except DatasetValidationError as exc:
                    st.error(f"Invalid CSV dataset: {exc}")
                    st.stop()

    if "uploaded_df" not in st.session_state:
        st.warning("No dataset uploaded yet. Please upload a compatible CSV file in the sidebar to begin.")
        with st.expander("Required CSV Columns"):
            st.write(", ".join(f"`{c}`" for c in REQUIRED_COLUMNS))
        st.stop()

    df: pd.DataFrame = st.session_state["uploaded_df"]
    report = st.session_state["quality_report"]

    # Sidebar Filters
    with st.sidebar:
        st.header("2. Segment Filters")
        min_date = report.date_min.date()
        max_date = report.date_max.date()
        if min_date == max_date:
            date_range = (min_date, max_date)
            st.caption(f"Order Date: {min_date}")
        else:
            selected_dates = st.date_input(
                "Order Date Range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
            )
            if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
                date_range = selected_dates
            else:
                date_range = (min_date, max_date)

        categories = sorted(df["Category"].dropna().unique().tolist())
        sel_categories = st.multiselect("Category", categories, default=categories)

        campaigns = sorted(df["Campaign"].dropna().unique().tolist())
        sel_campaigns = st.multiselect("Campaign", campaigns, default=campaigns)

        channels = sorted(df["Sales_Channel"].dropna().unique().tolist())
        sel_channels = st.multiselect("Sales Channel", channels, default=channels)

        cities = sorted(df["City"].dropna().unique().tolist())
        sel_cities = st.multiselect("City", cities, default=cities)

        ret_filter = st.radio("Return Status", ["All Orders", "Not Returned Only", "Returned Only"])

    mask = (
        (df["Order_Date_dt"].dt.date >= date_range[0])
        & (df["Order_Date_dt"].dt.date <= date_range[1])
        & (df["Category"].isin(sel_categories))
        & (df["Campaign"].isin(sel_campaigns))
        & (df["Sales_Channel"].isin(sel_channels))
        & (df["City"].isin(sel_cities))
    )
    if ret_filter == "Not Returned Only":
        mask &= ~df["Is_Returned"]
    elif ret_filter == "Returned Only":
        mask &= df["Is_Returned"]

    filtered_df = df.loc[mask].copy()

    if filtered_df.empty:
        st.warning("No orders match the current filter selection. Please adjust the sidebar filters.")
        st.stop()

    kpis = compute_kpis(filtered_df)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Executive Overview & P&L",
            "Diagnostics & Management Insights",
            "What-If & Goal-Seeking",
            "Managerial Decision Support",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Executive Overview & P&L Reconciliation
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Key Performance Indicators (Actual Historical Baseline)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Orders", f"{int(kpis['orders']):,}", f"{int(kpis['units']):,} units")
        c2.metric("Gross Sales", _fmt_inr(kpis["gross_sales"]), f"Avg Disc: {kpis['avg_discount_pct']:.1f}%")
        c3.metric("Billed Net Sales", _fmt_inr(kpis["net_sales"]), f"Refunded: {_fmt_inr(kpis['refunded_sales'])}")
        c4.metric("Kept (Realized) Revenue", _fmt_inr(kpis["kept_revenue"]))

        c5, c6, c7, c8 = st.columns(4)
        c5.metric(
            "Contribution Profit",
            _fmt_inr(kpis["contribution_profit"]),
            f"{kpis['loss_making_orders_pct']:.1f}% loss-making orders",
            delta_color="inverse",
        )
        c6.metric(
            "Profit Margin (Kept Rev)",
            f"{kpis['margin_kept_pct']:.2f}%",
            f"Net Sales Margin: {kpis['margin_net_pct']:.2f}%",
        )
        c7.metric("Return Rate", f"{kpis['return_rate_pct']:.2f}%", f"Handling: {_fmt_inr(kpis['return_handling_cost'])}")
        rating_str = f"{kpis['avg_rating']:.2f} / 5.0" if pd.notna(kpis["avg_rating"]) else "N/A"
        c8.metric("Avg Customer Rating", rating_str, f"Late Delivery: {kpis['late_delivery_rate_pct']:.1f}%")

        st.plotly_chart(_build_waterfall(kpis, "Profitability Waterfall: Gross Sales to Contribution Profit"), width="stretch")

        daily = (
            filtered_df.groupby(filtered_df["Order_Date_dt"].dt.date)
            .agg(Net_Sales_INR=("Net_Sales_INR", "sum"), Kept_Revenue_INR=("Kept_Revenue_INR", "sum"), Contribution_Profit_INR=("Contribution_Profit_INR", "sum"))
            .reset_index()
            .rename(columns={"Order_Date_dt": "Order_Date"})
        )
        fig_daily = px.line(
            daily,
            x="Order_Date",
            y=["Net_Sales_INR", "Kept_Revenue_INR", "Contribution_Profit_INR"],
            title="Daily Revenue & Contribution Profit Trend",
            labels={"value": "Amount (INR)", "variable": "Metric", "Order_Date": "Date"},
        )
        fig_daily.update_layout(height=360, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_daily, width="stretch")

        with st.expander("Financial Definitions & Accounting Reconciliation"):
            st.markdown(
                f"""
- **Gross Sales** = $\\sum (\\text{{Units}} \\times \\text{{List Price}})$
- **Billed Net Sales** = Gross Sales less Discounts (`Net_Sales_INR`)
- **Kept (Realized) Revenue** = `Net_Sales_INR` for non-returned orders, and `0` for returned orders (full refund assumed)
- **COGS** = $\\sum (\\text{{Units}} \\times \\text{{Unit Cost}})$ (incurred on all shipped orders)
- **Contribution Profit** = $\\text{{Kept Revenue}} - \\text{{COGS}} - \\text{{Delivery Cost}} - \\text{{Return Handling Cost}}$
- **Primary Profit Margin Denominator**: **Kept (Realized) Revenue** (`Contribution Profit / Kept Revenue`), with **Billed Net Sales Margin** (`Contribution Profit / Net Sales`) also reported for comparison.
- **Reconciliation Check**: Maximum absolute difference between dataset `Contribution_Profit_INR` and the reconciled formula across all {report.clean_rows:,} cleaned rows is **₹{report.reconciliation_max_abs_diff_inr:.6f}**.
                """
            )

        with st.expander("Data Quality & Cleaning Summary"):
            st.markdown(
                f"""
- **Raw rows uploaded**: {report.raw_rows:,} | **Valid rows retained**: {report.clean_rows:,}
- **Invalid rows removed**: {report.invalid_rows_removed:,} | **Duplicate Order IDs removed**: {report.duplicate_order_ids_removed:,}
- **City aliases standardized** (e.g., `Bangalore` → `Bengaluru`): {report.city_aliases_standardized:,}
- **Missing `Customer_Rating` values** (kept as `NaN`, excluded from rating averages): {report.missing_customer_ratings:,}
- **Non-returned orders with blank `Return_Reason`** (labeled `Not Returned`): {report.missing_return_reasons_non_returned:,}
- **Returned orders with blank `Return_Reason`** (labeled `Unspecified`): {report.missing_return_reasons_returned:,}
                """
            )

    # ------------------------------------------------------------------
    # TAB 2: Diagnostics & Management Insights
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Management Insights")
        insights = generate_management_insights(filtered_df)
        for item in insights:
            if item["severity"] == "critical":
                st.error(f"**{item['title']}** — {item['detail']}")
            elif item["severity"] == "warning":
                st.warning(f"**{item['title']}** — {item['detail']}")
            else:
                st.info(f"**{item['title']}** — {item['detail']}")

        st.divider()
        st.subheader("Segment Profitability Breakdown")
        dim = st.selectbox(
            "Analyze profitability by dimension",
            ["Campaign", "Category", "Sales_Channel", "City", "Product"],
        )
        seg_df = summarize_by_dimension(filtered_df, dim)

        col_a, col_b = st.columns(2)
        with col_a:
            fig_prof = px.bar(
                seg_df,
                x=dim,
                y="Contribution_Profit_INR",
                color="Margin_Kept_Pct",
                color_continuous_scale="RdYlGn",
                title=f"Contribution Profit & Kept Margin (%) by {dim}",
                labels={"Contribution_Profit_INR": "Contribution Profit (INR)", "Margin_Kept_Pct": "Kept Margin %"},
            )
            fig_prof.update_layout(height=380)
            st.plotly_chart(fig_prof, width="stretch")

        with col_b:
            fig_ret = px.bar(
                seg_df.sort_values("Return_Rate_Pct", ascending=False),
                x=dim,
                y="Return_Rate_Pct",
                color="Avg_Discount_Pct",
                color_continuous_scale="OrRd",
                title=f"Return Rate (%) & Avg Discount (%) by {dim}",
                labels={"Return_Rate_Pct": "Return Rate (%)", "Avg_Discount_Pct": "Avg Discount %"},
            )
            fig_ret.update_layout(height=380)
            st.plotly_chart(fig_ret, width="stretch")

        st.dataframe(
            seg_df.style.format(
                {
                    "Orders": "{:,}",
                    "Units": "{:,}",
                    "Gross_Sales_INR": "₹{:,.0f}",
                    "Net_Sales_INR": "₹{:,.0f}",
                    "Kept_Revenue_INR": "₹{:,.0f}",
                    "COGS_INR": "₹{:,.0f}",
                    "Delivery_Cost_INR": "₹{:,.0f}",
                    "Return_Handling_Cost_INR": "₹{:,.0f}",
                    "Contribution_Profit_INR": "₹{:,.0f}",
                    "Return_Rate_Pct": "{:.2f}%",
                    "Avg_Discount_Pct": "{:.1f}%",
                    "Late_Delivery_Pct": "{:.1f}%",
                    "Avg_Rating": "{:.2f}",
                    "Margin_Kept_Pct": "{:.2f}%",
                    "Margin_Net_Pct": "{:.2f}%",
                    "Profit_Per_Order_INR": "₹{:,.0f}",
                }
            ),
            width="stretch",
        )

        st.divider()
        col_c, col_d = st.columns(2)
        with col_c:
            disc_bins = pd.cut(
                filtered_df["Discount_Pct"],
                bins=[-0.1, 10, 20, 30, 40, 100],
                labels=["0–10%", "10–20%", "20–30%", "30–40%", "40%+"],
            )
            disc_summary = (
                filtered_df.assign(Discount_Band=disc_bins)
                .groupby("Discount_Band", observed=False)
                .agg(
                    Orders=("Order_ID", "count"),
                    Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
                    Kept_Revenue_INR=("Kept_Revenue_INR", "sum"),
                )
                .reset_index()
            )
            disc_summary["Margin_Kept_Pct"] = (
                100.0 * disc_summary["Contribution_Profit_INR"] / disc_summary["Kept_Revenue_INR"].replace(0, pd.NA)
            ).fillna(0.0)
            fig_disc = px.bar(
                disc_summary,
                x="Discount_Band",
                y="Margin_Kept_Pct",
                text=disc_summary["Margin_Kept_Pct"].map(lambda v: f"{v:.1f}%"),
                title="Kept-Revenue Profit Margin (%) by Discount Band",
                labels={"Margin_Kept_Pct": "Kept Margin (%)", "Discount_Band": "Discount Band"},
            )
            fig_disc.update_layout(height=360)
            st.plotly_chart(fig_disc, width="stretch")

        with col_d:
            ret_only = filtered_df[filtered_df["Is_Returned"]]
            if not ret_only.empty:
                reason_df = (
                    ret_only.groupby("Return_Reason_Clean")
                    .agg(Returned_Orders=("Order_ID", "count"), Refunded_Sales_INR=("Refunded_Sales_INR", "sum"))
                    .reset_index()
                    .sort_values("Returned_Orders", ascending=False)
                )
                fig_reason = px.bar(
                    reason_df,
                    x="Return_Reason_Clean",
                    y="Returned_Orders",
                    color="Refunded_Sales_INR",
                    title="Returned Orders by Return Reason",
                    labels={"Return_Reason_Clean": "Return Reason", "Returned_Orders": "Returned Orders"},
                )
                fig_reason.update_layout(height=360)
                st.plotly_chart(fig_reason, width="stretch")
            else:
                st.info("No returned orders in the current filtered selection.")

        # Delivery SLA impact
        sla_df = (
            filtered_df.assign(Delivery_Status=filtered_df["Is_Late_Delivery"].map({False: "On Time", True: "Late"}))
            .groupby("Delivery_Status")
            .agg(
                Orders=("Order_ID", "count"),
                Return_Rate_Pct=("Is_Returned", lambda s: 100.0 * s.mean()),
                Avg_Rating=("Customer_Rating", "mean"),
                Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
                Kept_Revenue_INR=("Kept_Revenue_INR", "sum"),
            )
            .reset_index()
        )
        sla_df["Margin_Kept_Pct"] = 100.0 * sla_df["Contribution_Profit_INR"] / sla_df["Kept_Revenue_INR"].replace(0, pd.NA)
        st.markdown("**Delivery SLA Performance (On Time vs Late)**")
        st.dataframe(
            sla_df.style.format(
                {
                    "Orders": "{:,}",
                    "Return_Rate_Pct": "{:.2f}%",
                    "Avg_Rating": "{:.2f}",
                    "Contribution_Profit_INR": "₹{:,.0f}",
                    "Kept_Revenue_INR": "₹{:,.0f}",
                    "Margin_Kept_Pct": "{:.2f}%",
                }
            ),
            width="stretch",
        )

    # ------------------------------------------------------------------
    # TAB 3: What-If & Goal-Seeking Simulator
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("What-If Scenario & Sensitivity Analysis")
        st.info(
            "**Model Assumptions & Caveats:** Scenario outputs represent hypothetical estimates "
            "computed from the filtered historical baseline—not guaranteed outcomes or proven causal "
            "effects. Interactions between discount changes, return reductions, COGS, delivery costs, "
            "and optional volume elasticity are evaluated jointly on each order to avoid double-counting."
        )

        scope_col = st.selectbox(
            "Apply scenario levers to:",
            ["All Filtered Orders", "Specific Campaign", "Specific Category", "Specific Sales Channel"],
        )
        scope_mask = None
        if scope_col == "Specific Campaign":
            val = st.selectbox("Select Campaign", sorted(filtered_df["Campaign"].unique()))
            scope_mask = filtered_df["Campaign"].eq(val)
        elif scope_col == "Specific Category":
            val = st.selectbox("Select Category", sorted(filtered_df["Category"].unique()))
            scope_mask = filtered_df["Category"].eq(val)
        elif scope_col == "Specific Sales Channel":
            val = st.selectbox("Select Sales Channel", sorted(filtered_df["Sales_Channel"].unique()))
            scope_mask = filtered_df["Sales_Channel"].eq(val)

        l1, l2, l3 = st.columns(3)
        with l1:
            disc_delta_pp = st.slider("Discount Change (percentage points)", -20.0, 10.0, 0.0, 0.5)
            max_disc_cap = st.slider("Max Discount Cap (%)", 10.0, 100.0, 100.0, 5.0)
        with l2:
            ret_red_pct = st.slider("Return Rate Reduction (%)", 0.0, 80.0, 0.0, 5.0)
            cogs_chg_pct = st.slider("Unit Cost (COGS) Change (%)", -20.0, 10.0, 0.0, 0.5)
        with l3:
            deliv_chg_pct = st.slider("Delivery Cost Change (%)", -30.0, 20.0, 0.0, 1.0)
            vol_elasticity = st.slider(
                "Assumed Price/Discount Volume Elasticity",
                0.0,
                1.0,
                0.0,
                0.1,
                help="0.0 = fixed order volume. >0 reduces volume when net price increases due to lower discounts.",
            )

        scen_params = ScenarioParams(
            discount_delta_pp=disc_delta_pp,
            max_discount_cap_pct=max_disc_cap,
            return_reduction_pct=ret_red_pct,
            cogs_change_pct=cogs_chg_pct,
            delivery_change_pct=deliv_chg_pct,
            volume_elasticity=vol_elasticity,
        )
        sim = simulate_scenario(filtered_df, scen_params, scope_mask=scope_mask)
        base_k = sim["baseline"]
        scen_k = sim["scenario"]
        delt_k = sim["delta"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Scenario Contribution Profit",
            _fmt_inr(scen_k["contribution_profit"]),
            _fmt_inr(delt_k["contribution_profit"]),
        )
        m2.metric(
            "Scenario Kept Margin (%)",
            f"{scen_k['margin_kept_pct']:.2f}%",
            f"{delt_k['margin_kept_pct']:+.2f} pp",
        )
        m3.metric(
            "Scenario Kept Revenue",
            _fmt_inr(scen_k["kept_revenue"]),
            _fmt_inr(delt_k["kept_revenue"]),
        )
        m4.metric(
            "Scenario Return Rate",
            f"{scen_k['return_rate_pct']:.2f}%",
            f"{delt_k['return_rate_pct']:+.2f} pp",
            delta_color="inverse",
        )

        comp_df = pd.DataFrame(
            [
                {"Metric": "Gross Sales (INR)", "Actual Baseline": base_k["gross_sales"], "Hypothetical Scenario": scen_k["gross_sales"], "Change": delt_k["gross_sales"]},
                {"Metric": "Billed Net Sales (INR)", "Actual Baseline": base_k["net_sales"], "Hypothetical Scenario": scen_k["net_sales"], "Change": delt_k["net_sales"]},
                {"Metric": "Kept Revenue (INR)", "Actual Baseline": base_k["kept_revenue"], "Hypothetical Scenario": scen_k["kept_revenue"], "Change": delt_k["kept_revenue"]},
                {"Metric": "COGS (INR)", "Actual Baseline": base_k["cogs"], "Hypothetical Scenario": scen_k["cogs"], "Change": delt_k["cogs"]},
                {"Metric": "Delivery Cost (INR)", "Actual Baseline": base_k["delivery_cost"], "Hypothetical Scenario": scen_k["delivery_cost"], "Change": delt_k["delivery_cost"]},
                {"Metric": "Return Handling Cost (INR)", "Actual Baseline": base_k["return_handling_cost"], "Hypothetical Scenario": scen_k["return_handling_cost"], "Change": delt_k["return_handling_cost"]},
                {"Metric": "Contribution Profit (INR)", "Actual Baseline": base_k["contribution_profit"], "Hypothetical Scenario": scen_k["contribution_profit"], "Change": delt_k["contribution_profit"]},
            ]
        )
        st.dataframe(
            comp_df.style.format({"Actual Baseline": "₹{:,.0f}", "Hypothetical Scenario": "₹{:,.0f}", "Change": "₹{:+,.0f}"}),
            width="stretch",
        )

        st.divider()
        st.subheader("Goal-Seeking Solver")
        st.caption(
            "Specify a target Contribution Profit or Kept-Revenue Profit Margin and the maximum "
            "acceptable intervention bounds. The solver searches for a proportional combination of levers."
        )
        g1, g2 = st.columns(2)
        with g1:
            target_mode = st.radio("Target Metric", ["Contribution Profit (INR)", "Kept-Revenue Profit Margin (%)"])
            if target_mode == "Contribution Profit (INR)":
                default_target = round(base_k["contribution_profit"] * 1.25, -3)
                target_val = st.number_input("Target Contribution Profit (INR)", value=float(default_target), step=100000.0)
                target_key = "profit"
            else:
                default_margin = round(min(base_k["margin_kept_pct"] + 5.0, 45.0), 1)
                target_val = st.number_input("Target Kept-Revenue Margin (%)", value=float(default_margin), min_value=0.0, max_value=95.0, step=0.5)
                target_key = "margin_kept_pct"

        with g2:
            b_disc = st.slider("Max Discount Reduction Bound (pp)", 0.0, 25.0, 10.0, 1.0)
            b_ret = st.slider("Max Return Rate Reduction Bound (%)", 0.0, 75.0, 35.0, 5.0)
            b_cogs = st.slider("Max COGS Reduction Bound (%)", 0.0, 20.0, 8.0, 1.0)
            b_deliv = st.slider("Max Delivery Cost Reduction Bound (%)", 0.0, 30.0, 15.0, 1.0)

        if st.button("Solve for Target", type="primary"):
            gs = goal_seek(
                filtered_df,
                target_type=target_key,
                target_value=target_val,
                max_discount_reduction_pp=b_disc,
                max_return_reduction_pct=b_ret,
                max_cogs_reduction_pct=b_cogs,
                max_delivery_reduction_pct=b_deliv,
                volume_elasticity=vol_elasticity,
                scope_mask=scope_mask,
            )
            if gs.status in {"achieved", "already_achieved"}:
                st.success(gs.message)
                if gs.params is not None:
                    p = gs.params
                    st.markdown(
                        f"""
**Recommended Lever Settings (within bounds):**
- Discount Reduction: **{-p.discount_delta_pp:.2f} pp**
- Return Rate Reduction: **{p.return_reduction_pct:.1f}%**
- COGS Reduction: **{-p.cogs_change_pct:.2f}%**
- Delivery Cost Reduction: **{-p.delivery_change_pct:.2f}%**
- Estimated Resulting Profit: **{_fmt_inr(gs.achieved_profit)}** | Kept Margin: **{gs.achieved_margin_kept_pct:.2f}%**
                        """
                    )
            elif gs.status == "proven_unattainable":
                st.error(f"**Target Proven Unattainable:** {gs.message}")
            else:
                st.warning(f"**No Solution Found:** {gs.message}")

            if gs.single_lever_notes:
                with st.expander("Single-Lever Feasibility Check"):
                    for note in gs.single_lever_notes:
                        st.write(f"- {note}")

    # ------------------------------------------------------------------
    # TAB 4: Managerial Decision Support
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Prioritized Managerial Interventions")
        st.caption(
            "Candidate actions are evaluated dynamically on the current filtered segment and ranked by "
            "estimated Contribution Profit uplift (holding order volume constant unless tested in Tab 3)."
        )
        ranked = rank_interventions(filtered_df)
        fig_rank = px.bar(
            ranked.sort_values("Est_Profit_Gain_INR", ascending=True),
            x="Est_Profit_Gain_INR",
            y="Intervention",
            color="Lever",
            orientation="h",
            title="Estimated Profit Uplift by Candidate Intervention",
            labels={"Est_Profit_Gain_INR": "Estimated Profit Gain (INR)", "Intervention": ""},
        )
        fig_rank.update_layout(height=380)
        st.plotly_chart(fig_rank, width="stretch")

        st.dataframe(
            ranked.style.format(
                {
                    "Est_Profit_Gain_INR": "₹{:,.0f}",
                    "New_Profit_INR": "₹{:,.0f}",
                    "New_Margin_Kept_Pct": "{:.2f}%",
                    "Margin_Gain_pp": "{:+.2f} pp",
                }
            ),
            width="stretch",
        )


if __name__ == "__main__":
    main()
