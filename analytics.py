"""Core analytics, validation, financial reconciliation, and scenario engine.

This module is intentionally free of Streamlit UI calls so all calculations
can be unit-tested independently and executed purely in memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import io

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Order_ID",
    "Order_Date",
    "Order_Hour",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Return_Reason",
    "Customer_Rating",
    "Contribution_Profit_INR",
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "Order_Hour",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Customer_Rating",
    "Contribution_Profit_INR",
)

STRING_COLUMNS: tuple[str, ...] = (
    "Order_ID",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Returned",
    "Return_Reason",
)

CITY_ALIASES: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "calcutta": "Kolkata",
    "madras": "Chennai",
}


class DatasetValidationError(ValueError):
    """Raised when an uploaded CSV fails structural or content validation."""


@dataclass(frozen=True)
class DataQualityReport:
    raw_rows: int
    clean_rows: int
    duplicate_order_ids_removed: int
    invalid_rows_removed: int
    city_aliases_standardized: int
    missing_customer_ratings: int
    missing_return_reasons_non_returned: int
    missing_return_reasons_returned: int
    reconciliation_max_abs_diff_inr: float
    date_min: pd.Timestamp
    date_max: pd.Timestamp


@dataclass(frozen=True)
class ScenarioParams:
    discount_delta_pp: float = 0.0
    max_discount_cap_pct: float = 100.0
    return_reduction_pct: float = 0.0
    cogs_change_pct: float = 0.0
    delivery_change_pct: float = 0.0
    volume_elasticity: float = 0.0


@dataclass(frozen=True)
class GoalSeekResult:
    status: str  # "achieved" | "proven_unattainable" | "no_solution_found" | "already_achieved"
    message: str
    params: ScenarioParams | None
    achieved_profit: float
    achieved_margin_kept_pct: float
    achieved_margin_net_pct: float
    max_possible_profit: float
    max_possible_margin_kept_pct: float
    single_lever_notes: list[str]


def load_and_clean_csv(file_bytes: bytes) -> tuple[pd.DataFrame, DataQualityReport]:
    """Parse raw CSV bytes in memory, validate schema, clean quality issues, and reconcile financials."""
    if not file_bytes:
        raise DatasetValidationError("The uploaded file is empty.")

    try:
        raw_df = pd.read_csv(io.BytesIO(file_bytes))
    except UnicodeDecodeError as exc:
        raise DatasetValidationError(
            "Could not decode the file as UTF-8/text CSV. Please upload a valid CSV file."
        ) from exc
    except Exception as exc:
        raise DatasetValidationError(f"Unable to parse CSV file: {exc}") from exc

    if raw_df.empty:
        raise DatasetValidationError("The uploaded CSV contains headers but no data rows.")

    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise DatasetValidationError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    df = raw_df.copy()
    raw_rows = len(df)

    # Trim string columns
    for col in STRING_COLUMNS:
        mask = df[col].notna()
        df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()

    # Standardize known city name aliases (e.g., Bangalore -> Bengaluru)
    city_lower = df["City"].fillna("").str.lower()
    alias_mask = city_lower.isin(CITY_ALIASES)
    city_aliases_standardized = int(alias_mask.sum())
    if city_aliases_standardized > 0:
        df.loc[alias_mask, "City"] = city_lower[alias_mask].map(CITY_ALIASES)

    # Normalize Returned flag
    df["Returned_Norm"] = df["Returned"].fillna("").str.strip().str.lower()
    valid_returned = df["Returned_Norm"].isin({"yes", "no", "true", "false", "1", "0"})

    # Parse dates and numeric columns
    df["Order_Date_dt"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    essential_numeric = [
        "Units",
        "List_Price_INR",
        "Discount_Pct",
        "Gross_Sales_INR",
        "Net_Sales_INR",
        "Unit_Cost_INR",
        "Delivery_Cost_INR",
        "Return_Handling_Cost_INR",
        "Promised_Delivery_Hours",
        "Actual_Delivery_Hours",
        "Contribution_Profit_INR",
    ]
    valid_mask = (
        df["Order_ID"].notna()
        & (df["Order_ID"].astype(str).str.len() > 0)
        & df["Order_Date_dt"].notna()
        & valid_returned
        & df[essential_numeric].notna().all(axis=1)
        & (df["Units"] > 0)
        & (df["List_Price_INR"] >= 0)
        & (df["Discount_Pct"] >= 0)
        & (df["Discount_Pct"] <= 100)
        & (df["Net_Sales_INR"] >= 0)
        & (df["Unit_Cost_INR"] >= 0)
        & (df["Delivery_Cost_INR"] >= 0)
        & (df["Return_Handling_Cost_INR"] >= 0)
    )

    invalid_rows_removed = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()
    if df.empty:
        raise DatasetValidationError(
            "No valid order rows remain after validating dates, numeric fields, and return flags."
        )

    # Deduplicate Order_ID keeping first occurrence
    dup_mask = df["Order_ID"].duplicated(keep="first")
    duplicate_order_ids_removed = int(dup_mask.sum())
    if duplicate_order_ids_removed > 0:
        df = df.loc[~dup_mask].copy()

    # Derived standardized fields
    df["Is_Returned"] = df["Returned_Norm"].isin({"yes", "true", "1"})
    df["Returned"] = np.where(df["Is_Returned"], "Yes", "No")
    df["Return_Reason_Clean"] = np.where(
        df["Is_Returned"],
        df["Return_Reason"].fillna("Unspecified").replace({"": "Unspecified"}),
        "Not Returned",
    )

    missing_customer_ratings = int(df["Customer_Rating"].isna().sum())
    missing_return_reasons_non_returned = int((~df["Is_Returned"] & df["Return_Reason"].isna()).sum())
    missing_return_reasons_returned = int((df["Is_Returned"] & df["Return_Reason"].isna()).sum())

    # Clamp out-of-range ratings if any exist
    rating_mask = df["Customer_Rating"].notna()
    df.loc[rating_mask, "Customer_Rating"] = df.loc[rating_mask, "Customer_Rating"].clip(1.0, 5.0)

    # Financial reconciliation fields
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["COGS_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Kept_Revenue_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["Refunded_Sales_INR"] = np.where(df["Is_Returned"], df["Net_Sales_INR"], 0.0)
    df["Reconciled_Profit_INR"] = (
        df["Kept_Revenue_INR"]
        - df["COGS_INR"]
        - df["Delivery_Cost_INR"]
        - df["Return_Handling_Cost_INR"]
    )
    reconciliation_max_abs_diff = float(
        (df["Contribution_Profit_INR"] - df["Reconciled_Profit_INR"]).abs().max()
    )

    # Delivery performance
    df["Delivery_Delay_Hours"] = df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    df["Is_Late_Delivery"] = df["Delivery_Delay_Hours"] > 0

    report = DataQualityReport(
        raw_rows=raw_rows,
        clean_rows=len(df),
        duplicate_order_ids_removed=duplicate_order_ids_removed,
        invalid_rows_removed=invalid_rows_removed,
        city_aliases_standardized=city_aliases_standardized,
        missing_customer_ratings=missing_customer_ratings,
        missing_return_reasons_non_returned=missing_return_reasons_non_returned,
        missing_return_reasons_returned=missing_return_reasons_returned,
        reconciliation_max_abs_diff_inr=reconciliation_max_abs_diff,
        date_min=df["Order_Date_dt"].min(),
        date_max=df["Order_Date_dt"].max(),
    )
    return df.reset_index(drop=True), report


def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Compute core financial, return, delivery, and satisfaction KPIs."""
    if df.empty:
        return {
            "orders": 0.0,
            "units": 0.0,
            "gross_sales": 0.0,
            "discount_amount": 0.0,
            "net_sales": 0.0,
            "refunded_sales": 0.0,
            "kept_revenue": 0.0,
            "cogs": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "margin_kept_pct": 0.0,
            "margin_net_pct": 0.0,
            "avg_discount_pct": 0.0,
            "return_rate_pct": 0.0,
            "late_delivery_rate_pct": 0.0,
            "avg_delay_hours": 0.0,
            "avg_rating": float("nan"),
            "loss_making_orders_pct": 0.0,
        }

    gross_sales = float(df["Gross_Sales_INR"].sum())
    net_sales = float(df["Net_Sales_INR"].sum())
    kept_revenue = float(df["Kept_Revenue_INR"].sum())
    refunded_sales = float(df["Refunded_Sales_INR"].sum())
    discount_amount = float(df["Discount_Amount_INR"].sum())
    cogs = float(df["COGS_INR"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling = float(df["Return_Handling_Cost_INR"].sum())
    profit = float(df["Contribution_Profit_INR"].sum())

    return {
        "orders": float(len(df)),
        "units": float(df["Units"].sum()),
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "net_sales": net_sales,
        "refunded_sales": refunded_sales,
        "kept_revenue": kept_revenue,
        "cogs": cogs,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling,
        "contribution_profit": profit,
        "margin_kept_pct": (100.0 * profit / kept_revenue) if kept_revenue > 0 else 0.0,
        "margin_net_pct": (100.0 * profit / net_sales) if net_sales > 0 else 0.0,
        "avg_discount_pct": float(df["Discount_Pct"].mean()),
        "return_rate_pct": float(100.0 * df["Is_Returned"].mean()),
        "late_delivery_rate_pct": float(100.0 * df["Is_Late_Delivery"].mean()),
        "avg_delay_hours": float(df["Delivery_Delay_Hours"].mean()),
        "avg_rating": float(df["Customer_Rating"].mean()) if df["Customer_Rating"].notna().any() else float("nan"),
        "loss_making_orders_pct": float(100.0 * (df["Contribution_Profit_INR"] < 0).mean()),
    }


def summarize_by_dimension(df: pd.DataFrame, dimension: str) -> pd.DataFrame:
    """Aggregate orders, revenue, costs, profit, returns, and delivery by a categorical column."""
    if df.empty or dimension not in df.columns:
        return pd.DataFrame()

    grouped = (
        df.groupby(dimension, dropna=False)
        .agg(
            Orders=("Order_ID", "count"),
            Units=("Units", "sum"),
            Gross_Sales_INR=("Gross_Sales_INR", "sum"),
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Kept_Revenue_INR=("Kept_Revenue_INR", "sum"),
            COGS_INR=("COGS_INR", "sum"),
            Delivery_Cost_INR=("Delivery_Cost_INR", "sum"),
            Return_Handling_Cost_INR=("Return_Handling_Cost_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Return_Rate_Pct=("Is_Returned", lambda s: 100.0 * s.mean()),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Late_Delivery_Pct=("Is_Late_Delivery", lambda s: 100.0 * s.mean()),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )
    grouped["Margin_Kept_Pct"] = np.where(
        grouped["Kept_Revenue_INR"] > 0,
        100.0 * grouped["Contribution_Profit_INR"] / grouped["Kept_Revenue_INR"],
        0.0,
    )
    grouped["Margin_Net_Pct"] = np.where(
        grouped["Net_Sales_INR"] > 0,
        100.0 * grouped["Contribution_Profit_INR"] / grouped["Net_Sales_INR"],
        0.0,
    )
    grouped["Profit_Per_Order_INR"] = grouped["Contribution_Profit_INR"] / grouped["Orders"]
    return grouped.sort_values("Contribution_Profit_INR", ascending=False).reset_index(drop=True)


def generate_management_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """Compute data-driven management insights dynamically from the current dataset."""
    if df.empty:
        return [
            {
                "title": "No Matching Orders",
                "detail": "Current filter selection returned 0 orders. Broaden filters to view insights.",
                "severity": "info",
            }
        ]

    kpis = compute_kpis(df)
    insights: list[dict[str, str]] = []

    # 1. Overall profit & leakage summary
    insights.append(
        {
            "title": "Revenue Leakage from Discounts & Returns",
            "detail": (
                f"Across {int(kpis['orders']):,} orders, Gross Sales of ₹{kpis['gross_sales']:,.0f} "
                f"drop by ₹{kpis['discount_amount']:,.0f} in discounts ({kpis['avg_discount_pct']:.1f}% avg discount) "
                f"and ₹{kpis['refunded_sales']:,.0f} in refunds ({kpis['return_rate_pct']:.1f}% return rate) "
                f"to ₹{kpis['kept_revenue']:,.0f} in Kept Revenue. Contribution Profit is "
                f"₹{kpis['contribution_profit']:,.0f} ({kpis['margin_kept_pct']:.2f}% of Kept Revenue; "
                f"{kpis['loss_making_orders_pct']:.1f}% of orders are loss-making)."
            ),
            "severity": "warning" if kpis["margin_kept_pct"] < 15 else "info",
        }
    )

    # 2. Campaign profitability spread
    camp_df = summarize_by_dimension(df, "Campaign")
    if len(camp_df) >= 2:
        worst_camp = camp_df.sort_values("Contribution_Profit_INR", ascending=True).iloc[0]
        best_camp = camp_df.sort_values("Contribution_Profit_INR", ascending=False).iloc[0]
        insights.append(
            {
                "title": f"Campaign Polarity: {worst_camp['Campaign']} vs {best_camp['Campaign']}",
                "detail": (
                    f"'{worst_camp['Campaign']}' generates ₹{worst_camp['Net_Sales_INR']:,.0f} in Net Sales "
                    f"({int(worst_camp['Orders']):,} orders) but yields ₹{worst_camp['Contribution_Profit_INR']:,.0f} "
                    f"profit ({worst_camp['Margin_Kept_Pct']:.2f}% kept margin) with {worst_camp['Avg_Discount_Pct']:.1f}% "
                    f"avg discount and {worst_camp['Return_Rate_Pct']:.1f}% return rate. By contrast, "
                    f"'{best_camp['Campaign']}' contributes ₹{best_camp['Contribution_Profit_INR']:,.0f} "
                    f"({best_camp['Margin_Kept_Pct']:.2f}% kept margin)."
                ),
                "severity": "critical" if worst_camp["Contribution_Profit_INR"] < 0 else "info",
            }
        )

    # 3. Category margin & return-rate driver
    cat_df = summarize_by_dimension(df, "Category")
    if len(cat_df) >= 2:
        highest_ret_cat = cat_df.sort_values("Return_Rate_Pct", ascending=False).iloc[0]
        lowest_margin_cat = cat_df.sort_values("Margin_Kept_Pct", ascending=True).iloc[0]
        insights.append(
            {
                "title": f"Category Diagnostic: {highest_ret_cat['Category']} Returns & {lowest_margin_cat['Category']} Margin",
                "detail": (
                    f"'{highest_ret_cat['Category']}' has the highest return rate at "
                    f"{highest_ret_cat['Return_Rate_Pct']:.1f}% (margin {highest_ret_cat['Margin_Kept_Pct']:.2f}%). "
                    f"'{lowest_margin_cat['Category']}' has the lowest kept-revenue margin at "
                    f"{lowest_margin_cat['Margin_Kept_Pct']:.2f}% across ₹{lowest_margin_cat['Net_Sales_INR']:,.0f} in Net Sales."
                ),
                "severity": "warning",
            }
        )

    # 4. Channel comparison
    chan_df = summarize_by_dimension(df, "Sales_Channel")
    if len(chan_df) >= 2:
        worst_chan = chan_df.sort_values("Margin_Kept_Pct", ascending=True).iloc[0]
        best_chan = chan_df.sort_values("Margin_Kept_Pct", ascending=False).iloc[0]
        insights.append(
            {
                "title": f"Channel Mix: {worst_chan['Sales_Channel']} Trails {best_chan['Sales_Channel']}",
                "detail": (
                    f"'{worst_chan['Sales_Channel']}' delivers a {worst_chan['Margin_Kept_Pct']:.2f}% kept margin "
                    f"({worst_chan['Return_Rate_Pct']:.1f}% return rate, {worst_chan['Avg_Discount_Pct']:.1f}% avg discount), "
                    f"compared to {best_chan['Margin_Kept_Pct']:.2f}% on '{best_chan['Sales_Channel']}'."
                ),
                "severity": "info",
            }
        )

    # 5. Delivery SLA & Customer Satisfaction association
    late_df = df[df["Is_Late_Delivery"]]
    ontime_df = df[~df["Is_Late_Delivery"]]
    if not late_df.empty and not ontime_df.empty:
        late_ret = 100.0 * late_df["Is_Returned"].mean()
        ontime_ret = 100.0 * ontime_df["Is_Returned"].mean()
        late_rat = late_df["Customer_Rating"].mean()
        ontime_rat = ontime_df["Customer_Rating"].mean()
        rating_note = (
            f"and average rating drops from {ontime_rat:.2f} to {late_rat:.2f}"
            if pd.notna(late_rat) and pd.notna(ontime_rat)
            else ""
        )
        insights.append(
            {
                "title": "Delivery SLA Delays Associate with Higher Returns & Lower Ratings",
                "detail": (
                    f"{kpis['late_delivery_rate_pct']:.1f}% of orders arrive after the promised SLA. "
                    f"Late orders show a {late_ret:.1f}% return rate vs {ontime_ret:.1f}% for on-time orders "
                    f"{rating_note} (associational pattern, not proven causal)."
                ),
                "severity": "warning" if kpis["late_delivery_rate_pct"] > 30 else "info",
            }
        )

    # 6. Top Return Reason
    ret_only = df[df["Is_Returned"]]
    if not ret_only.empty:
        top_reason = ret_only["Return_Reason_Clean"].value_counts().index[0]
        top_count = int(ret_only["Return_Reason_Clean"].value_counts().iloc[0])
        top_share = 100.0 * top_count / len(ret_only)
        insights.append(
            {
                "title": f"Leading Return Driver: {top_reason}",
                "detail": (
                    f"'{top_reason}' accounts for {top_count:,} of {len(ret_only):,} returns "
                    f"({top_share:.1f}% of all returned orders), representing a primary target for operational return reduction."
                ),
                "severity": "info",
            }
        )

    return insights


def simulate_scenario(
    df: pd.DataFrame,
    params: ScenarioParams,
    scope_mask: pd.Series | None = None,
) -> dict[str, Any]:
    """Evaluate a what-if scenario deterministically without double-counting.

    When all ScenarioParams are at their neutral defaults (0 delta, 100% cap),
    this reproduces the exact baseline Contribution_Profit_INR and KPIs.
    """
    if df.empty:
        empty_kpis = compute_kpis(df)
        return {"baseline": empty_kpis, "scenario": empty_kpis, "delta": empty_kpis}

    baseline = compute_kpis(df)

    mask = np.ones(len(df), dtype=bool) if scope_mask is None else scope_mask.to_numpy(dtype=bool)

    d_orig = df["Discount_Pct"].to_numpy(dtype=float) / 100.0
    net_orig = df["Net_Sales_INR"].to_numpy(dtype=float)
    gross_orig = df["Gross_Sales_INR"].to_numpy(dtype=float)
    cogs_orig = df["COGS_INR"].to_numpy(dtype=float)
    deliv_orig = df["Delivery_Cost_INR"].to_numpy(dtype=float)
    ret_flag = df["Is_Returned"].to_numpy(dtype=float)
    ret_hand_orig = df["Return_Handling_Cost_INR"].to_numpy(dtype=float)
    units_orig = df["Units"].to_numpy(dtype=float)

    # 1. Discount adjustment (clamped to [0%, max_discount_cap_pct%])
    cap = np.clip(params.max_discount_cap_pct / 100.0, 0.0, 1.0)
    d_new = np.where(
        mask,
        np.minimum(np.clip(d_orig + params.discount_delta_pp / 100.0, 0.0, 0.95), cap),
        d_orig,
    )

    is_disc_unchanged = np.isclose(d_new, d_orig, atol=1e-12)
    # Preserve exact Net_Sales_INR when discount is unchanged
    denom = np.where(1.0 - d_orig > 1e-9, 1.0 - d_orig, 1.0)
    net_scaled = np.where(
        1.0 - d_orig > 1e-9,
        net_orig * (1.0 - d_new) / denom,
        gross_orig * (1.0 - d_new),
    )
    net_new = np.where(is_disc_unchanged, net_orig, net_scaled)

    # 2. Optional volume elasticity to price change
    if params.volume_elasticity == 0.0:
        vol_factor = np.ones(len(df), dtype=float)
    else:
        price_rel_change = np.where(net_orig > 0, (net_new - net_orig) / net_orig, 0.0)
        vol_factor = np.where(
            mask,
            np.clip(1.0 - params.volume_elasticity * price_rel_change, 0.0, 2.0),
            1.0,
        )

    # 3. Return rate reduction (affects both kept revenue and return handling cost)
    ret_mult = np.clip(1.0 - params.return_reduction_pct / 100.0, 0.0, 1.0)
    ret_new = np.where(mask, ret_flag * ret_mult, ret_flag)

    # 4. Unit cost (COGS) & Delivery cost adjustments
    cogs_mult = np.clip(1.0 + params.cogs_change_pct / 100.0, 0.0, 3.0)
    deliv_mult = np.clip(1.0 + params.delivery_change_pct / 100.0, 0.0, 3.0)

    gross_scen = gross_orig * vol_factor
    net_scen = net_new * vol_factor
    kept_scen = net_scen * (1.0 - ret_new)
    refunded_scen = net_scen * ret_new
    discount_scen = gross_scen - net_scen

    cogs_scen = np.where(mask, cogs_orig * cogs_mult, cogs_orig) * vol_factor
    deliv_scen = np.where(mask, deliv_orig * deliv_mult, deliv_orig) * vol_factor
    # Return handling scales with expected returns and volume
    ret_hand_scen = np.where(mask, ret_hand_orig * ret_mult, ret_hand_orig) * vol_factor
    units_scen = units_orig * vol_factor

    # Exact profit reconciliation
    profit_scen_arr = kept_scen - cogs_scen - deliv_scen - ret_hand_scen

    # When all parameters are neutral, ensure exact match to baseline Contribution_Profit_INR
    neutral = (
        params.discount_delta_pp == 0.0
        and params.max_discount_cap_pct >= 100.0
        and params.return_reduction_pct == 0.0
        and params.cogs_change_pct == 0.0
        and params.delivery_change_pct == 0.0
    )
    if neutral:
        scenario = dict(baseline)
    else:
        tot_orders = float(vol_factor.sum())
        tot_gross = float(gross_scen.sum())
        tot_net = float(net_scen.sum())
        tot_kept = float(kept_scen.sum())
        tot_refunded = float(refunded_scen.sum())
        tot_disc = float(discount_scen.sum())
        tot_cogs = float(cogs_scen.sum())
        tot_deliv = float(deliv_scen.sum())
        tot_ret_hand = float(ret_hand_scen.sum())
        tot_profit = float(profit_scen_arr.sum())
        scenario = {
            "orders": tot_orders,
            "units": float(units_scen.sum()),
            "gross_sales": tot_gross,
            "discount_amount": tot_disc,
            "net_sales": tot_net,
            "refunded_sales": tot_refunded,
            "kept_revenue": tot_kept,
            "cogs": tot_cogs,
            "delivery_cost": tot_deliv,
            "return_handling_cost": tot_ret_hand,
            "contribution_profit": tot_profit,
            "margin_kept_pct": (100.0 * tot_profit / tot_kept) if tot_kept > 0 else 0.0,
            "margin_net_pct": (100.0 * tot_profit / tot_net) if tot_net > 0 else 0.0,
            "avg_discount_pct": float(100.0 * (d_new * vol_factor).sum() / tot_orders) if tot_orders > 0 else 0.0,
            "return_rate_pct": float(100.0 * (ret_new * vol_factor).sum() / tot_orders) if tot_orders > 0 else 0.0,
            "late_delivery_rate_pct": baseline["late_delivery_rate_pct"],
            "avg_delay_hours": baseline["avg_delay_hours"],
            "avg_rating": baseline["avg_rating"],
            "loss_making_orders_pct": float(100.0 * (profit_scen_arr < 0).mean()),
        }

    delta = {k: scenario[k] - baseline[k] for k in baseline}
    return {"baseline": baseline, "scenario": scenario, "delta": delta}


def goal_seek(
    df: pd.DataFrame,
    target_type: str,  # "profit" or "margin_kept_pct"
    target_value: float,
    max_discount_reduction_pp: float = 15.0,
    max_return_reduction_pct: float = 50.0,
    max_cogs_reduction_pct: float = 10.0,
    max_delivery_reduction_pct: float = 20.0,
    volume_elasticity: float = 0.0,
    scope_mask: pd.Series | None = None,
) -> GoalSeekResult:
    """Find feasible proportional lever changes to reach a target profit or margin."""
    baseline = compute_kpis(df)
    metric_key = "contribution_profit" if target_type == "profit" else "margin_kept_pct"
    base_val = baseline[metric_key]

    if base_val >= target_value:
        return GoalSeekResult(
            status="already_achieved",
            message="The current baseline already meets or exceeds the specified target.",
            params=ScenarioParams(volume_elasticity=volume_elasticity),
            achieved_profit=baseline["contribution_profit"],
            achieved_margin_kept_pct=baseline["margin_kept_pct"],
            achieved_margin_net_pct=baseline["margin_net_pct"],
            max_possible_profit=baseline["contribution_profit"],
            max_possible_margin_kept_pct=baseline["margin_kept_pct"],
            single_lever_notes=[],
        )

    max_params = ScenarioParams(
        discount_delta_pp=-abs(max_discount_reduction_pp),
        max_discount_cap_pct=100.0,
        return_reduction_pct=abs(max_return_reduction_pct),
        cogs_change_pct=-abs(max_cogs_reduction_pct),
        delivery_change_pct=-abs(max_delivery_reduction_pct),
        volume_elasticity=volume_elasticity,
    )
    max_res = simulate_scenario(df, max_params, scope_mask=scope_mask)["scenario"]
    max_val = max_res[metric_key]

    # Single-lever diagnostics
    single_notes: list[str] = []
    levers = [
        ("Discount reduction", ScenarioParams(discount_delta_pp=-abs(max_discount_reduction_pp), volume_elasticity=volume_elasticity), f"-{max_discount_reduction_pp:.1f} pp"),
        ("Return rate reduction", ScenarioParams(return_reduction_pct=abs(max_return_reduction_pct), volume_elasticity=volume_elasticity), f"-{max_return_reduction_pct:.0f}%"),
        ("COGS / unit cost reduction", ScenarioParams(cogs_change_pct=-abs(max_cogs_reduction_pct), volume_elasticity=volume_elasticity), f"-{max_cogs_reduction_pct:.1f}%"),
        ("Delivery cost reduction", ScenarioParams(delivery_change_pct=-abs(max_delivery_reduction_pct), volume_elasticity=volume_elasticity), f"-{max_delivery_reduction_pct:.1f}%"),
    ]
    for label, p, bound_str in levers:
        if (
            p.discount_delta_pp == 0
            and p.return_reduction_pct == 0
            and p.cogs_change_pct == 0
            and p.delivery_change_pct == 0
        ):
            continue
        r = simulate_scenario(df, p, scope_mask=scope_mask)["scenario"]
        reached = "sufficient alone" if r[metric_key] >= target_value else "insufficient alone"
        single_notes.append(
            f"{label} (at max {bound_str}): Profit ₹{r['contribution_profit']:,.0f}, "
            f"Kept Margin {r['margin_kept_pct']:.2f}% ({reached})."
        )

    if max_val < target_value:
        if volume_elasticity == 0.0:
            return GoalSeekResult(
                status="proven_unattainable",
                message=(
                    f"Target is mathematically unattainable within the configured intervention bounds "
                    f"(with 0 volume elasticity, profit and margin increase monotonically up to a maximum of "
                    f"₹{max_res['contribution_profit']:,.0f} / {max_res['margin_kept_pct']:.2f}% kept margin)."
                ),
                params=None,
                achieved_profit=max_res["contribution_profit"],
                achieved_margin_kept_pct=max_res["margin_kept_pct"],
                achieved_margin_net_pct=max_res["margin_net_pct"],
                max_possible_profit=max_res["contribution_profit"],
                max_possible_margin_kept_pct=max_res["margin_kept_pct"],
                single_lever_notes=single_notes,
            )
        return GoalSeekResult(
            status="no_solution_found",
            message=(
                f"Proportional search across the configured bounds did not reach the target "
                f"(at maximum bounds, profit is ₹{max_res['contribution_profit']:,.0f} / "
                f"{max_res['margin_kept_pct']:.2f}% kept margin). With non-zero volume elasticity, "
                f"intermediate or different lever mixes may behave non-monotonically."
            ),
            params=None,
            achieved_profit=max_res["contribution_profit"],
            achieved_margin_kept_pct=max_res["margin_kept_pct"],
            achieved_margin_net_pct=max_res["margin_net_pct"],
            max_possible_profit=max_res["contribution_profit"],
            max_possible_margin_kept_pct=max_res["margin_kept_pct"],
            single_lever_notes=single_notes,
        )

    # Binary search on proportional effort alpha in [0, 1]
    lo, hi = 0.0, 1.0
    best_params = max_params
    best_res = max_res
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        cand = ScenarioParams(
            discount_delta_pp=-abs(max_discount_reduction_pp) * mid,
            max_discount_cap_pct=100.0,
            return_reduction_pct=abs(max_return_reduction_pct) * mid,
            cogs_change_pct=-abs(max_cogs_reduction_pct) * mid,
            delivery_change_pct=-abs(max_delivery_reduction_pct) * mid,
            volume_elasticity=volume_elasticity,
        )
        res = simulate_scenario(df, cand, scope_mask=scope_mask)["scenario"]
        if res[metric_key] >= target_value:
            hi = mid
            best_params = cand
            best_res = res
        else:
            lo = mid

    return GoalSeekResult(
        status="achieved",
        message=(
            f"Feasible solution found at {hi * 100:.1f}% of the configured maximum intervention bounds."
        ),
        params=best_params,
        achieved_profit=best_res["contribution_profit"],
        achieved_margin_kept_pct=best_res["margin_kept_pct"],
        achieved_margin_net_pct=best_res["margin_net_pct"],
        max_possible_profit=max_res["contribution_profit"],
        max_possible_margin_kept_pct=max_res["margin_kept_pct"],
        single_lever_notes=single_notes,
    )


def rank_interventions(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate and rank candidate managerial interventions dynamically on the current dataset."""
    if df.empty:
        return pd.DataFrame()

    candidates: list[tuple[str, str, ScenarioParams, pd.Series | None, str]] = []

    # 1. Cap heavy discounts (e.g. 25% max cap)
    candidates.append(
        (
            "Cap Discounts at 25%",
            "Pricing & Promotions",
            ScenarioParams(max_discount_cap_pct=25.0),
            None,
            "Eliminates deep margin-eroding discounts while preserving lower-discount orders.",
        )
    )

    # 2. Target worst-margin campaign with discount cap at 20%
    camp_df = summarize_by_dimension(df, "Campaign")
    if not camp_df.empty:
        worst_camp = camp_df.sort_values("Contribution_Profit_INR", ascending=True).iloc[0]["Campaign"]
        candidates.append(
            (
                f"Cap '{worst_camp}' Discounts at 20%",
                "Campaign Governance",
                ScenarioParams(max_discount_cap_pct=20.0),
                df["Campaign"].eq(worst_camp),
                f"Targets the lowest-profit campaign ('{worst_camp}') specifically.",
            )
        )

    # 3. Cut return rate by 25% in highest-return category
    cat_df = summarize_by_dimension(df, "Category")
    if not cat_df.empty:
        high_ret_cat = cat_df.sort_values("Return_Rate_Pct", ascending=False).iloc[0]["Category"]
        candidates.append(
            (
                f"Reduce '{high_ret_cat}' Returns by 25%",
                "Returns & Quality",
                ScenarioParams(return_reduction_pct=25.0),
                df["Category"].eq(high_ret_cat),
                f"Addresses size/fit & quality returns in '{high_ret_cat}'.",
            )
        )

    # 4. Overall 20% return rate reduction
    candidates.append(
        (
            "Reduce Overall Returns by 20%",
            "Returns & Quality",
            ScenarioParams(return_reduction_pct=20.0),
            None,
            "Improves both kept revenue and return handling costs across all segments.",
        )
    )

    # 5. Negotiate 5% COGS reduction
    candidates.append(
        (
            "Negotiate 5% Unit Cost (COGS) Reduction",
            "Procurement",
            ScenarioParams(cogs_change_pct=-5.0),
            None,
            "Supplier renegotiation or mix shift toward higher-margin SKUs.",
        )
    )

    # 6. Optimize delivery cost by 15%
    candidates.append(
        (
            "Reduce Delivery Cost by 15%",
            "Logistics",
            ScenarioParams(delivery_change_pct=-15.0),
            None,
            "Carrier consolidation and route optimization.",
        )
    )

    rows = []
    for name, lever, params, mask, rationale in candidates:
        sim = simulate_scenario(df, params, scope_mask=mask)
        rows.append(
            {
                "Intervention": name,
                "Lever": lever,
                "Est_Profit_Gain_INR": sim["delta"]["contribution_profit"],
                "New_Profit_INR": sim["scenario"]["contribution_profit"],
                "New_Margin_Kept_Pct": sim["scenario"]["margin_kept_pct"],
                "Margin_Gain_pp": sim["delta"]["margin_kept_pct"],
                "Rationale": rationale,
            }
        )

    return pd.DataFrame(rows).sort_values("Est_Profit_Gain_INR", ascending=False).reset_index(drop=True)
