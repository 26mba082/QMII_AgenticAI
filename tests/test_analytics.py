"""Unit and integration tests for analytics.py and app.py."""

from __future__ import annotations

from pathlib import Path
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from analytics import (
    DatasetValidationError,
    ScenarioParams,
    compute_kpis,
    generate_management_insights,
    goal_seek,
    load_and_clean_csv,
    rank_interventions,
    simulate_scenario,
)


ROOT = Path(__file__).resolve().parent.parent


def _make_sample_csv_bytes(rows: list[dict]) -> bytes:
    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")


class AnalyticsTestCase(unittest.TestCase):
    def test_orders_csv_reconciliation_and_cleaning(self) -> None:
        orders_path = ROOT / "orders.csv"
        if not orders_path.exists():
            self.skipTest("Local orders.csv not present")
        df, report = load_and_clean_csv(orders_path.read_bytes())
        self.assertEqual(report.clean_rows, 30000)
        self.assertEqual(report.city_aliases_standardized, 529)
        self.assertNotIn("Bangalore", df["City"].unique())
        self.assertLess(report.reconciliation_max_abs_diff_inr, 1e-6)

    def test_invalid_files_raise_validation_error(self) -> None:
        with self.assertRaises(DatasetValidationError):
            load_and_clean_csv(b"")
        with self.assertRaises(DatasetValidationError):
            load_and_clean_csv(b"\xff\xfe\x00\x01")
        with self.assertRaises(DatasetValidationError) as ctx:
            load_and_clean_csv(b"Order_ID,City\n1,Pune\n")
        self.assertIn("Missing required column(s)", str(ctx.exception))

    def test_modified_compatible_dataset_not_hardcoded(self) -> None:
        csv_bytes = _make_sample_csv_bytes(
            [
                {
                    "Order_ID": "X1",
                    "Order_Date": "2026-01-10",
                    "Order_Hour": 11,
                    "City": "Jaipur",
                    "Category": "Books",
                    "Product": "Novel",
                    "Sales_Channel": "Partner",
                    "Campaign": "WinterRead",
                    "Units": 2,
                    "List_Price_INR": 500,
                    "Discount_Pct": 10.0,
                    "Gross_Sales_INR": 1000,
                    "Net_Sales_INR": 900.0,
                    "Unit_Cost_INR": 200.0,
                    "Delivery_Cost_INR": 50.0,
                    "Return_Handling_Cost_INR": 0.0,
                    "Delivery_Distance_km": 3.0,
                    "Promised_Delivery_Hours": 24,
                    "Actual_Delivery_Hours": 20.0,
                    "Returned": "No",
                    "Return_Reason": None,
                    "Customer_Rating": 4.5,
                    "Contribution_Profit_INR": 450.0,
                },
                {
                    "Order_ID": "X2",
                    "Order_Date": "2026-01-11",
                    "Order_Hour": 15,
                    "City": "Kochi",
                    "Category": "Sports",
                    "Product": "Racket",
                    "Sales_Channel": "App",
                    "Campaign": "Clearance",
                    "Units": 1,
                    "List_Price_INR": 1000,
                    "Discount_Pct": 40.0,
                    "Gross_Sales_INR": 1000,
                    "Net_Sales_INR": 600.0,
                    "Unit_Cost_INR": 500.0,
                    "Delivery_Cost_INR": 80.0,
                    "Return_Handling_Cost_INR": 100.0,
                    "Delivery_Distance_km": 6.0,
                    "Promised_Delivery_Hours": 24,
                    "Actual_Delivery_Hours": 36.0,
                    "Returned": "Yes",
                    "Return_Reason": "Defective",
                    "Customer_Rating": 2.0,
                    "Contribution_Profit_INR": -680.0,
                },
            ]
        )
        df, report = load_and_clean_csv(csv_bytes)
        self.assertEqual(report.clean_rows, 2)
        insights = generate_management_insights(df)
        joined = " ".join(i["title"] + " " + i["detail"] for i in insights)
        self.assertIn("WinterRead", joined)
        self.assertIn("Clearance", joined)
        self.assertIn("Defective", joined)

        # Baseline scenario identity
        sim_zero = simulate_scenario(df, ScenarioParams())
        for k, v in sim_zero["delta"].items():
            self.assertAlmostEqual(v, 0.0, places=9, msg=f"Non-zero baseline delta for {k}")

        # Goal seek: achievable
        gs_ok = goal_seek(df, target_type="profit", target_value=-100.0, max_discount_reduction_pp=15.0, max_return_reduction_pct=50.0)
        self.assertEqual(gs_ok.status, "achieved")
        self.assertGreaterEqual(gs_ok.achieved_profit, -100.0)

        # Goal seek: proven unattainable
        gs_fail = goal_seek(df, target_type="profit", target_value=5000.0, max_discount_reduction_pp=10.0, max_return_reduction_pct=20.0)
        self.assertEqual(gs_fail.status, "proven_unattainable")

        # Goal seek: non-zero elasticity -> no_solution_found
        gs_elast = goal_seek(df, target_type="profit", target_value=5000.0, max_discount_reduction_pp=10.0, max_return_reduction_pct=20.0, volume_elasticity=0.5)
        self.assertEqual(gs_elast.status, "no_solution_found")

        # Empty filtered dataframe safety
        empty_df = df.iloc[0:0]
        self.assertEqual(compute_kpis(empty_df)["orders"], 0.0)
        self.assertEqual(len(generate_management_insights(empty_df)), 1)
        self.assertTrue(rank_interventions(empty_df).empty)


class StreamlitAppTestCase(unittest.TestCase):
    def test_app_boots_without_local_dataset_and_isolates_sessions(self) -> None:
        at1 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
        at1.run()
        self.assertFalse(at1.exception)
        warnings = [w.value for w in at1.warning]
        self.assertTrue(any("No dataset uploaded yet" in w for w in warnings))

        at2 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=15)
        at2.run()
        self.assertFalse(at2.exception)
        self.assertNotIn("uploaded_df", at2.session_state)


if __name__ == "__main__":
    unittest.main()
