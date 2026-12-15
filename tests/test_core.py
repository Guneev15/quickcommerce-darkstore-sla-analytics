"""Unit tests for Quick-Commerce Dark-Store SLA & Rider Bottleneck Analytics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.analytics import (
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
from src.data_generator import NUM_ORDERS, SEED, build_dataset


class TestDarkStoreSLAAnalytics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.data_dir = Path(cls._tmpdir.name)
        cls.stores_df, cls.skus_df, cls.orders_df = build_dataset(cls.data_dir, seed=SEED)
        cls.db_path = cls.data_dir / "darkstore.db"

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_dataset_schema_and_determinism(self) -> None:
        self.assertEqual(len(self.stores_df), 6)
        self.assertEqual(len(self.skus_df), 120)
        self.assertEqual(len(self.orders_df), NUM_ORDERS)
        self.assertTrue(self.db_path.exists())
        self.assertTrue((self.data_dir / "orders.csv").exists())

        # Arithmetic and SLA flag integrity
        stage_sum = (
            self.orders_df["pick_pack_min"]
            + self.orders_df["rider_wait_min"]
            + self.orders_df["transit_min"]
        )
        max_diff = (self.orders_df["total_delivery_min"] - stage_sum).abs().max()
        self.assertLessEqual(max_diff, 0.02)

        expected_flag = (self.orders_df["total_delivery_min"] > 12.0).astype(int)
        self.assertTrue((self.orders_df["sla_breach_flag"] == expected_flag).all())

    def test_sqlite_filtered_loads(self) -> None:
        stores = load_stores(self.db_path)
        skus = load_skus(self.db_path)
        self.assertEqual(len(stores), 6)
        self.assertEqual(len(skus), 120)

        rain_orders = load_filtered_orders(
            self.db_path,
            zones=["West Zone"],
            weather_conditions=["Heavy Rain"],
            time_windows=["Evening Peak"],
        )
        self.assertGreater(len(rain_orders), 0)
        self.assertTrue((rain_orders["zone"] == "West Zone").all())
        self.assertTrue((rain_orders["weather_condition"] == "Heavy Rain").all())
        self.assertTrue((rain_orders["time_window"] == "Evening Peak").all())

    def test_sla_decomposition_and_bottleneck_attribution(self) -> None:
        all_orders = load_filtered_orders(self.db_path)
        stages = compute_sla_stage_decomposition(all_orders)
        self.assertEqual(len(stages), 4)
        self.assertTrue((stages["p90_min"] >= stages["p50_min"]).all())

        summary = compute_store_sla_summary(all_orders)
        self.assertEqual(len(summary), 6)

        bn = compute_store_bottleneck_attribution(all_orders).set_index("store_id")
        self.assertIn("Picker Understaffing", bn.loc["DS-BLR-KOR", "primary_bottleneck"])
        self.assertIn("Rider Dispatch Queue", bn.loc["DS-MUM-POW", "primary_bottleneck"])
        self.assertIn("Transit & Weather", bn.loc["DS-MUM-AND", "primary_bottleneck"])

        matrix = compute_store_hour_breach_matrix(all_orders)
        self.assertEqual(matrix.shape, (6, 24))

    def test_sku_quadrant_classification(self) -> None:
        quad_df, s_thr, sp_thr = classify_sku_inventory_quadrant(self.skus_df)
        self.assertGreater(s_thr, 0)
        self.assertGreater(sp_thr, 0)
        self.assertEqual(len(quad_df["quadrant"].unique()), 4)

    def test_what_if_ops_simulator(self) -> None:
        all_orders = load_filtered_orders(self.db_path)
        baseline = simulate_ops_intervention(all_orders, extra_pickers_pct=0, extra_riders_pct=0)
        self.assertEqual(baseline["orders_saved"], 0)
        self.assertEqual(baseline["baseline_p90_min"], baseline["projected_p90_min"])

        improved = simulate_ops_intervention(all_orders, extra_pickers_pct=30, extra_riders_pct=25)
        self.assertLess(improved["projected_p90_min"], improved["baseline_p90_min"])
        self.assertLess(improved["projected_breach_pct"], improved["baseline_breach_pct"])
        self.assertGreater(improved["orders_saved"], 500)
        self.assertGreater(improved["gmv_protected_inr"], 0)


if __name__ == "__main__":
    unittest.main()
