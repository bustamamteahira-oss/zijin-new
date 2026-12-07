"""Integration tests for FastAPI local endpoints with strict temporary DB isolation (P0-1)."""
import tempfile
import unittest
from pathlib import Path
from fastapi.testclient import TestClient
from backend.app.core.config import DB_PATH
from backend.app.main import create_app


class TestFastAPIEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.test_db_path = self.tmp_path / "isolated_integration_test.sqlite3"
        self.test_data_dir = self.tmp_path / "data"
        self.app = create_app(
            db_path=self.test_db_path,
            data_dir=self.test_data_dir,
            is_test_env=True,
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_p0_1_hard_isolation_blocks_production_db_in_test_mode(self) -> None:
        """P0-1: Test mode must strictly refuse connecting to the default production DB."""
        with self.assertRaises(RuntimeError):
            create_app(db_path=DB_PATH, is_test_env=True)
        self.assertNotEqual(Path(self.app.state.db_path).resolve(), DB_PATH.resolve())

    def test_health_and_localhost_binding(self) -> None:
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["symbol"], "601899.SH")
        self.assertEqual(data["local_only_binding"], "127.0.0.1")
        self.assertFalse(data["broker_api_connected"])
        self.assertFalse(data["cloud_upload_enabled"])
        self.assertTrue(data["is_test_env"])
        self.assertEqual(data["base_position_isolation"]["locked_base_capital_cny"], 700000.0)

    def test_index_html_loads_in_chinese(self) -> None:
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("紫金矿业", r.text)
        self.assertIn("700,000.00", r.text)

    def test_p0_1_wizard_runs_once_blocks_reinit_and_supports_backed_up_admin_reset(self) -> None:
        payload = {
            "actual_shares": 6250,
            "unit_cost_cny": 24.00,
            "sellable_shares_today": 6250,
            "initial_cash_cny": 150000.0,
            "stated_stock_market_value_cny": 150000.0,
            "confirm_discrepancy": True,
        }
        r1 = self.client.post("/api/account/wizard", json=payload)
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.json()["inventory"]["total_shares"], 6250)

        # Second call to wizard MUST be rejected (400) so existing account is never silently wiped
        r2 = self.client.post("/api/account/wizard", json=payload)
        self.assertEqual(r2.status_code, 400)
        self.assertIn("安全拦截", r2.json()["detail"])

        # Admin reset with wrong phrase MUST be rejected (403)
        r_bad_reset = self.client.post(
            "/api/account/admin/reset",
            json={"confirm_phrase": "WRONG", "reason": "test"},
        )
        self.assertEqual(r_bad_reset.status_code, 403)

        # Admin reset with valid phrase creates local backup and unlocks wizard
        r_ok_reset = self.client.post(
            "/api/account/admin/reset",
            json={
                "confirm_phrase": "CONFIRM_RESET_STRATEGY_ACCOUNT",
                "reason": "集成测试验证带备份重置",
            },
        )
        self.assertEqual(r_ok_reset.status_code, 200)
        backup_dir = Path(r_ok_reset.json()["backup_info"]["backup_dir"])
        self.assertTrue(backup_dir.exists())

        # Now wizard can run cleanly again
        r3 = self.client.post("/api/account/wizard", json=payload)
        self.assertEqual(r3.status_code, 200)

    def test_p0_3_manual_fill_api_rejects_invalid_numeric_inputs(self) -> None:
        self.client.post(
            "/api/account/wizard",
            json={
                "actual_shares": 4000,
                "unit_cost_cny": 24.00,
                "sellable_shares_today": 4000,
                "initial_cash_cny": 150000.0,
            },
        )
        # Negative fee rejected by Pydantic (422)
        r_neg_fee = self.client.post(
            "/api/account/manual_fill",
            json={"side": "BUY", "fill_price": 24.0, "fill_shares": 1000, "actual_fee_override_cny": -50.0},
        )
        self.assertEqual(r_neg_fee.status_code, 422)

        # Zero / negative price rejected (422)
        r_zero_px = self.client.post(
            "/api/account/manual_fill",
            json={"side": "BUY", "fill_price": 0.0, "fill_shares": 1000},
        )
        self.assertEqual(r_zero_px.status_code, 422)

        # Fee comparison endpoint works
        fee_r = self.client.get("/api/fees/compare?side=SELL&price=24.0&shares=4000")
        self.assertEqual(fee_r.status_code, 200)
        self.assertIn("net_commission_scenario", fee_r.json())


if __name__ == "__main__":
    unittest.main()
