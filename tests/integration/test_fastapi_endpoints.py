"""Integration tests for FastAPI local endpoints."""
import unittest
from fastapi.testclient import TestClient
from backend.app.main import app


class TestFastAPIEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health_and_localhost_binding(self) -> None:
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["symbol"], "601899.SH")
        self.assertEqual(data["local_only_binding"], "127.0.0.1")
        self.assertFalse(data["broker_api_connected"])
        self.assertFalse(data["cloud_upload_enabled"])
        self.assertEqual(data["base_position_isolation"]["locked_base_capital_cny"], 700000.0)

    def test_index_html_loads_in_chinese(self) -> None:
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("紫金矿业", r.text)
        self.assertIn("700,000.00", r.text)

    def test_wizard_and_fee_comparison_endpoints(self) -> None:
        r = self.client.post(
            "/api/account/wizard",
            json={
                "actual_shares": 6250,
                "unit_cost_cny": 24.00,
                "sellable_shares_today": 6250,
                "initial_cash_cny": 150000.0,
                "stated_stock_market_value_cny": 150000.0,
                "confirm_discrepancy": True,
            },
        )
        self.assertEqual(r.status_code, 200)
        snap = r.json()
        self.assertEqual(snap["inventory"]["total_shares"], 6250)

        fee_r = self.client.get("/api/fees/compare?side=SELL&price=24.0&shares=4000")
        self.assertEqual(fee_r.status_code, 200)
        self.assertIn("net_commission_scenario", fee_r.json())
        self.assertIn("all_in_commission_scenario", fee_r.json())


if __name__ == "__main__":
    unittest.main()
