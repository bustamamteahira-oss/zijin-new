"""Dedicated P0 Account Safety audit verification tests (P0-1, P0-2, P0-3)."""
import math
import tempfile
import unittest
from pathlib import Path

from backend.app.database.db import DatabaseManager
from backend.app.account_ledger.ledger import AccountLedger, RESET_CONFIRM_PHRASE
from backend.app.trading_rules.ashare_rules import AShareTradingRules
from backend.app.fees.fee_engine import FeeEngine


class TestP0AccountSafetyAuditFixes(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp_dir.name)
        self.db_path = self.tmp_path / "p0_test.sqlite3"
        self.db = DatabaseManager(db_path=self.db_path)
        self.ledger = AccountLedger(db=self.db, rules=AShareTradingRules(), fee_engine=FeeEngine())

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_p0_1_wizard_blocks_reinitialization_and_requires_backed_up_reset(self) -> None:
        """P0-1: Once wizard is completed, calling setup_initial_inventory_wizard again MUST fail."""
        self.ledger.setup_initial_inventory_wizard(
            actual_shares=6000,
            unit_cost_cny=24.00,
            sellable_shares_today=6000,
            initial_cash_cny=150000.0,
            current_date="2026-05-11",
        )
        # Re-running wizard must raise RuntimeError and preserve 6000 shares
        with self.assertRaises(RuntimeError):
            self.ledger.setup_initial_inventory_wizard(
                actual_shares=100,
                unit_cost_cny=24.00,
                sellable_shares_today=100,
                initial_cash_cny=50000.0,
                current_date="2026-05-11",
            )
        snap = self.ledger.get_account_snapshot(mark_price=24.00, current_date="2026-05-11")
        self.assertEqual(snap["inventory"]["total_shares"], 6000)

        # Admin reset with backup succeeds and creates actual backup file
        res = self.ledger.reset_account_with_backup(
            confirm_phrase=RESET_CONFIRM_PHRASE,
            reason="测试备份重置流程",
        )
        backup_db = Path(res["backup_info"]["backup_dir"]) / self.db_path.name
        self.assertTrue(backup_db.exists())
        self.assertFalse(res["wizard_completed"])

    def test_p0_2_100k_cap_persists_in_sqlite_across_server_restarts(self) -> None:
        """P0-2: 100,000 CNY single-action cap MUST survive process restarts via SQLite persistence."""
        self.ledger.setup_initial_inventory_wizard(
            actual_shares=6250,
            unit_cost_cny=24.00,
            sellable_shares_today=6250,
            initial_cash_cny=150000.0,
            current_date="2026-05-11",
        )
        # Sub-order 1: sell 2,500 shares @ 24.00 = 60,000 CNY under action_id="ACT-SPLIT-01", signal_id="SIG-01"
        self.ledger.record_manual_fill(
            side="SELL",
            fill_price=24.00,
            fill_shares=2500,
            trade_date="2026-05-11",
            action_id="ACT-SPLIT-01",
            signal_id="SIG-01",
        )

        # SIMULATE FULL SERVER RESTART: construct a brand-new DatabaseManager & AccountLedger on same SQLite file
        restarted_db = DatabaseManager(db_path=self.db_path)
        restarted_ledger = AccountLedger(db=restarted_db, rules=AShareTradingRules(), fee_engine=FeeEngine())

        # Verify persisted cumulative notional is 60,000 CNY
        self.assertEqual(
            restarted_ledger.get_persisted_action_cumulative_amount("ACT-SPLIT-01", "SIG-01"),
            60000.0,
        )

        # Sub-order 2 after restart: 2,000 shares @ 24.00 = 48,000 CNY -> cumulative 108,000 > 100,000 -> MUST FAIL!
        with self.assertRaises(ValueError):
            restarted_ledger.record_manual_fill(
                side="SELL",
                fill_price=24.00,
                fill_shares=2000,
                trade_date="2026-05-11",
                action_id="ACT-SPLIT-01",
            )

        # Even if attacker changes action_id to "ACT-SPLIT-02" while referencing the same signal_id="SIG-01", MUST FAIL!
        with self.assertRaises(ValueError):
            restarted_ledger.record_manual_fill(
                side="SELL",
                fill_price=24.00,
                fill_shares=2000,
                trade_date="2026-05-11",
                action_id="ACT-SPLIT-02",
                signal_id="SIG-01",
            )

        # Valid sub-order 2 within remaining 40,000 CNY quota (1,600 shares @ 24.00 = 38,400 -> total 98,400 <= 100,000) succeeds
        snap = restarted_ledger.record_manual_fill(
            side="SELL",
            fill_price=24.00,
            fill_shares=1600,
            trade_date="2026-05-11",
            action_id="ACT-SPLIT-01",
            signal_id="SIG-01",
        )
        self.assertEqual(snap["inventory"]["total_shares"], 6250 - 2500 - 1600)

    def test_p0_3_ledger_blocks_negative_fees_zero_prices_nan_and_inf(self) -> None:
        """P0-3: Ledger layer itself rejects negative fees, <=0 prices, NaN, Inf, and absurdly large fees."""
        self.ledger.setup_initial_inventory_wizard(
            actual_shares=4000,
            unit_cost_cny=24.00,
            sellable_shares_today=4000,
            initial_cash_cny=150000.0,
            current_date="2026-05-11",
        )
        # 1. Negative actual_fee_override_cny
        with self.assertRaises(ValueError):
            self.ledger.record_manual_fill(
                side="BUY", fill_price=24.00, fill_shares=1000, actual_fee_override_cny=-100.0, trade_date="2026-05-11"
            )
        # 2. NaN / Inf fee
        for bad_fee in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                self.ledger.record_manual_fill(
                    side="BUY", fill_price=24.00, fill_shares=1000, actual_fee_override_cny=bad_fee, trade_date="2026-05-11"
                )
        # 3. Zero / negative / NaN / Inf price
        for bad_px in (0.0, -24.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.ledger.record_manual_fill(
                    side="BUY", fill_price=bad_px, fill_shares=1000, trade_date="2026-05-11"
                )
        # 4. Unreasonably high fee (> 10% of order notional & > 500 CNY)
        with self.assertRaises(ValueError):
            self.ledger.record_manual_fill(
                side="BUY", fill_price=24.00, fill_shares=1000, actual_fee_override_cny=5000.0, trade_date="2026-05-11"
            )


if __name__ == "__main__":
    unittest.main()
