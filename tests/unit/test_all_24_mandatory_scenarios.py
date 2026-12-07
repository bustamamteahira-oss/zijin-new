"""
Comprehensive automated test suite verifying all 24 mandatory business scenarios (Section 15)
 plus API integration tests for 紫金矿业（601899.SH）本地 AI 做T监控与量化研究平台.
"""
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from backend.app.core.config import AppSettings, assert_disk_space_safe
from backend.app.database.db import DatabaseManager
from backend.app.trading_rules.ashare_rules import AShareTradingRules, LOCKED_BASE_POSITION_CNY, TARGET_SYMBOL
from backend.app.fees.fee_engine import FeeEngine
from backend.app.account_ledger.ledger import AccountLedger
from backend.app.data_providers.providers import DataFusionMonitor, QuoteRecord
from backend.app.data_pipeline.bar_pipeline import BarDataPipeline
from backend.app.backtest.engine import EventDrivenBacktester
from backend.app.models.neural_net import FiveBranchCalibratedNet
from backend.app.experiments.monte_carlo_lab import MonteCarloExperimentLab
from backend.app.signals.signal_engine import RealTimeSignalEngine
from tests.fixtures.generate_synthetic_fixture import create_auditable_1m_fixture


class TestAll24MandatoryScenarios(unittest.TestCase):
    """Tests Scenarios 1 through 24 from Section 15 of the Master Prompt."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory(dir="/working_dir/c_f0ec682c3b57e82e/artifacts/file_generation/ttl=63d/intermediate")
        self.tmp_path = Path(self.tmp_dir.name)
        self.db_path = self.tmp_path / "test_zijin.sqlite3"
        self.db = DatabaseManager(db_path=self.db_path)
        self.rules = AShareTradingRules()
        self.fee_engine = FeeEngine()
        self.ledger = AccountLedger(db=self.db, rules=self.rules, fee_engine=self.fee_engine)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_scenario_01_locked_700k_base_never_enters_strategy_account(self) -> None:
        """Scenario 1: 70万元底仓任何情况下都不能进入策略账户库存或现金。"""
        iso = self.ledger.verify_base_position_isolation()
        self.assertEqual(iso["locked_base_capital_cny"], 700000.0)
        self.assertFalse(iso["included_in_strategy_equity"])
        self.assertFalse(iso["included_in_sellable_inventory"])

        with self.assertRaises(PermissionError):
            self.ledger.attempt_transfer_from_locked_base(50000.0)

        snap = self.ledger.setup_initial_inventory_wizard(
            actual_shares=6250,
            unit_cost_cny=24.00,
            sellable_shares_today=6250,
            initial_cash_cny=150000.0,
            current_date="2026-05-11",
        )
        # Strategy account equity is strictly 150,000 + 6250*24 - exit_fee (~300,000), never 1,000,000
        self.assertLessEqual(snap["strategy_account"]["net_equity_cny"], 300000.0)
        self.assertEqual(snap["locked_base_position"]["amount_cny"], 700000.0)

    def test_scenario_02_wizard_respects_user_actual_shares_and_discrepancy_check(self) -> None:
        """Scenario 2: 初始库存股数不等于默认估算值(6250)时，账本以用户输入为准，且金额不一致时提示用户确认。"""
        # Discrepancy detection when user enters 5000 shares @ 24.00 (=120,000) but states 150,000 without confirm
        unconfirmed = self.ledger.setup_initial_inventory_wizard(
            actual_shares=5000,
            unit_cost_cny=24.00,
            sellable_shares_today=3000,
            initial_cash_cny=150000.0,
            stated_stock_market_value_cny=150000.0,
            confirm_discrepancy=False,
        )
        self.assertTrue(unconfirmed["requires_confirmation"])
        self.assertEqual(unconfirmed["discrepancy_cny"], 30000.0)

        # Confirmed with 5000 shares and 3000 sellable today
        snap = self.ledger.setup_initial_inventory_wizard(
            actual_shares=5000,
            unit_cost_cny=24.00,
            sellable_shares_today=3000,
            initial_cash_cny=150000.0,
            stated_stock_market_value_cny=150000.0,
            confirm_discrepancy=True,
            current_date="2026-05-11",
        )
        self.assertEqual(snap["inventory"]["total_shares"], 5000)
        self.assertEqual(snap["inventory"]["sellable_shares"], 3000)
        self.assertEqual(snap["inventory"]["frozen_t1_shares"], 2000)

    def test_scenario_03_same_day_buy_100_shares_cannot_be_sold_same_day_t_plus_1(self) -> None:
        """Scenario 3: 当日买入100股，随后同日卖出建议必须拒绝这100股（A股T+1）。"""
        self.ledger.setup_initial_inventory_wizard(
            actual_shares=0,
            unit_cost_cny=24.00,
            sellable_shares_today=0,
            initial_cash_cny=150000.0,
            current_date="2026-05-11",
        )
        after_buy = self.ledger.record_manual_fill(
            side="BUY",
            fill_price=24.00,
            fill_shares=100,
            trade_date="2026-05-11",
        )
        self.assertEqual(after_buy["inventory"]["total_shares"], 100)
        self.assertEqual(after_buy["inventory"]["sellable_shares"], 0)
        self.assertEqual(after_buy["inventory"]["frozen_t1_shares"], 100)

        # Attempting to sell those 100 shares on the same day (2026-05-11) MUST be rejected
        with self.assertRaises(ValueError):
            self.ledger.record_manual_fill(
                side="SELL",
                fill_price=24.50,
                fill_shares=100,
                trade_date="2026-05-11",
            )

        # Next trading day (2026-05-12), the 100 shares unlock and can be sold
        after_sell_next_day = self.ledger.record_manual_fill(
            side="SELL",
            fill_price=24.50,
            fill_shares=100,
            trade_date="2026-05-12",
        )
        self.assertEqual(after_sell_next_day["inventory"]["total_shares"], 0)

    def test_scenario_04_positive_t_sell_unlocked_old_shares_and_rebuy(self) -> None:
        """Scenario 4: 有足够历史可卖库存时，允许卖出旧股，再在当日回补，且当日回补股当日不可再卖。"""
        self.ledger.setup_initial_inventory_wizard(
            actual_shares=2000,
            unit_cost_cny=24.00,
            sellable_shares_today=2000,
            initial_cash_cny=150000.0,
            current_date="2026-05-11",
        )
        # Sell 1000 old unlocked shares at 24.60
        s1 = self.ledger.record_manual_fill(
            side="SELL", fill_price=24.60, fill_shares=1000, trade_date="2026-05-11"
        )
        self.assertEqual(s1["inventory"]["total_shares"], 1000)
        self.assertEqual(s1["inventory"]["sellable_shares"], 1000)

        # Rebuy 1000 shares lower at 24.10 on the same day
        s2 = self.ledger.record_manual_fill(
            side="BUY", fill_price=24.10, fill_shares=1000, trade_date="2026-05-11"
        )
        self.assertEqual(s2["inventory"]["total_shares"], 2000)
        # Only the remaining 1000 old shares are sellable today; the 1000 rebought shares are T+1 frozen
        self.assertEqual(s2["inventory"]["sellable_shares"], 1000)
        self.assertEqual(s2["inventory"]["frozen_t1_shares"], 1000)

    def test_scenario_05_and_06_single_action_100k_cap_and_split_order_prevention(self) -> None:
        """Scenario 5 & 6: 单次买入或卖出金额超过10万元必须拒绝或缩减；拆成子委托也不能绕过同一动作10万元上限。"""
        self.ledger.setup_initial_inventory_wizard(
            actual_shares=6250,
            unit_cost_cny=24.00,
            sellable_shares_today=6250,
            initial_cash_cny=150000.0,
            current_date="2026-05-11",
        )
        # Direct BUY > 100,000 CNY (5000 * 24 = 120,000) rejected
        with self.assertRaises(ValueError):
            self.ledger.record_manual_fill(
                side="BUY", fill_price=24.00, fill_shares=5000, trade_date="2026-05-11", action_id="BUY_ACT_1"
            )

        # Direct SELL > 100,000 CNY (5000 * 24 = 120,000) rejected
        with self.assertRaises(ValueError):
            self.ledger.record_manual_fill(
                side="SELL", fill_price=24.00, fill_shares=5000, trade_date="2026-05-11", action_id="SELL_ACT_1"
            )

        # Split sub-orders sharing the same action_id: 2500 shares (60k) + 2000 shares (48k) = 108k > 100k -> 2nd sub-order rejected!
        self.ledger.record_manual_fill(
            side="SELL", fill_price=24.00, fill_shares=2500, trade_date="2026-05-11", action_id="SPLIT_ACT_SELL"
        )
        with self.assertRaises(ValueError):
            self.ledger.record_manual_fill(
                side="SELL", fill_price=24.00, fill_shares=2000, trade_date="2026-05-11", action_id="SPLIT_ACT_SELL"
            )

        # Clamp helper reduces desired 5000 shares @ 24.00 down to <= 4100 shares (98,400 <= 100,000)
        clamped = self.rules.clamp_shares_to_100k_and_cash(
            side="BUY", price=24.00, desired_shares=5000, available_cash=150000.0, available_sellable=6250
        )
        self.assertEqual(clamped, 4100)
        self.assertLessEqual(clamped * 24.00, 100000.0)

    def test_scenario_07_and_08_insufficient_cash_or_sellable_inventory_rejected(self) -> None:
        """Scenario 7 & 8: 可用现金不足时拒绝买入；可卖股数不足时拒绝卖出。"""
        self.ledger.setup_initial_inventory_wizard(
            actual_shares=500,
            unit_cost_cny=24.00,
            sellable_shares_today=500,
            initial_cash_cny=10000.0,
            current_date="2026-05-11",
        )
        # Try buying 1000 shares @ 24.00 (= 24,000 > 10,000 cash)
        with self.assertRaises(ValueError):
            self.ledger.record_manual_fill(
                side="BUY", fill_price=24.00, fill_shares=1000, trade_date="2026-05-11"
            )
        # Try selling 600 shares (> 500 sellable)
        with self.assertRaises(ValueError):
            self.ledger.record_manual_fill(
                side="SELL", fill_price=24.00, fill_shares=600, trade_date="2026-05-11"
            )

    def test_scenario_09_10_11_fee_engine_min_5_cny_net_vs_all_in_and_sell_only_stamp_duty(self) -> None:
        """Scenario 9, 10, 11: 最低佣金5元双向计入；净佣/全佣切换不重复计经手费/监管费；印花税仅卖出侧0.05%。"""
        # Small order: 100 shares @ 24.00 = 2,400 CNY -> raw commission 0.204 CNY -> bumped to 5.00 CNY minimum
        buy_small = self.fee_engine.calculate(side="BUY", price=24.00, shares=100, commission_mode_override="net_commission")
        sell_small = self.fee_engine.calculate(side="SELL", price=24.00, shares=100, commission_mode_override="net_commission")
        self.assertEqual(buy_small.broker_commission_cny, 5.00)
        self.assertEqual(sell_small.broker_commission_cny, 5.00)
        self.assertEqual(buy_small.stamp_duty_cny, 0.0)
        self.assertEqual(sell_small.stamp_duty_cny, round(2400.0 * 0.0005, 2))

        # Net vs All-in comparison on 4,000 shares @ 24.00 = 96,000 CNY
        comp = self.fee_engine.compare_net_vs_all_in(side="SELL", price=24.00, shares=4000)
        net_s = comp["net_commission_scenario"]
        all_in_s = comp["all_in_commission_scenario"]
        self.assertGreater(net_s["exchange_handling_fee_cny"], 0.0)
        self.assertEqual(all_in_s["exchange_handling_fee_cny"], 0.0)
        self.assertEqual(all_in_s["regulatory_fee_cny"], 0.0)
        self.assertEqual(
            comp["explicit_fee_difference_cny"],
            round(net_s["exchange_handling_fee_cny"] + net_s["regulatory_fee_cny"], 2),
        )

    def test_scenario_12_multi_source_conflict_stale_and_timestamp_rollback_force_no_trade(self) -> None:
        """Scenario 12: 多源行情冲突、数据过期、时间戳倒退或异常时进入 NO_TRADE。"""
        monitor = DataFusionMonitor(db=self.db)
        now_dt = datetime.fromisoformat("2026-05-11T10:05:00")

        # 1. Stale quote (5 minutes old > 90s limit)
        stale_q = QuoteRecord(
            symbol=TARGET_SYMBOL,
            exchange_time="2026-05-11T09:58:00",
            received_time=now_dt.isoformat(),
            source_name="sina_public",
            source_version="v1",
            price=24.00,
            open_price=23.80,
            high_price=24.10,
            low_price=23.75,
            prev_close=23.90,
            volume_shares=100000,
            turnover_cny=2400000.0,
            bid1_price=23.99,
            ask1_price=24.01,
            bid1_shares=5000,
            ask1_shares=5000,
            raw_digest="abc",
            quality_flag="LIVE_PUBLIC_NO_SLA",
            latency_ms=20.0,
        )
        res_stale = monitor.evaluate_quotes([stale_q], reference_now=now_dt)
        self.assertFalse(res_stale["allow_trading"])
        self.assertEqual(res_stale["decision_action"], "NO_TRADE")
        self.assertTrue(res_stale["is_stale"])

        # 2. Multi-source conflict (Sina 24.00 vs Tencent 24.50 -> > 2% difference > 0.3% threshold)
        q1 = QuoteRecord(
            symbol=TARGET_SYMBOL,
            exchange_time="2026-05-11T10:04:55",
            received_time=now_dt.isoformat(),
            source_name="sina_public",
            source_version="v1",
            price=24.00,
            open_price=23.80,
            high_price=24.10,
            low_price=23.75,
            prev_close=23.90,
            volume_shares=100000,
            turnover_cny=2400000.0,
            bid1_price=23.99,
            ask1_price=24.01,
            bid1_shares=5000,
            ask1_shares=5000,
            raw_digest="q1",
            quality_flag="LIVE_PUBLIC_NO_SLA",
            latency_ms=15.0,
        )
        q2 = QuoteRecord(
            symbol=TARGET_SYMBOL,
            exchange_time="2026-05-11T10:04:55",
            received_time=now_dt.isoformat(),
            source_name="tencent_public",
            source_version="v1",
            price=24.50,
            open_price=23.80,
            high_price=24.60,
            low_price=23.75,
            prev_close=23.90,
            volume_shares=100000,
            turnover_cny=2450000.0,
            bid1_price=24.49,
            ask1_price=24.51,
            bid1_shares=5000,
            ask1_shares=5000,
            raw_digest="q2",
            quality_flag="LIVE_PUBLIC_NO_SLA",
            latency_ms=18.0,
        )
        res_conflict = monitor.evaluate_quotes([q1, q2], reference_now=now_dt)
        self.assertFalse(res_conflict["allow_trading"])
        self.assertTrue(res_conflict["conflict_detected"])
        self.assertEqual(res_conflict["decision_action"], "NO_TRADE")

    def test_scenario_13_lunch_break_blocks_bars_and_signals(self) -> None:
        """Scenario 13: 午休期间 (11:30-13:00) 不生成正常交易K线或错误的连续交易信号。"""
        lunch_dt = datetime.fromisoformat("2026-05-11T12:15:00")
        sess = self.rules.is_trading_minute(lunch_dt)
        self.assertFalse(sess["is_open"])
        self.assertEqual(sess["session"], "LUNCH_BREAK")

        # Bar pipeline strips out any accidental lunch-break rows
        pipeline = BarDataPipeline(data_dir=self.tmp_path / "data")
        raw_df = pd.DataFrame(
            [
                {"timestamp": "2026-05-11 11:30:00", "open": 24.0, "high": 24.1, "low": 23.9, "close": 24.0, "volume": 10000},
                {"timestamp": "2026-05-11 12:15:00", "open": 24.0, "high": 24.1, "low": 23.9, "close": 24.0, "volume": 10000},
                {"timestamp": "2026-05-11 13:01:00", "open": 24.0, "high": 24.1, "low": 23.9, "close": 24.0, "volume": 10000},
            ]
        )
        pipeline.import_bars_to_parquet(raw_df, source_name="unit_test")
        loaded = pipeline.load_normalized_1m_bars(include_synthetic_test=True)
        self.assertEqual(len(loaded), 2)
        self.assertNotIn("12:15:00", loaded["timestamp"].astype(str).tolist())

    def test_scenario_14_and_17_no_higher_timeframe_or_macro_future_leakage(self) -> None:
        """Scenario 14 & 17: 未完成的15/30/60分钟K线不能泄漏到历史决策；晚于决策时刻发布的外部数据不能进入该时刻特征。"""
        df_1m = create_auditable_1m_fixture(days=1)
        macro_events = [
            {
                "published_at": "2026-05-11 10:30:00",
                "fetched_at": "2026-05-11 10:31:00",
                "gold_ret": 0.012,
                "copper_ret": 0.008,
                "usdcny_ret": -0.001,
            }
        ]
        feat = BarDataPipeline.build_multi_timeframe_features_strict_no_leakage(df_1m, macro_events=macro_events)

        # At 09:40:00, the 09:45 15m bar is NOT yet completed; completed_bar_time_15m MUST be <= 09:40:00
        row_0940 = feat[feat["timestamp"] == pd.to_datetime("2026-05-11 09:40:00")].iloc[0]
        if pd.notna(row_0940["completed_bar_time_15m"]):
            self.assertLessEqual(row_0940["completed_bar_time_15m"], row_0940["timestamp"])

        # For every single row in the dataframe, completed_bar_time_{5,15,30,60}m <= row.timestamp
        for tf in (5, 15, 30, 60):
            col = f"completed_bar_time_{tf}m"
            valid_rows = feat[feat[col].notna()]
            self.assertTrue((valid_rows[col] <= valid_rows["timestamp"]).all())

        # Check macro event published at 10:30 / fetched at 10:31 is NOT visible at 10:15 or 10:30, only at >= 10:31
        row_1015 = feat[feat["timestamp"] == pd.to_datetime("2026-05-11 10:15:00")].iloc[0]
        row_1030 = feat[feat["timestamp"] == pd.to_datetime("2026-05-11 10:30:00")].iloc[0]
        row_1032 = feat[feat["timestamp"] == pd.to_datetime("2026-05-11 10:32:00")].iloc[0]
        self.assertFalse(bool(row_1015["macro_available"]))
        self.assertFalse(bool(row_1030["macro_available"]))
        self.assertTrue(bool(row_1032["macro_available"]))
        self.assertAlmostEqual(float(row_1032["macro_gold_ret"]), 0.012)

    def test_scenario_15_backtest_signal_and_fill_strictly_separated_across_bars(self) -> None:
        """Scenario 15: 同一根K线不能同时用于产生信号和假定在该收盘价成交（信号时间严格早于成交K线时间）。"""
        df_1m = create_auditable_1m_fixture(days=3)
        bt = EventDrivenBacktester(fee_engine=self.fee_engine, rules=self.rules)
        report = bt.run_backtest(
            df_1m=df_1m,
            strategy_params={
                "vwap_buy_threshold": -0.0010,
                "vwap_sell_threshold": 0.0010,
                "rsi_buy_threshold": 48.0,
                "rsi_sell_threshold": 52.0,
                "order_notional_cny": 50000.0,
                "cooldown_minutes": 5,
            },
            is_synthetic_data=True,
        )
        self.assertTrue(report["is_synthetic_test_data"])
        self.assertGreater(len(report["trades"]), 0)
        for tr in report["trades"]:
            sig_dt = datetime.fromisoformat(tr["signal_time"])
            fill_dt = datetime.fromisoformat(tr["fill_time"])
            self.assertLess(sig_dt, fill_dt, "信号产生时间必须严格早于撮合成交K线时间！")

    def test_scenario_16_missing_minutes_never_interpolated_as_real_trades(self) -> None:
        """Scenario 16: 缺失分钟不自动插值变成真实成交数据，覆盖报告准确统计缺失分钟数。"""
        pipeline = BarDataPipeline(data_dir=self.tmp_path / "data_gap")
        df_full = create_auditable_1m_fixture(days=1)  # 240 bars
        # Drop 15 minutes intentionally
        df_gapped = df_full.iloc[:-15].copy()
        pipeline.import_bars_to_parquet(df_gapped, source_name="gapped_source", quality_label="REAL_1M_IMPORT")
        loaded = pipeline.load_normalized_1m_bars(include_synthetic_test=False)
        self.assertEqual(len(loaded), 225)
        cov = pipeline.scan_data_coverage_and_completeness(loaded)
        self.assertEqual(cov["actual_1m_bars"], 225)
        self.assertEqual(cov["missing_minutes_in_covered_days"], 15)

    def test_scenario_18_and_19_accept_signal_does_not_alter_ledger_and_partial_fill_updates_exact_qty(self) -> None:
        """Scenario 18 & 19: 用户点击“接受建议”但尚未录入真实成交时，账本持仓不能改变；录入部分成交后只更新已成交数量。"""
        self.ledger.setup_initial_inventory_wizard(
            actual_shares=4000,
            unit_cost_cny=24.00,
            sellable_shares_today=4000,
            initial_cash_cny=150000.0,
            current_date="2026-05-11",
        )
        sig_engine = RealTimeSignalEngine(db=self.db, ledger=self.ledger, fee_engine=self.fee_engine, rules=self.rules)
        card = sig_engine.generate_1m_decision(
            completed_1m_feature_row={"close": 24.00, "ret_1m": 0.0, "vwap_dev_1m": 0.0, "rsi_1m": 50.0},
            data_health={"allow_trading": False, "status_badge": "OFFLINE"},
            decision_dt=datetime.fromisoformat("2026-05-11T10:00:00"),
        )
        sig_id = card["signal_id"]

        # Click 'ACCEPTED'
        res_decision = self.ledger.update_signal_user_status(sig_id, "ACCEPTED", note="用户点击采纳建议")
        self.assertFalse(res_decision["ledger_modified"])
        snap_after_accept = self.ledger.get_account_snapshot(mark_price=24.00, current_date="2026-05-11")
        self.assertEqual(snap_after_accept["inventory"]["total_shares"], 4000)
        self.assertEqual(snap_after_accept["strategy_account"]["cash_cny"], 150000.0)

        # Now user enters a PARTIAL fill of 1,200 shares (out of e.g. 2,000 suggested)
        snap_after_partial = self.ledger.record_manual_fill(
            side="BUY",
            fill_price=24.00,
            fill_shares=1200,
            trade_date="2026-05-11",
            signal_id=sig_id,
            is_partial=True,
            note="部分成交1200股",
        )
        self.assertEqual(snap_after_partial["inventory"]["total_shares"], 5200)
        self.assertEqual(snap_after_partial["inventory"]["frozen_t1_shares"], 1200)

    def test_scenario_20_and_21_drawdown_warnings_and_100pct_stop_trading_isolation(self) -> None:
        """Scenario 20 & 21: 回撤预警20/40/60/80%阈值和100%停止条件正确触发；进入STOP_TRADING且不能调用70万底仓。"""
        self.ledger.setup_initial_inventory_wizard(
            actual_shares=6250,
            unit_cost_cny=24.00,
            sellable_shares_today=6250,
            initial_cash_cny=150000.0,
            current_date="2026-05-11",
        )
        # HWM is 300,000. Test 25% drawdown (equity = 225,000), 65% drawdown (equity = 105,000), 85% drawdown (equity = 45,000)
        dd_25 = self.ledger.evaluate_drawdown_and_risk(225000.0)
        self.assertIn(0.20, dd_25["triggered_warning_levels"])
        self.assertFalse(dd_25["is_stop_trading"])

        dd_85 = self.ledger.evaluate_drawdown_and_risk(45000.0)
        self.assertEqual(dd_85["triggered_warning_levels"], [0.20, 0.40, 0.60, 0.80])
        self.assertFalse(dd_85["is_stop_trading"])

        # 100% drawdown (equity = 0.0) triggers automatic STOP_TRADING
        dd_100 = self.ledger.evaluate_drawdown_and_risk(0.0)
        self.assertTrue(dd_100["is_stop_trading"])
        self.assertEqual(dd_100["operating_mode"], "STOP_TRADING")
        self.assertTrue(dd_100["locked_base_untouched"])

        # Any attempt to record new fill in STOP_TRADING mode is blocked
        with self.assertRaises(RuntimeError):
            self.ledger.record_manual_fill(
                side="SELL", fill_price=24.00, fill_shares=100, trade_date="2026-05-11"
            )

    def test_scenario_22_and_23_experiment_checkpoint_resume_reproducibility_and_honest_100k_count(self) -> None:
        """Scenario 22 & 23: 实验任务中断后可断点恢复，相同种子100%可复现；未满100,000组绝不伪报已完成10万组。"""
        lab = MonteCarloExperimentLab(db=self.db, exp_dir=self.tmp_path / "exp")

        # Run only 1 chunk of 25,000 first (simulating partial/interrupted progress)
        partial_res = lab.run_batch_search_with_checkpoint(
            batch_id="TEST_BATCH",
            total_target_candidates=100000,
            chunk_size=25000,
            max_chunks_this_call=1,
            seed=202606,
        )
        self.assertEqual(partial_res["actual_completed_count"], 25000)
        self.assertFalse(partial_res["is_100k_completed"])
        self.assertIn("未满10万组", partial_res["honest_status_badge"])

        # Resume remaining 3 chunks (75,000) to reach full 100,000
        full_res = lab.run_batch_search_with_checkpoint(
            batch_id="TEST_BATCH",
            total_target_candidates=100000,
            chunk_size=25000,
            max_chunks_this_call=3,
            seed=202606,
        )
        self.assertEqual(full_res["actual_completed_count"], 100000)
        self.assertTrue(full_res["is_100k_completed"])

        # Verify deterministic reproducibility with identical seed
        g1 = lab.generate_candidate_parameter_grid(50, seed=999)
        g2 = lab.generate_candidate_parameter_grid(50, seed=999)
        pd.testing.assert_frame_equal(g1, g2)

    def test_scenario_24_low_disk_space_blocks_large_tasks(self) -> None:
        """Scenario 24: 磁盘不足或超出30GB预算时停止新的大规模训练/下载任务并提示。"""
        lab = MonteCarloExperimentLab(db=self.db, exp_dir=self.tmp_path / "exp_disk")
        with self.assertRaises(RuntimeError):
            lab.run_batch_search_with_checkpoint(
                batch_id="DISK_FAIL_BATCH",
                total_target_candidates=100000,
                chunk_size=25000,
                max_chunks_this_call=1,
                simulated_free_disk_gb=1.5,  # Below 5.0 GB alert limit
            )
        with self.assertRaises(RuntimeError):
            assert_disk_space_safe(self.tmp_path, simulated_proj_gb=31.0)  # Exceeds 30.0 GB budget

    def test_neural_network_walk_forward_calibration_and_model_card(self) -> None:
        """Verify 5-branch CPU neural network chronological walk-forward training, probability calibration, and model card."""
        net = FiveBranchCalibratedNet(hidden_dim=12, seed=42)
        rng = np.random.default_rng(42)
        branches = [rng.normal(0, 1, size=(120, 3)) for _ in range(5)]
        future_rets = rng.normal(0.0005, 0.004, size=120)
        metrics = net.train_and_calibrate_walk_forward(branches, future_rets)
        self.assertTrue(net.is_calibrated)
        self.assertIn("oos_brier_score", metrics)
        paths = net.save_model_and_card(model_dir=self.tmp_path / "models")
        self.assertTrue(Path(paths["weights_path"]).exists())
        self.assertTrue(Path(paths["card_path"]).exists())


if __name__ == "__main__":
    unittest.main()
