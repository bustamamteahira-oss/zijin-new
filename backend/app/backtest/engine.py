"""
Event-Driven 1-Minute Backtest Engine for 601899.SH with strict temporal safety:
- Rule #15: Signal generated at completed bar t can NEVER execute at bar t's close;
  it is matched against bar t+1 (next tradable minute bar) with conservative OHLCV fill rules.
- Enforces A-Share T+1 lot unlocking across trading dates.
- Enforces 700,000 CNY locked base position isolation (never enters backtest equity).
- Enforces 100,000 CNY single action cap, min 5 CNY commission, stamp duty on SELL only,
  and 3 slippage scenarios (baseline 2bp, conservative 5bp, stress 10bp).
- Separates Positive-T (正T: sell unlocked old stock first, buy back lower) and
  Reverse-T (反T: buy first with cash, sell pre-existing unlocked stock higher).
"""
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
import numpy as np
import pandas as pd
from backend.app.trading_rules.ashare_rules import AShareTradingRules, TARGET_SYMBOL, LOCKED_BASE_POSITION_CNY
from backend.app.fees.fee_engine import FeeEngine
from backend.app.data_pipeline.bar_pipeline import BarDataPipeline


@dataclass
class SimLot:
    acquire_date: str
    unlock_date: str
    shares: int
    unit_cost: float
    entry_fee: float


class EventDrivenBacktester:
    """Temporally safe event-driven minute backtest engine for 601899.SH."""

    def __init__(
        self,
        initial_cash_cny: float = 150000.0,
        initial_shares: int = 6250,
        initial_unit_cost_cny: float = 24.00,
        initial_sellable_shares: int = 6250,
        fee_engine: Optional[FeeEngine] = None,
        rules: Optional[AShareTradingRules] = None,
    ) -> None:
        self.initial_cash_cny = initial_cash_cny
        self.initial_shares = initial_shares
        self.initial_unit_cost_cny = initial_unit_cost_cny
        self.initial_sellable_shares = initial_sellable_shares
        self.initial_equity_cny = round(initial_cash_cny + initial_shares * initial_unit_cost_cny, 2)
        self.fee_engine = fee_engine or FeeEngine()
        self.rules = rules or AShareTradingRules()

    def run_backtest(
        self,
        df_1m: pd.DataFrame,
        strategy_params: Optional[Dict[str, Any]] = None,
        commission_mode: str = "net_commission",
        slippage_scenario: str = "conservative",
        custom_slippage_bp: Optional[float] = None,
        max_bar_participation_rate: float = 0.15,
        is_synthetic_data: bool = False,
    ) -> Dict[str, Any]:
        if df_1m.empty or len(df_1m) < 2:
            raise ValueError("回测数据不足（至少需要2根1分钟K线以确保信号与成交分离）。")

        params = strategy_params or {
            "vwap_buy_threshold": -0.0035,
            "vwap_sell_threshold": 0.0035,
            "rsi_buy_threshold": 38.0,
            "rsi_sell_threshold": 62.0,
            "order_notional_cny": 60000.0,
            "cooldown_minutes": 15,
        }

        pipeline = BarDataPipeline()
        feat_df = pipeline.build_multi_timeframe_features_strict_no_leakage(df_1m)
        cov = pipeline.scan_data_coverage_and_completeness(df_1m, include_synthetic_test=True)
        synthetic_flag = is_synthetic_data or cov.get("is_synthetic_fixture", False)

        cash = float(self.initial_cash_cny)
        first_date_str = feat_df["timestamp"].iloc[0].strftime("%Y-%m-%d")
        lots: List[SimLot] = []
        if self.initial_sellable_shares > 0:
            lots.append(
                SimLot(
                    acquire_date="INITIAL_IMPORT",
                    unlock_date=first_date_str,
                    shares=self.initial_sellable_shares,
                    unit_cost=self.initial_unit_cost_cny,
                    entry_fee=0.0,
                )
            )
        frozen_init = self.initial_shares - self.initial_sellable_shares
        if frozen_init > 0:
            lots.append(
                SimLot(
                    acquire_date="INITIAL_IMPORT",
                    unlock_date="9999-12-31",
                    shares=frozen_init,
                    unit_cost=self.initial_unit_cost_cny,
                    entry_fee=0.0,
                )
            )

        pending_order: Optional[Dict[str, Any]] = None
        trades: List[Dict[str, Any]] = []
        equity_curve: List[Dict[str, Any]] = []
        hwm = self.initial_equity_cny
        max_dd_pct = 0.0
        max_dd_duration_bars = 0
        cur_dd_bars = 0

        total_buy_amount = 0.0
        total_sell_amount = 0.0
        total_broker_comm = 0.0
        total_stamp_duty = 0.0
        total_transfer_fee = 0.0
        total_exchange_fee = 0.0
        total_slippage_cost = 0.0
        total_impact_cost = 0.0
        realized_pnl_total = 0.0

        positive_t_count = 0
        positive_t_pnl = 0.0
        reverse_t_count = 0
        reverse_t_pnl = 0.0
        last_day_first_side: Dict[str, str] = {}
        last_signal_bar_idx = -999

        order_notional = min(float(params.get("order_notional_cny", 60000.0)), self.rules.max_single_action_cny)
        vwap_buy_th = float(params.get("vwap_buy_threshold", -0.0035))
        vwap_sell_th = float(params.get("vwap_sell_threshold", 0.0035))
        rsi_buy_th = float(params.get("rsi_buy_threshold", 38.0))
        rsi_sell_th = float(params.get("rsi_sell_threshold", 62.0))
        cooldown_bars = int(params.get("cooldown_minutes", 15))

        prev_day_close = float(feat_df["open"].iloc[0])
        current_day_str = first_date_str

        for idx, row in feat_df.iterrows():
            ts = row["timestamp"]
            day_str = ts.strftime("%Y-%m-%d")
            if day_str != current_day_str:
                # Update previous day close and unlock T+1 lots acquired on earlier trading days
                prev_day_close = float(feat_df["close"].iloc[max(0, idx - 1)])
                for l in lots:
                    if l.acquire_date != "INITIAL_IMPORT" and l.acquire_date < day_str:
                        l.unlock_date = day_str
                current_day_str = day_str

            bar_open = float(row["open"])
            bar_high = float(row["high"])
            bar_low = float(row["low"])
            bar_close = float(row["close"])
            bar_vol = int(row["volume"])
            bar_turnover = float(row.get("turnover", bar_close * bar_vol))

            # STEP 1: Match pending order generated at previous completed bar (idx - 1) against current bar (idx)
            # This strictly guarantees signal_time < fill_time (Rule #15: never signal & fill on the same bar close)
            if pending_order is not None:
                ord_side = pending_order["side"]
                limit_px = pending_order["limit_price"]
                req_shares = pending_order["shares"]
                sig_time = pending_order["signal_time"]

                lim_info = self.rules.is_price_at_limit(bar_open, prev_day_close)
                max_fillable_by_vol = int((bar_vol * max_bar_participation_rate) // 100) * 100

                can_fill = False
                exec_base_price = bar_open
                if ord_side == "BUY":
                    # Cannot buy if at limit-up or bar_low > limit_px
                    if not lim_info["at_limit_up"] and bar_low <= limit_px and max_fillable_by_vol >= 100:
                        can_fill = True
                        # Conservative execution price inside bar
                        exec_base_price = min(limit_px, max(bar_open, (bar_open + bar_high) * 0.5))
                else:
                    # Cannot sell if at limit-down or bar_high < limit_px
                    if not lim_info["at_limit_down"] and bar_high >= limit_px and max_fillable_by_vol >= 100:
                        can_fill = True
                        exec_base_price = max(limit_px, min(bar_open, (bar_open + bar_low) * 0.5))

                if can_fill:
                    fill_shares = min(req_shares, max_fillable_by_vol)
                    fee_bd = self.fee_engine.calculate(
                        side=ord_side,
                        price=exec_base_price,
                        shares=fill_shares,
                        commission_mode_override=commission_mode,
                        slippage_scenario=slippage_scenario,
                        custom_slippage_bp=custom_slippage_bp,
                        minute_turnover_cny=bar_turnover,
                    )
                    # Apply slippage to execution price conservatively
                    slip_mult = 1.0 + (fee_bd.slippage_bp / 10000.0) if ord_side == "BUY" else 1.0 - (fee_bd.slippage_bp / 10000.0)
                    exec_price = self.rules.round_to_tick(exec_base_price * slip_mult)
                    gross_amt = round(exec_price * fill_shares, 2)

                    # Re- enforce 100k limit
                    if gross_amt > self.rules.max_single_action_cny:
                        fill_shares = (int(self.rules.max_single_action_cny // exec_price) // 100) * 100
                        gross_amt = round(exec_price * fill_shares, 2)
                        fee_bd = self.fee_engine.calculate(
                            side=ord_side,
                            price=exec_price,
                            shares=fill_shares,
                            commission_mode_override=commission_mode,
                            slippage_scenario=slippage_scenario,
                            custom_slippage_bp=custom_slippage_bp,
                            minute_turnover_cny=bar_turnover,
                        )

                    if fill_shares >= 100:
                        if ord_side == "BUY" and (gross_amt + fee_bd.explicit_fees_total_cny) <= cash:
                            cash = round(cash - gross_amt - fee_bd.explicit_fees_total_cny, 2)
                            lots.append(
                                SimLot(
                                    acquire_date=day_str,
                                    unlock_date="9999-12-31",  # T+1 locked for the rest of today
                                    shares=fill_shares,
                                    unit_cost=exec_price,
                                    entry_fee=fee_bd.explicit_fees_total_cny,
                                )
                            )
                            total_buy_amount = round(total_buy_amount + gross_amt, 2)
                            total_broker_comm = round(total_broker_comm + fee_bd.broker_commission_cny, 2)
                            total_transfer_fee = round(total_transfer_fee + fee_bd.transfer_fee_cny, 2)
                            total_exchange_fee = round(total_exchange_fee + fee_bd.exchange_handling_fee_cny, 2)
                            total_slippage_cost = round(total_slippage_cost + fee_bd.slippage_cost_cny, 2)
                            total_impact_cost = round(total_impact_cost + fee_bd.market_impact_cost_cny, 2)

                            if day_str not in last_day_first_side:
                                last_day_first_side[day_str] = "BUY"
                            t_type = "POSITIVE_T_REBUY" if last_day_first_side.get(day_str) == "SELL" else "REVERSE_T_BUY"

                            trades.append(
                                {
                                    "signal_time": sig_time,
                                    "fill_time": ts.isoformat(),
                                    "side": "BUY",
                                    "t_type": t_type,
                                    "fill_price": exec_price,
                                    "fill_shares": fill_shares,
                                    "is_partial": fill_shares < req_shares,
                                    "gross_amount_cny": gross_amt,
                                    "explicit_fee_cny": fee_bd.explicit_fees_total_cny,
                                    "slippage_cost_cny": fee_bd.slippage_cost_cny,
                                    "realized_pnl_cny": 0.0,
                                }
                            )

                        elif ord_side == "SELL":
                            sellable_now = sum(l.shares for l in lots if l.unlock_date <= day_str and l.shares > 0)
                            if fill_shares <= sellable_now:
                                rem_to_sell = fill_shares
                                cost_basis_sold = 0.0
                                for l in lots:
                                    if rem_to_sell <= 0:
                                        break
                                    if l.unlock_date <= day_str and l.shares > 0:
                                        take = min(l.shares, rem_to_sell)
                                        fee_part = l.entry_fee * (take / l.shares)
                                        cost_basis_sold += take * l.unit_cost + fee_part
                                        l.entry_fee -= fee_part
                                        l.shares -= take
                                        rem_to_sell -= take

                                net_proceeds = round(gross_amt - fee_bd.explicit_fees_total_cny, 2)
                                cash = round(cash + net_proceeds, 2)
                                trade_pnl = round(net_proceeds - cost_basis_sold, 2)
                                realized_pnl_total = round(realized_pnl_total + trade_pnl, 2)

                                total_sell_amount = round(total_sell_amount + gross_amt, 2)
                                total_broker_comm = round(total_broker_comm + fee_bd.broker_commission_cny, 2)
                                total_stamp_duty = round(total_stamp_duty + fee_bd.stamp_duty_cny, 2)
                                total_transfer_fee = round(total_transfer_fee + fee_bd.transfer_fee_cny, 2)
                                total_exchange_fee = round(total_exchange_fee + fee_bd.exchange_handling_fee_cny, 2)
                                total_slippage_cost = round(total_slippage_cost + fee_bd.slippage_cost_cny, 2)
                                total_impact_cost = round(total_impact_cost + fee_bd.market_impact_cost_cny, 2)

                                if day_str not in last_day_first_side:
                                    last_day_first_side[day_str] = "SELL"
                                if last_day_first_side.get(day_str) == "SELL":
                                    t_type = "POSITIVE_T_SELL"
                                    positive_t_count += 1
                                    positive_t_pnl = round(positive_t_pnl + trade_pnl, 2)
                                else:
                                    t_type = "REVERSE_T_SELL"
                                    reverse_t_count += 1
                                    reverse_t_pnl = round(reverse_t_pnl + trade_pnl, 2)

                                trades.append(
                                    {
                                        "signal_time": sig_time,
                                        "fill_time": ts.isoformat(),
                                        "side": "SELL",
                                        "t_type": t_type,
                                        "fill_price": exec_price,
                                        "fill_shares": fill_shares,
                                        "is_partial": fill_shares < req_shares,
                                        "gross_amount_cny": gross_amt,
                                        "explicit_fee_cny": fee_bd.explicit_fees_total_cny,
                                        "slippage_cost_cny": fee_bd.slippage_cost_cny,
                                        "realized_pnl_cny": trade_pnl,
                                    }
                                )

                pending_order = None

            # STEP 2: Mark-to-market equity & drawdown at completed bar close
            total_sh = sum(l.shares for l in lots if l.shares > 0)
            sellable_sh = sum(l.shares for l in lots if l.unlock_date <= day_str and l.shares > 0)
            stock_mv = round(total_sh * bar_close, 2)
            equity = round(cash + stock_mv, 2)
            if equity > hwm:
                hwm = equity
                cur_dd_bars = 0
            else:
                cur_dd_bars += 1
                max_dd_duration_bars = max(max_dd_duration_bars, cur_dd_bars)
            dd_pct = round((hwm - equity) / max(1.0, hwm), 6)
            max_dd_pct = max(max_dd_pct, dd_pct)

            equity_curve.append(
                {
                    "timestamp": ts.isoformat(),
                    "equity_cny": equity,
                    "cash_cny": cash,
                    "shares": total_sh,
                    "sellable_shares": sellable_sh,
                    "drawdown_pct": dd_pct,
                }
            )

            # STEP 3: Generate signal at completed bar close (to be executed on NEXT bar idx + 1)
            if idx - last_signal_bar_idx >= cooldown_bars and dd_pct < 1.0:
                vwap_dev = float(row["vwap_dev_1m"])
                rsi_val = float(row["rsi_1m"])
                ret_15m = float(row.get("ret_15m", 0.0) or 0.0)

                # Estimate round-trip cost ratio (~8.5 bps + slippage) to ensure expected gross > cost
                expected_edge_buy = max(0.0, -vwap_dev)
                expected_edge_sell = max(0.0, vwap_dev)
                min_edge_required = 0.0020

                if vwap_dev <= vwap_buy_th and rsi_val <= rsi_buy_th and expected_edge_buy >= min_edge_required:
                    target_sh = self.rules.clamp_shares_to_100k_and_cash(
                        side="BUY",
                        price=bar_close,
                        desired_shares=int(order_notional // bar_close),
                        available_cash=cash,
                        available_sellable=sellable_sh,
                    )
                    if target_sh >= 100:
                        pending_order = {
                            "signal_time": ts.isoformat(),
                            "side": "BUY",
                            "limit_price": self.rules.round_to_tick(bar_close * 1.001),
                            "shares": target_sh,
                            "ret_15m_context": ret_15m,
                        }
                        last_signal_bar_idx = idx

                elif vwap_dev >= vwap_sell_th and rsi_val >= rsi_sell_th and expected_edge_sell >= min_edge_required:
                    target_sh = self.rules.clamp_shares_to_100k_and_cash(
                        side="SELL",
                        price=bar_close,
                        desired_shares=int(order_notional // bar_close),
                        available_cash=cash,
                        available_sellable=sellable_sh,
                    )
                    if target_sh >= 100:
                        pending_order = {
                            "signal_time": ts.isoformat(),
                            "side": "SELL",
                            "limit_price": self.rules.round_to_tick(bar_close * 0.999),
                            "shares": target_sh,
                            "ret_15m_context": ret_15m,
                        }
                        last_signal_bar_idx = idx

        # Final liquidation valuation and benchmark comparisons
        final_close = float(feat_df["close"].iloc[-1])
        final_shares = sum(l.shares for l in lots if l.shares > 0)
        final_cost_basis = sum(l.shares * l.unit_cost + l.entry_fee for l in lots if l.shares > 0)
        final_stock_mv = round(final_shares * final_close, 2)
        unrealized_pnl = round(final_stock_mv - final_cost_basis, 2)
        ending_equity = round(cash + final_stock_mv, 2)
        net_pnl = round(ending_equity - self.initial_equity_cny, 2)
        net_return_pct = round(net_pnl / max(1.0, self.initial_equity_cny), 6)

        # Benchmarks: (1) Hold initial strategy shares without T-trading, (2) 100% cash hold
        hold_stock_ending = round(self.initial_cash_cny + self.initial_shares * final_close, 2)
        hold_stock_pnl = round(hold_stock_ending - self.initial_equity_cny, 2)
        cash_only_pnl = 0.0

        sell_trades = [t for t in trades if t["side"] == "SELL"]
        wins = [t["realized_pnl_cny"] for t in sell_trades if t["realized_pnl_cny"] > 0]
        losses = [t["realized_pnl_cny"] for t in sell_trades if t["realized_pnl_cny"] <= 0]
        win_rate = round(len(wins) / len(sell_trades), 4) if sell_trades else 0.0
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = round(gross_profit / gross_loss, 4) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)
        expectancy_per_trade = round(net_pnl / max(1, len(trades)), 2) if trades else 0.0

        total_explicit_fees = round(
            total_broker_comm + total_stamp_duty + total_transfer_fee + total_exchange_fee, 2
        )

        return {
            "report_title": cov["honest_coverage_title"],
            "is_synthetic_test_data": synthetic_flag,
            "synthetic_disclaimer": (
                "警告：本报告基于合成测试Fixture数据生成，仅用于验证T+1撮合、费用与防泄漏逻辑，绝不代表真实历史策略收益。"
                if synthetic_flag
                else "基于本地已归档真实分钟K线数据回测。"
            ),
            "data_coverage": cov,
            "locked_base_position_cny": LOCKED_BASE_POSITION_CNY,
            "locked_base_isolated": True,
            "initial_equity_cny": self.initial_equity_cny,
            "ending_equity_cny": ending_equity,
            "net_pnl_cny": net_pnl,
            "net_return_pct": net_return_pct,
            "realized_pnl_cny": realized_pnl_total,
            "unrealized_pnl_cny": unrealized_pnl,
            "total_buy_amount_cny": total_buy_amount,
            "total_sell_amount_cny": total_sell_amount,
            "trade_count": len(trades),
            "fee_and_cost_breakdown": {
                "commission_mode": commission_mode,
                "slippage_scenario": slippage_scenario,
                "broker_commission_cny": total_broker_comm,
                "stamp_duty_cny": total_stamp_duty,
                "transfer_fee_cny": total_transfer_fee,
                "exchange_handling_fee_cny": total_exchange_fee,
                "explicit_fees_total_cny": total_explicit_fees,
                "slippage_cost_cny": total_slippage_cost,
                "market_impact_cost_cny": total_impact_cost,
                "all_in_cost_cny": round(total_explicit_fees + total_slippage_cost + total_impact_cost, 2),
                "fee_version": self.fee_engine.fee_version,
                "effective_date": self.fee_engine.effective_date,
            },
            "risk_metrics": {
                "max_drawdown_pct": max_dd_pct,
                "max_drawdown_duration_minutes": max_dd_duration_bars,
                "win_rate": win_rate,
                "avg_win_cny": round(float(np.mean(wins)), 2) if wins else 0.0,
                "avg_loss_cny": round(float(np.mean(losses)), 2) if losses else 0.0,
                "profit_factor": profit_factor,
                "expectancy_per_trade_cny": expectancy_per_trade,
            },
            "t_category_stats": {
                "positive_t_sell_count": positive_t_count,
                "positive_t_realized_pnl_cny": positive_t_pnl,
                "reverse_t_sell_count": reverse_t_count,
                "reverse_t_realized_pnl_cny": reverse_t_pnl,
            },
            "benchmarks": {
                "hold_initial_strategy_stock_pnl_cny": hold_stock_pnl,
                "hold_cash_only_pnl_cny": cash_only_pnl,
                "excess_net_pnl_vs_hold_stock_cny": round(net_pnl - hold_stock_pnl, 2),
                "outperformed_simple_hold": net_pnl > hold_stock_pnl,
            },
            "trades": trades,
            "equity_curve_sample": equity_curve[:: max(1, len(equity_curve) // 200)],
        }

    def run_dual_commission_and_slippage_matrix(self, df_1m: pd.DataFrame, strategy_params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run both net_commission and all_in_commission across baseline/conservative/stress slippage scenarios."""
        results = {}
        for c_mode in ("net_commission", "all_in_commission"):
            results[c_mode] = {}
            for s_scen in ("baseline", "conservative", "stress"):
                res = self.run_backtest(
                    df_1m=df_1m,
                    strategy_params=strategy_params,
                    commission_mode=c_mode,
                    slippage_scenario=s_scen,
                )
                results[c_mode][s_scen] = {
                    "net_pnl_cny": res["net_pnl_cny"],
                    "explicit_fees_total_cny": res["fee_and_cost_breakdown"]["explicit_fees_total_cny"],
                    "slippage_cost_cny": res["fee_and_cost_breakdown"]["slippage_cost_cny"],
                    "trade_count": res["trade_count"],
                    "max_drawdown_pct": res["risk_metrics"]["max_drawdown_pct"],
                }
        return results
