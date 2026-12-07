"""
Real-Time 1-Minute AI T-Trading Signal Decision Engine for 601899.SH:
- Strictly outputs human-confirmation advisory cards (NEVER connects to broker API).
- Evaluates expected net PnL after all explicit fees, slippage, market impact, and uncertainty buffer.
- Always provides explicit `why_not_wait_or_trade` diagnostics.
- Automatically falls back to `WAIT / NO_TRADE` during lunch break, stale/conflicted data,
  low edge, STOP_TRADING mode, or signal cooldown.
"""
import json
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, Optional
from backend.app.account_ledger.ledger import AccountLedger
from backend.app.database.db import DatabaseManager
from backend.app.fees.fee_engine import FeeEngine
from backend.app.models.neural_net import FiveBranchCalibratedNet
from backend.app.notifications.notifier import LocalNotifier
from backend.app.trading_rules.ashare_rules import AShareTradingRules, TARGET_SYMBOL


class RealTimeSignalEngine:
    """Generates auditable 1-minute BUY / SELL / WAIT advisory cards for 601899.SH."""

    def __init__(
        self,
        db: Optional[DatabaseManager] = None,
        ledger: Optional[AccountLedger] = None,
        fee_engine: Optional[FeeEngine] = None,
        rules: Optional[AShareTradingRules] = None,
        model: Optional[FiveBranchCalibratedNet] = None,
        notifier: Optional[LocalNotifier] = None,
    ) -> None:
        self.db = db or DatabaseManager()
        self.ledger = ledger or AccountLedger(db=self.db)
        self.fee_engine = fee_engine or FeeEngine()
        self.rules = rules or AShareTradingRules()
        self.model = model or FiveBranchCalibratedNet()
        self.notifier = notifier or LocalNotifier(db=self.db)
        self.last_actionable_signal_ts: Optional[datetime] = None
        self.last_actionable_direction: Optional[str] = None

    def generate_1m_decision(
        self,
        completed_1m_feature_row: Dict[str, Any],
        data_health: Dict[str, Any],
        decision_dt: Optional[datetime] = None,
        desired_notional_cny: float = 60000.0,
        cooldown_seconds: int = 180,
    ) -> Dict[str, Any]:
        now_dt = decision_dt or datetime.now()
        sig_id = f"SIG-{uuid.uuid4().hex[:8]}"
        valid_until = (now_dt + timedelta(seconds=120)).isoformat()
        price = float(completed_1m_feature_row.get("close", 24.00))

        snap = self.ledger.get_account_snapshot(mark_price=price, current_date=now_dt.strftime("%Y-%m-%d"))
        strat_acc = snap["strategy_account"]
        inv = snap["inventory"]
        dd = snap["risk_and_drawdown"]

        cash = float(strat_acc["cash_cny"])
        sellable_sh = int(inv["sellable_shares"])
        frozen_sh = int(inv["frozen_t1_shares"])
        op_mode = dd["operating_mode"]

        # 1. Check STOP_TRADING or paused operating modes
        if op_mode != "NORMAL":
            return self._persist_wait_signal(
                sig_id=sig_id,
                now_dt=now_dt,
                valid_until=valid_until,
                price=price,
                cash=cash,
                sellable_sh=sellable_sh,
                frozen_sh=frozen_sh,
                data_status=data_health.get("status_badge", "UNKNOWN"),
                reason=f"当前系统安全状态为 {op_mode}（非 NORMAL），停止生成新买卖建议，仅保留观望监控。",
            )

        # 2. Check data quality gate (stale, conflict, offline)
        if not data_health.get("allow_trading", False):
            self.notifier.emit(
                category="DATA_HEALTH",
                level="WARNING",
                title="行情数据源异常触发 NO_TRADE",
                message=data_health.get("reason", "行情源未通过健康校验"),
                now=now_dt,
            )
            return self._persist_wait_signal(
                sig_id=sig_id,
                now_dt=now_dt,
                valid_until=valid_until,
                price=price,
                cash=cash,
                sellable_sh=sellable_sh,
                frozen_sh=frozen_sh,
                data_status=data_health.get("status_badge", "DATA_ERROR"),
                reason=f"数据源健康拦截：{data_health.get('reason', '无可靠实时数据')}，强制进入 WAIT / NO_TRADE。",
            )

        # 3. Check trading session (strictly block lunch break 11:30-13:00 and after-hours)
        sess = self.rules.is_trading_minute(now_dt)
        if not sess["is_open"]:
            return self._persist_wait_signal(
                sig_id=sig_id,
                now_dt=now_dt,
                valid_until=valid_until,
                price=price,
                cash=cash,
                sellable_sh=sellable_sh,
                frozen_sh=frozen_sh,
                data_status=data_health.get("status_badge", "OK"),
                reason=f"非连续交易时段（{sess['session']}: {sess['reason']}），不生成交易信号。",
            )

        # 4. Run 5-Branch Multi-Timeframe Neural Network inference
        pred = self.model.predict_single(completed_1m_feature_row)
        if not pred["is_calibrated"]:
            # If model is not yet calibrated, enforce strict probability penalty
            uncertainty_penalty_bp = 15.0
        else:
            uncertainty_penalty_bp = pred["uncertainty_score"] * 12.0

        # Decide candidate direction
        p_buy, p_sell, p_wait = pred["prob_buy"], pred["prob_sell"], pred["prob_wait"]
        q50_bp = float(pred["expected_return_bp_q50"])

        candidate_dir = "WAIT"
        if p_buy > p_sell and p_buy >= 0.42 and q50_bp > 0:
            candidate_dir = "BUY"
        elif p_sell > p_buy and p_sell >= 0.42 and q50_bp < 0:
            candidate_dir = "SELL"

        if candidate_dir == "WAIT":
            return self._persist_wait_signal(
                sig_id=sig_id,
                now_dt=now_dt,
                valid_until=valid_until,
                price=price,
                cash=cash,
                sellable_sh=sellable_sh,
                frozen_sh=frozen_sh,
                data_status=data_health.get("status_badge", "OK"),
                reason=(
                    f"模型五周期综合评估倾向上观望（P_buy={p_buy:.2f}, P_sell={p_sell:.2f}, "
                    f"中位预期收益={q50_bp:+.1f}bp, 不确定性={pred['uncertainty_score']:.2f}）。"
                ),
                pred=pred,
            )

        # 5. Same-direction cooldown check
        if (
            self.last_actionable_signal_ts is not None
            and self.last_actionable_direction == candidate_dir
            and (now_dt - self.last_actionable_signal_ts).total_seconds() < cooldown_seconds
        ):
            rem_cd = int(cooldown_seconds - (now_dt - self.last_actionable_signal_ts).total_seconds())
            return self._persist_wait_signal(
                sig_id=sig_id,
                now_dt=now_dt,
                valid_until=valid_until,
                price=price,
                cash=cash,
                sellable_sh=sellable_sh,
                frozen_sh=frozen_sh,
                data_status=data_health.get("status_badge", "OK"),
                reason=f"同方向（{candidate_dir}）信号冷却期内（剩余 {rem_cd} 秒），抑制重复同质建议。",
                pred=pred,
            )

        # 6. Clamp quantity to 100,000 CNY limit, available cash, and T+1 sellable inventory
        capped_notional = min(desired_notional_cny, self.rules.max_single_action_cny)
        desired_shares = int(capped_notional // price)
        shares = self.rules.clamp_shares_to_100k_and_cash(
            side=candidate_dir,
            price=price,
            desired_shares=desired_shares,
            available_cash=cash,
            available_sellable=sellable_sh,
        )

        if shares < 100:
            lack_reason = (
                f"可用现金不足（当前现金 {cash:.2f} 元）"
                if candidate_dir == "BUY"
                else f"T+1可卖库存不足（当前可卖 {sellable_sh} 股，当日冻结 {frozen_sh} 股）"
            )
            self.notifier.emit(
                category="INVENTORY_OR_CASH",
                level="WARNING",
                title=f"无法生成 {candidate_dir} 建议：{lack_reason}",
                message=f"601899.SH 价格 {price:.2f} 元，{lack_reason}",
                now=now_dt,
            )
            return self._persist_wait_signal(
                sig_id=sig_id,
                now_dt=now_dt,
                valid_until=valid_until,
                price=price,
                cash=cash,
                sellable_sh=sellable_sh,
                frozen_sh=frozen_sh,
                data_status=data_health.get("status_badge", "OK"),
                reason=f"虽触发 {candidate_dir} 倾向，但{lack_reason}，转为 WAIT / NO_TRADE。",
                pred=pred,
            )

        # 7. Calculate full round-trip cost & check net profit hurdle
        leg_fee = self.fee_engine.calculate(side=candidate_dir, price=price, shares=shares)
        opposite_side = "SELL" if candidate_dir == "BUY" else "BUY"
        opposite_fee = self.fee_engine.calculate(side=opposite_side, price=price, shares=shares)
        est_roundtrip_cost_cny = round(leg_fee.total_all_in_cost_cny + opposite_fee.explicit_fees_total_cny, 2)

        gross_amt = round(price * shares, 2)
        expected_edge_bp = abs(q50_bp) - uncertainty_penalty_bp
        expected_gross_pnl_cny = round(gross_amt * (expected_edge_bp / 10000.0), 2)
        expected_net_pnl_cny = round(expected_gross_pnl_cny - est_roundtrip_cost_cny, 2)

        if expected_net_pnl_cny <= 0.0:
            return self._persist_wait_signal(
                sig_id=sig_id,
                now_dt=now_dt,
                valid_until=valid_until,
                price=price,
                cash=cash,
                sellable_sh=sellable_sh,
                frozen_sh=frozen_sh,
                data_status=data_health.get("status_badge", "OK"),
                reason=(
                    f"预期毛收益（{expected_gross_pnl_cny:.2f}元）不足以覆盖双边交易总成本与不确定性缓冲"
                    f"（预计总成本 {est_roundtrip_cost_cny:.2f}元，预计净收益 {expected_net_pnl_cny:+.2f}元 <= 0），输出观望。"
                ),
                pred=pred,
            )

        # 8. Build actionable BUY / SELL human-confirmation card
        self.last_actionable_signal_ts = now_dt
        self.last_actionable_direction = candidate_dir

        cost_per_share = est_roundtrip_cost_cny / shares
        breakeven_px = (
            self.rules.round_to_tick(price + cost_per_share)
            if candidate_dir == "BUY"
            else self.rules.round_to_tick(price - cost_per_share)
        )
        t_cat = "REVERSE_T_BUY" if candidate_dir == "BUY" else "POSITIVE_T_SELL"

        macro_info = {
            "macro_available": bool(completed_1m_feature_row.get("macro_available", False)),
            "gold_ret": completed_1m_feature_row.get("macro_gold_ret"),
            "copper_ret": completed_1m_feature_row.get("macro_copper_ret"),
            "usdcny_ret": completed_1m_feature_row.get("macro_usdcny_ret"),
            "policy_note": "缺失外部宏观特征已自动从模型输入中屏蔽，绝不编造。",
        }

        card = {
            "signal_id": sig_id,
            "symbol": TARGET_SYMBOL,
            "decision_time": now_dt.isoformat(),
            "valid_until": valid_until,
            "direction": candidate_dir,
            "t_category": t_cat,
            "suggested_price": price,
            "price_band_low": self.rules.round_to_tick(price * 0.998),
            "price_band_high": self.rules.round_to_tick(price * 1.002),
            "tick_size": self.rules.tick_size,
            "suggested_shares": shares,
            "suggested_amount_cny": gross_amt,
            "within_100k_limit": gross_amt <= self.rules.max_single_action_cny,
            "current_cash_cny": cash,
            "sellable_shares": sellable_sh,
            "frozen_t1_shares": frozen_sh,
            "cost_breakdown": leg_fee.to_dict(),
            "estimated_roundtrip_total_cost_cny": est_roundtrip_cost_cny,
            "expected_gross_pnl_cny": expected_gross_pnl_cny,
            "expected_net_pnl_cny": expected_net_pnl_cny,
            "breakeven_price": breakeven_px,
            "risk_reward_ratio": round(expected_net_pnl_cny / max(1.0, est_roundtrip_cost_cny), 2),
            "calibrated_prob": p_buy if candidate_dir == "BUY" else p_sell,
            "is_probability_calibrated": pred["is_calibrated"],
            "uncertainty_score": pred["uncertainty_score"],
            "expected_return_bp_interval": [
                pred["expected_return_bp_q25"],
                pred["expected_return_bp_q50"],
                pred["expected_return_bp_q75"],
            ],
            "timeframe_alignment": pred["timeframe_branches"],
            "timeframe_disagreement": pred["timeframe_disagreement"],
            "macro_inputs": macro_info,
            "invalidation_condition": f"若盘面价格偏离建议价 {price:.2f} 元超过 ±0.40% 或超过有效期 {valid_until}，本信号自动失效。",
            "rationale": f"1/5/15/30/60分钟多周期门控融合指向 {candidate_dir}，扣除万0.85佣金、印花税及滑点后预期净收益 {expected_net_pnl_cny:+.2f} 元。",
            "counter_evidence": f"多周期分歧度 {pred['timeframe_disagreement']:.2f}，若成交量骤降可能产生部分成交风险。",
            "why_not_wait_or_trade": f"为何不是观望：扣除双边费用与滑点（{est_roundtrip_cost_cny:.2f}元）及不确定性缓冲后，预期净收益仍为正（+{expected_net_pnl_cny:.2f}元）。",
            "data_quality_status": data_health.get("status_badge", "OK"),
            "model_version": pred["model_version"],
            "user_status": "PENDING",
            "execution_mode_notice": "AI辅助决策，人工确认：点击“采纳建议”不会自动报单或修改持仓；请自行在券商下单后录入实际成交回填。",
        }

        self._save_signal_to_db(card)
        self.notifier.emit(
            category="HIGH_QUALITY_SIGNAL",
            level="INFO",
            title=f"601899.SH 做T建议：{candidate_dir} {shares}股 @ {price:.2f}",
            message=f"预计净收益 +{expected_net_pnl_cny:.2f}元（已扣成本 {est_roundtrip_cost_cny:.2f}元），请人工复核。",
            now=now_dt,
        )
        return card

    def _persist_wait_signal(
        self,
        sig_id: str,
        now_dt: datetime,
        valid_until: str,
        price: float,
        cash: float,
        sellable_sh: int,
        frozen_sh: int,
        data_status: str,
        reason: str,
        pred: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        card = {
            "signal_id": sig_id,
            "symbol": TARGET_SYMBOL,
            "decision_time": now_dt.isoformat(),
            "valid_until": valid_until,
            "direction": "WAIT",
            "t_category": "WAIT_NO_TRADE",
            "suggested_price": price,
            "price_band_low": price,
            "price_band_high": price,
            "suggested_shares": 0,
            "suggested_amount_cny": 0.0,
            "within_100k_limit": True,
            "current_cash_cny": cash,
            "sellable_shares": sellable_sh,
            "frozen_t1_shares": frozen_sh,
            "cost_breakdown": {},
            "estimated_roundtrip_total_cost_cny": 0.0,
            "expected_gross_pnl_cny": 0.0,
            "expected_net_pnl_cny": 0.0,
            "breakeven_price": price,
            "calibrated_prob": pred["prob_wait"] if pred else 1.0,
            "uncertainty_score": pred["uncertainty_score"] if pred else 0.0,
            "timeframe_alignment": pred["timeframe_branches"] if pred else {},
            "macro_inputs": {"macro_available": False},
            "invalidation_condition": "下一分钟K线收盘后重新评估",
            "rationale": reason,
            "counter_evidence": "无满足成本门槛的高置信度交易边际",
            "why_not_wait_or_trade": f"为何不交易：{reason}",
            "data_quality_status": data_status,
            "model_version": pred["model_version"] if pred else self.model.model_version,
            "user_status": "PENDING",
        }
        self._save_signal_to_db(card)
        return card

    def _save_signal_to_db(self, card: Dict[str, Any]) -> None:
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO ai_signals (
                    signal_id, symbol, decision_time, valid_until, direction, t_category,
                    suggested_price, price_band_low, price_band_high, suggested_shares,
                    suggested_amount_cny, within_100k_limit, expected_gross_pnl_cny,
                    estimated_total_cost_cny, expected_net_pnl_cny, breakeven_price,
                    calibrated_prob, uncertainty_score, timeframe_alignment_json,
                    macro_inputs_json, cost_breakdown_json, rationale, counter_evidence,
                    why_not_wait_or_trade, invalidation_condition, data_quality_status,
                    model_version, user_status, raw_snapshot_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    card["signal_id"],
                    card["symbol"],
                    card["decision_time"],
                    card["valid_until"],
                    card["direction"],
                    card["t_category"],
                    card["suggested_price"],
                    card["price_band_low"],
                    card["price_band_high"],
                    card["suggested_shares"],
                    card["suggested_amount_cny"],
                    1 if card["within_100k_limit"] else 0,
                    card["expected_gross_pnl_cny"],
                    card["estimated_roundtrip_total_cost_cny"],
                    card["expected_net_pnl_cny"],
                    card["breakeven_price"],
                    card["calibrated_prob"],
                    card["uncertainty_score"],
                    json.dumps(card.get("timeframe_alignment", {}), ensure_ascii=False),
                    json.dumps(card.get("macro_inputs", {}), ensure_ascii=False),
                    json.dumps(card.get("cost_breakdown", {}), ensure_ascii=False),
                    card["rationale"],
                    card["counter_evidence"],
                    card["why_not_wait_or_trade"],
                    card["invalidation_condition"],
                    card["data_quality_status"],
                    card["model_version"],
                    card["user_status"],
                    json.dumps(card, ensure_ascii=False),
                ),
            )
