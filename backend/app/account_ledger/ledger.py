"""
Dual-Account Hard Isolation & A-Share T+1 Lot Ledger for 601899.SH.
- 700,000 CNY long-term base position is strictly locked and NEVER enters strategy inventory or cash.
- 300,000 CNY strategy account tracks cash, stock lots (T+1), drawdown high-water mark, and external deposits/withdrawals.
"""
import uuid
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional
from backend.app.database.db import DatabaseManager
from backend.app.trading_rules.ashare_rules import AShareTradingRules, LOCKED_BASE_POSITION_CNY, TARGET_SYMBOL
from backend.app.fees.fee_engine import FeeEngine


def next_trading_date_str(trade_date_str: str) -> str:
    """Compute the earliest T+1 unlock date (skipping Saturday/Sunday)."""
    d = date.fromisoformat(trade_date_str[:10])
    nxt = d + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt.isoformat()


class AccountLedger:
    """Manages the 300,000 CNY T-trading strategy account with hard isolation from the 700,000 CNY base position."""

    def __init__(
        self,
        db: Optional[DatabaseManager] = None,
        rules: Optional[AShareTradingRules] = None,
        fee_engine: Optional[FeeEngine] = None,
    ) -> None:
        self.db = db or DatabaseManager()
        self.rules = rules or AShareTradingRules()
        self.fee_engine = fee_engine or FeeEngine()
        self._action_spend_tracker: Dict[str, float] = {}

    def verify_base_position_isolation(self) -> Dict[str, Any]:
        """Prove that the 700,000 CNY locked base position is completely isolated."""
        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM account_state WHERE id = 1").fetchone()
            locked = float(row["locked_base_capital_cny"])
        if abs(locked - LOCKED_BASE_POSITION_CNY) > 1e-6:
            raise RuntimeError("严重安全错误：70万元长期底仓锁定金额异常！")
        return {
            "locked_base_capital_cny": LOCKED_BASE_POSITION_CNY,
            "is_locked": True,
            "included_in_strategy_equity": False,
            "included_in_sellable_inventory": False,
            "transfer_allowed": False,
            "label": "长期底仓：700,000元｜绝对锁定（与30万做T账户硬隔离）",
        }

    def attempt_transfer_from_locked_base(self, amount_cny: float) -> None:
        """Hard block any attempt to transfer funds or shares from the 700,000 CNY locked base position."""
        self.db.log_audit(
            event_type="BLOCKED_BASE_TRANSFER",
            actor="SYSTEM_GUARD",
            note=f"拦截调用70万元长期底仓请求: {amount_cny} 元",
        )
        raise PermissionError(
            "安全硬隔离拦截：70万元长期底仓绝对锁定，任何情况下禁止转入做T策略账户、禁止生成卖出建议或补足亏损。"
        )

    def setup_initial_inventory_wizard(
        self,
        actual_shares: int,
        unit_cost_cny: float = 24.00,
        sellable_shares_today: Optional[int] = None,
        initial_cash_cny: float = 150000.0,
        stated_stock_market_value_cny: Optional[float] = None,
        acquire_date: Optional[str] = None,
        current_date: Optional[str] = None,
        confirm_discrepancy: bool = False,
    ) -> Dict[str, Any]:
        """
        First-run inventory wizard:
        - Never assumes 6,250 shares without user confirmation.
        - Validates consistency between stated_stock_market_value_cny, actual_shares, and unit_cost_cny.
        - Requires explicit sellable_shares_today (cannot assume 100% sellable unless user enters it).
        - Marks imported stock as 'INITIAL_IMPORT' if no real trade date is provided.
        """
        if actual_shares < 0:
            raise ValueError("初始股数不能为负数。")
        if unit_cost_cny <= 0 and actual_shares > 0:
            raise ValueError("初始持仓成本价必须大于 0。")
        if sellable_shares_today is None:
            raise ValueError("首次启动向导必须显式录入当日实际可卖股数，系统不能默认全部可卖。")
        if sellable_shares_today < 0 or sellable_shares_today > actual_shares:
            raise ValueError(
                f"当日可卖股数（{sellable_shares_today}）必须在 0 至总股数（{actual_shares}）之间。"
            )
        if initial_cash_cny < 0:
            raise ValueError("初始现金不能为负数（禁止负现金与融资借贷）。")

        computed_stock_val = round(actual_shares * unit_cost_cny, 2)
        discrepancy_cny = 0.0
        if stated_stock_market_value_cny is not None:
            discrepancy_cny = round(stated_stock_market_value_cny - computed_stock_val, 2)
            if abs(discrepancy_cny) > 1.0 and not confirm_discrepancy:
                return {
                    "wizard_completed": False,
                    "requires_confirmation": True,
                    "discrepancy_cny": discrepancy_cny,
                    "stated_stock_market_value_cny": stated_stock_market_value_cny,
                    "computed_stock_value_cny": computed_stock_val,
                    "message": (
                        f"您输入的库存金额（{stated_stock_market_value_cny:.2f}元）与 股数×成本价 "
                        f"（{actual_shares}×{unit_cost_cny:.2f}={computed_stock_val:.2f}元）存在差异 "
                        f"{discrepancy_cny:+.2f}元。请核对并勾选确认（confirm_discrepancy=True），系统不会擅自改写。"
                    ),
                }

        today_str = current_date or date.today().isoformat()
        acq_date_str = acquire_date if acquire_date else "INITIAL_IMPORT"
        initial_capital_benchmark = round(initial_cash_cny + computed_stock_val, 2)

        with self.db.connection() as conn:
            conn.execute("DELETE FROM inventory_lots")
            now_iso = datetime.now().isoformat()

            # Split initial import into unlocked (sellable today) and locked (T+1 today) lots if partially sellable
            if sellable_shares_today > 0:
                lot_unlocked_id = f"INIT-UNLOCKED-{uuid.uuid4().hex[:8]}"
                conn.execute(
                    """
                    INSERT INTO inventory_lots (
                        lot_id, symbol, source_type, acquire_date, unlock_date,
                        initial_shares, remaining_shares, sold_shares,
                        manual_sellable_override, unit_cost_cny, entry_fees_cny, created_at
                    ) VALUES (?, ?, 'INITIAL_IMPORT', ?, ?, ?, ?, 0, ?, ?, 0.0, ?)
                    """,
                    (
                        lot_unlocked_id,
                        TARGET_SYMBOL,
                        acq_date_str,
                        today_str,  # unlocked on or before today_str
                        sellable_shares_today,
                        sellable_shares_today,
                        sellable_shares_today,
                        unit_cost_cny,
                        now_iso,
                    ),
                )

            frozen_initial = actual_shares - sellable_shares_today
            if frozen_initial > 0:
                lot_frozen_id = f"INIT-FROZEN-{uuid.uuid4().hex[:8]}"
                unlock_dt = next_trading_date_str(today_str)
                conn.execute(
                    """
                    INSERT INTO inventory_lots (
                        lot_id, symbol, source_type, acquire_date, unlock_date,
                        initial_shares, remaining_shares, sold_shares,
                        manual_sellable_override, unit_cost_cny, entry_fees_cny, created_at
                    ) VALUES (?, ?, 'INITIAL_IMPORT', ?, ?, ?, ?, 0, 0, ?, 0.0, ?)
                    """,
                    (
                        lot_frozen_id,
                        TARGET_SYMBOL,
                        acq_date_str,
                        unlock_dt,
                        frozen_initial,
                        frozen_initial,
                        unit_cost_cny,
                        now_iso,
                    ),
                )

            conn.execute(
                """
                UPDATE account_state
                SET initial_strategy_capital_cny = ?,
                    cash_cny = ?,
                    external_net_deposit_cny = 0.0,
                    high_water_mark_cny = ?,
                    realized_pnl_cny = 0.0,
                    total_fees_paid_cny = 0.0,
                    operating_mode = 'NORMAL',
                    wizard_completed = 1,
                    consecutive_losses = 0,
                    updated_at = ?
                WHERE id = 1
                """,
                (initial_capital_benchmark, initial_cash_cny, initial_capital_benchmark, now_iso),
            )

        self.db.log_audit(
            event_type="INITIAL_WIZARD_COMPLETED",
            actor="USER",
            after_state={
                "actual_shares": actual_shares,
                "unit_cost_cny": unit_cost_cny,
                "sellable_shares_today": sellable_shares_today,
                "initial_cash_cny": initial_cash_cny,
                "initial_capital_benchmark": initial_capital_benchmark,
                "acquire_date": acq_date_str,
            },
            note="首次启动库存向导录入完成（标记为初始库存导入，不伪造历史成交记录）",
        )
        return self.get_account_snapshot(mark_price=unit_cost_cny, current_date=today_str)

    def record_external_capital_adjustment(
        self, direction: str, amount_cny: float, note: str = "", mark_price: float = 24.0, current_date: Optional[str] = None
    ) -> Dict[str, Any]:
        """Record external deposit/withdrawal separately so it never disguises as strategy trading profit."""
        if amount_cny <= 0:
            raise ValueError("外部资金调整金额必须大于 0。")
        dir_u = direction.upper()
        if dir_u not in ("DEPOSIT", "WITHDRAWAL"):
            raise ValueError("资金调整方向必须为 DEPOSIT 或 WITHDRAWAL。")

        with self.db.connection() as conn:
            row = conn.execute("SELECT * FROM account_state WHERE id = 1").fetchone()
            cash = float(row["cash_cny"])
            ext_net = float(row["external_net_deposit_cny"])
            hwm = float(row["high_water_mark_cny"])

            if dir_u == "WITHDRAWAL" and amount_cny > cash:
                raise ValueError(f"外部出金金额（{amount_cny:.2f}元）超过当前可用现金（{cash:.2f}元）。")

            delta = amount_cny if dir_u == "DEPOSIT" else -amount_cny
            new_cash = round(cash + delta, 2)
            new_ext = round(ext_net + delta, 2)
            new_hwm = round(max(0.01, hwm + delta), 2)
            now_iso = datetime.now().isoformat()
            adj_id = f"ADJ-{uuid.uuid4().hex[:8]}"

            conn.execute(
                "INSERT INTO capital_adjustments (adjustment_id, direction, amount_cny, note, created_at) VALUES (?, ?, ?, ?, ?)",
                (adj_id, dir_u, amount_cny, note, now_iso),
            )
            conn.execute(
                "UPDATE account_state SET cash_cny = ?, external_net_deposit_cny = ?, high_water_mark_cny = ?, updated_at = ? WHERE id = 1",
                (new_cash, new_ext, new_hwm, now_iso),
            )

        self.db.log_audit(
            event_type="EXTERNAL_CAPITAL_ADJUSTMENT",
            actor="USER",
            entity_id=adj_id,
            after_state={"direction": dir_u, "amount_cny": amount_cny, "external_net_deposit_cny": new_ext},
            note="外部出入金独立核算，不计入策略交易净利润",
        )
        return self.get_account_snapshot(mark_price=mark_price, current_date=current_date)

    def get_lots(self, current_date: Optional[str] = None) -> List[Dict[str, Any]]:
        today_str = current_date or date.today().isoformat()
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM inventory_lots WHERE remaining_shares > 0 ORDER BY unlock_date ASC, created_at ASC"
            ).fetchall()
            lots = []
            for r in rows:
                d = dict(r)
                d["is_sellable_today"] = d["unlock_date"] <= today_str
                lots.append(d)
            return lots

    def get_inventory_summary(self, current_date: Optional[str] = None) -> Dict[str, Any]:
        today_str = current_date or date.today().isoformat()
        lots = self.get_lots(current_date=today_str)
        total_shares = sum(l["remaining_shares"] for l in lots)
        sellable_shares = sum(l["remaining_shares"] for l in lots if l["is_sellable_today"])
        frozen_t1_shares = total_shares - sellable_shares
        total_cost = sum(l["remaining_shares"] * l["unit_cost_cny"] + l["entry_fees_cny"] * (l["remaining_shares"] / max(1, l["initial_shares"])) for l in lots)
        avg_cost = round(total_cost / total_shares, 4) if total_shares > 0 else 0.0
        return {
            "total_shares": total_shares,
            "sellable_shares": sellable_shares,
            "frozen_t1_shares": frozen_t1_shares,
            "total_cost_basis_cny": round(total_cost, 2),
            "avg_unit_cost_cny": avg_cost,
            "lots": lots,
        }

    def record_manual_fill(
        self,
        side: str,
        fill_price: float,
        fill_shares: int,
        trade_date: Optional[str] = None,
        fill_time: Optional[str] = None,
        signal_id: Optional[str] = None,
        action_id: Optional[str] = None,
        symbol: str = TARGET_SYMBOL,
        actual_fee_override_cny: Optional[float] = None,
        suggested_price_ref: Optional[float] = None,
        is_partial: bool = False,
        note: str = "",
    ) -> Dict[str, Any]:
        """
        Process a user-confirmed broker fill:
        - Enforces 601899.SH only.
        - Enforces operating_mode != STOP_TRADING.
        - Enforces 100,000 CNY single action cap (including split orders sharing action_id).
        - Enforces available cash on BUY and T+1 sellable inventory on SELL.
        - Updates lot ledger, fees, realized PnL, high-water mark, and drawdown status.
        """
        self.rules.validate_symbol(symbol)
        t_date = trade_date or date.today().isoformat()
        f_time = fill_time or datetime.now().isoformat()
        act_id = action_id or signal_id or f"ACT-{uuid.uuid4().hex[:8]}"

        with self.db.connection() as conn:
            st = conn.execute("SELECT * FROM account_state WHERE id = 1").fetchone()
            if st["operating_mode"] == "STOP_TRADING":
                raise RuntimeError("账户已触发 100% 最大回撤或 STOP_TRADING 状态，已禁止一切新交易操作。")
            cash = float(st["cash_cny"])

        inv = self.get_inventory_summary(current_date=t_date)
        side_u = side.upper()
        self.rules.validate_order_quantity(side_u, fill_shares, available_sellable=inv["sellable_shares"])

        # Enforce 100,000 CNY cap across the same action_id
        prev_action_amount = self._action_spend_tracker.get(act_id, 0.0)
        new_action_total = self.rules.validate_single_action_amount(
            fill_price, fill_shares, cumulative_action_amount=prev_action_amount
        )

        fee_bd = self.fee_engine.calculate(side=side_u, price=fill_price, shares=fill_shares)
        explicit_fee = round(actual_fee_override_cny, 2) if actual_fee_override_cny is not None else fee_bd.explicit_fees_total_cny
        gross_amt = round(fill_price * fill_shares, 2)

        realized_pnl_delta = 0.0
        now_iso = datetime.now().isoformat()

        with self.db.connection() as conn:
            st = conn.execute("SELECT * FROM account_state WHERE id = 1").fetchone()
            cash = float(st["cash_cny"])
            realized_pnl = float(st["realized_pnl_cny"])
            total_fees = float(st["total_fees_paid_cny"])
            consec_losses = int(st["consecutive_losses"])

            if side_u == "BUY":
                required_cash = round(gross_amt + explicit_fee, 2)
                if required_cash > cash + 1e-6:
                    raise ValueError(
                        f"可用现金不足：买入需 {required_cash:.2f} 元（含费用 {explicit_fee:.2f} 元），当前可用现金 {cash:.2f} 元。"
                    )
                new_cash = round(cash - required_cash, 2)
                unlock_dt = next_trading_date_str(t_date)
                lot_id = f"LOT-BUY-{uuid.uuid4().hex[:8]}"
                conn.execute(
                    """
                    INSERT INTO inventory_lots (
                        lot_id, symbol, source_type, acquire_date, unlock_date,
                        initial_shares, remaining_shares, sold_shares,
                        manual_sellable_override, unit_cost_cny, entry_fees_cny, created_at
                    ) VALUES (?, ?, 'BUY_FILL', ?, ?, ?, ?, 0, NULL, ?, ?, ?)
                    """,
                    (
                        lot_id,
                        TARGET_SYMBOL,
                        t_date,
                        unlock_dt,
                        fill_shares,
                        fill_shares,
                        fill_price,
                        explicit_fee,
                        now_iso,
                    ),
                )
            else:
                # SELL: consume unlocked lots FIFO
                lots = conn.execute(
                    """
                    SELECT * FROM inventory_lots
                    WHERE remaining_shares > 0 AND unlock_date <= ?
                    ORDER BY unlock_date ASC, created_at ASC
                    """,
                    (t_date,),
                ).fetchall()
                avail = sum(int(l["remaining_shares"]) for l in lots)
                if fill_shares > avail:
                    raise ValueError(
                        f"违反 A股 T+1 规则：试图卖出 {fill_shares} 股，但截至 {t_date} 已解锁可卖库存仅 {avail} 股（当日新买入股票不可当日卖出）。"
                    )

                to_sell = fill_shares
                cost_removed = 0.0
                for l in lots:
                    if to_sell <= 0:
                        break
                    rem = int(l["remaining_shares"])
                    take = min(rem, to_sell)
                    init_sh = max(1, int(l["initial_shares"]))
                    allocated_entry_fee = float(l["entry_fees_cny"]) * (take / init_sh)
                    cost_removed += take * float(l["unit_cost_cny"]) + allocated_entry_fee
                    new_rem = rem - take
                    new_sold = int(l["sold_shares"]) + take
                    conn.execute(
                        "UPDATE inventory_lots SET remaining_shares = ?, sold_shares = ? WHERE lot_id = ?",
                        (new_rem, new_sold, l["lot_id"]),
                    )
                    to_sell -= take

                net_proceeds = round(gross_amt - explicit_fee, 2)
                new_cash = round(cash + net_proceeds, 2)
                realized_pnl_delta = round(net_proceeds - cost_removed, 2)
                if realized_pnl_delta < 0:
                    consec_losses += 1
                elif realized_pnl_delta > 0:
                    consec_losses = 0

            new_realized_pnl = round(realized_pnl + realized_pnl_delta, 2)
            new_total_fees = round(total_fees + explicit_fee, 2)

            slip_bp = 0.0
            if suggested_price_ref and suggested_price_ref > 0:
                if side_u == "BUY":
                    slip_bp = round(((fill_price - suggested_price_ref) / suggested_price_ref) * 10000.0, 2)
                else:
                    slip_bp = round(((suggested_price_ref - fill_price) / suggested_price_ref) * 10000.0, 2)

            fill_id = f"FILL-{uuid.uuid4().hex[:8]}"
            fill_status = "PARTIAL_FILL" if is_partial else "FILLED"
            conn.execute(
                """
                INSERT INTO manual_fills (
                    fill_id, signal_id, action_id, symbol, side, fill_time, trade_date,
                    fill_price, fill_shares, gross_amount_cny, commission_cny,
                    stamp_duty_cny, transfer_fee_cny, exchange_fee_cny, regulatory_fee_cny,
                    total_fee_cny, suggested_price_ref, realized_slippage_bp,
                    realized_pnl_cny, status, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fill_id,
                    signal_id,
                    act_id,
                    TARGET_SYMBOL,
                    side_u,
                    f_time,
                    t_date,
                    fill_price,
                    fill_shares,
                    gross_amt,
                    fee_bd.broker_commission_cny,
                    fee_bd.stamp_duty_cny,
                    fee_bd.transfer_fee_cny,
                    fee_bd.exchange_handling_fee_cny,
                    fee_bd.regulatory_fee_cny,
                    explicit_fee,
                    suggested_price_ref,
                    slip_bp,
                    realized_pnl_delta,
                    fill_status,
                    note,
                    now_iso,
                ),
            )

            if signal_id:
                conn.execute(
                    "UPDATE ai_signals SET user_status = 'EXECUTED', user_decision_time = ? WHERE signal_id = ?",
                    (now_iso, signal_id),
                )

            conn.execute(
                """
                UPDATE account_state
                SET cash_cny = ?, realized_pnl_cny = ?, total_fees_paid_cny = ?, consecutive_losses = ?, updated_at = ?
                WHERE id = 1
                """,
                (new_cash, new_realized_pnl, new_total_fees, consec_losses, now_iso),
            )

        self._action_spend_tracker[act_id] = new_action_total
        self.db.log_audit(
            event_type="MANUAL_FILL_RECORDED",
            actor="USER",
            entity_id=fill_id,
            after_state={
                "side": side_u,
                "fill_price": fill_price,
                "fill_shares": fill_shares,
                "gross_amount_cny": gross_amt,
                "explicit_fee_cny": explicit_fee,
                "realized_pnl_delta_cny": realized_pnl_delta,
                "status": fill_status,
            },
            note=note or "用户录入券商实际成交回填",
        )
        return self.get_account_snapshot(mark_price=fill_price, current_date=t_date)

    def update_signal_user_status(self, signal_id: str, new_status: str, note: str = "") -> Dict[str, Any]:
        """
        Update user decision on an AI signal:
        CRITICAL RULE (#18): Clicking 'ACCEPTED' (采纳建议) ONLY marks the signal status and NEVER alters
        the account cash or inventory lots until actual broker fill is submitted via record_manual_fill!
        """
        valid = {"ACCEPTED", "IGNORED", "LATER", "CANCELLED"}
        st_u = new_status.upper()
        if st_u not in valid:
            raise ValueError(f"状态必须为 {valid} 之一；实际成交请调用成交回填接口。")
        now_iso = datetime.now().isoformat()
        with self.db.connection() as conn:
            before = conn.execute("SELECT user_status FROM ai_signals WHERE signal_id = ?", (signal_id,)).fetchone()
            if not before:
                raise KeyError(f"未找到信号 {signal_id}")
            conn.execute(
                "UPDATE ai_signals SET user_status = ?, user_decision_time = ? WHERE signal_id = ?",
                (st_u, now_iso, signal_id),
            )
        self.db.log_audit(
            event_type="SIGNAL_USER_DECISION",
            actor="USER",
            entity_id=signal_id,
            before_state={"user_status": before["user_status"]},
            after_state={"user_status": st_u, "ledger_modified": False},
            note=note or "用户更新AI建议状态（未录入券商成交前不修改真实账本持仓）",
        )
        return {"signal_id": signal_id, "user_status": st_u, "ledger_modified": False}

    def evaluate_drawdown_and_risk(self, current_equity_cny: float) -> Dict[str, Any]:
        """
        Evaluate drawdown against high-water mark:
        - Warning thresholds: 20%, 40%, 60%, 80%.
        - 100% drawdown or equity <= 0 triggers automatic STOP_TRADING.
        - Never touches the 700,000 CNY locked base position.
        """
        with self.db.connection() as conn:
            st = conn.execute("SELECT * FROM account_state WHERE id = 1").fetchone()
            hwm = max(float(st["high_water_mark_cny"]), current_equity_cny, 0.01)
            mode = st["operating_mode"]
            if current_equity_cny > float(st["high_water_mark_cny"]):
                conn.execute(
                    "UPDATE account_state SET high_water_mark_cny = ?, updated_at = ? WHERE id = 1",
                    (hwm, datetime.now().isoformat()),
                )

            dd_amount = max(0.0, round(hwm - max(0.0, current_equity_cny), 2))
            dd_pct = round(min(1.0, dd_amount / hwm), 6)

            triggered_warnings = [w for w in (0.20, 0.40, 0.60, 0.80) if dd_pct >= w - 1e-9]
            highest_warning = max(triggered_warnings) if triggered_warnings else 0.0

            triggered_stop_now = False
            if dd_pct >= 1.0 - 1e-6 or current_equity_cny <= 0.0:
                dd_pct = 1.0
                if mode != "STOP_TRADING":
                    mode = "STOP_TRADING"
                    triggered_stop_now = True
                    conn.execute(
                        "UPDATE account_state SET operating_mode = 'STOP_TRADING', updated_at = ? WHERE id = 1",
                        (datetime.now().isoformat(),),
                    )

        if triggered_stop_now:
            self.db.log_audit(
                event_type="STOP_TRADING_TRIGGERED",
                actor="RISK_ENGINE",
                after_state={"drawdown_pct": 1.0, "equity_cny": current_equity_cny},
                note="策略账户触发100%最大回撤或净值归零，已自动进入STOP_TRADING只读保护模式，严禁调用70万元底仓。",
            )

        return {
            "high_water_mark_cny": round(hwm, 2),
            "current_equity_cny": round(current_equity_cny, 2),
            "drawdown_amount_cny": dd_amount,
            "drawdown_pct": dd_pct,
            "triggered_warning_levels": triggered_warnings,
            "highest_warning_pct": highest_warning,
            "is_stop_trading": mode == "STOP_TRADING",
            "operating_mode": mode,
            "locked_base_untouched": True,
        }

    def set_operating_mode(self, mode: str, note: str = "") -> Dict[str, Any]:
        valid = {"NORMAL", "PAUSE_NEW_SIGNALS", "OBSERVE_ONLY", "REQUIRE_RECONFIRM", "STOP_TRADING"}
        if mode not in valid:
            raise ValueError(f"无效的运行安全状态: {mode}")
        with self.db.connection() as conn:
            conn.execute(
                "UPDATE account_state SET operating_mode = ?, updated_at = ? WHERE id = 1",
                (mode, datetime.now().isoformat()),
            )
        self.db.log_audit(
            event_type="OPERATING_MODE_CHANGED",
            actor="USER_OR_RISK",
            after_state={"operating_mode": mode},
            note=note,
        )
        return {"operating_mode": mode}

    def get_account_snapshot(self, mark_price: float = 24.00, current_date: Optional[str] = None) -> Dict[str, Any]:
        """Compute full isolated strategy account NetPnL, inventory, drawdown, and locked base status."""
        today_str = current_date or date.today().isoformat()
        with self.db.connection() as conn:
            st = conn.execute("SELECT * FROM account_state WHERE id = 1").fetchone()

        inv = self.get_inventory_summary(current_date=today_str)
        cash = round(float(st["cash_cny"]), 2)
        init_cap = round(float(st["initial_strategy_capital_cny"]), 2)
        ext_net = round(float(st["external_net_deposit_cny"]), 2)
        realized_pnl = round(float(st["realized_pnl_cny"]), 2)
        total_fees = round(float(st["total_fees_paid_cny"]), 2)

        # Estimate liquidation exit fee if valued net of accrued selling fees
        est_exit_fee = (
            self.fee_engine.calculate(side="SELL", price=mark_price, shares=inv["total_shares"]).explicit_fees_total_cny
            if inv["total_shares"] > 0 and mark_price > 0
            else 0.0
        )
        stock_mv = round(inv["total_shares"] * max(0.0, mark_price), 2)
        unrealized_pnl = round(stock_mv - inv["total_cost_basis_cny"], 2)

        # Strategy Net Equity = Cash + Strategy Stock Market Value - Accrued Exit Fee/Tax
        strategy_equity = round(cash + stock_mv - est_exit_fee, 2)
        # NetPnL = Ending Equity - Initial Benchmark Equity - External Net Deposit
        net_pnl = round(strategy_equity - init_cap - ext_net, 2)
        net_return_pct = round(net_pnl / max(1.0, init_cap), 6)

        dd_info = self.evaluate_drawdown_and_risk(strategy_equity)

        return {
            "symbol": TARGET_SYMBOL,
            "as_of_date": today_str,
            "mark_price": mark_price,
            "locked_base_position": {
                "amount_cny": LOCKED_BASE_POSITION_CNY,
                "status": "LOCKED_ISOLATED",
                "display_badge": "长期底仓：700,000元｜锁定",
            },
            "strategy_account": {
                "wizard_completed": bool(st["wizard_completed"]),
                "initial_capital_benchmark_cny": init_cap,
                "cash_cny": cash,
                "stock_market_value_cny": stock_mv,
                "accrued_exit_fee_cny": est_exit_fee,
                "net_equity_cny": strategy_equity,
                "external_net_deposit_cny": ext_net,
                "net_pnl_cny": net_pnl,
                "net_return_pct": net_return_pct,
                "realized_pnl_cny": realized_pnl,
                "unrealized_pnl_cny": unrealized_pnl,
                "total_fees_paid_cny": total_fees,
                "capital_utilization_pct": round(stock_mv / max(1.0, strategy_equity), 4) if strategy_equity > 0 else 0.0,
                "cash_ratio_pct": round(cash / max(1.0, strategy_equity), 4) if strategy_equity > 0 else 0.0,
                "max_single_action_limit_cny": self.rules.max_single_action_cny,
                "consecutive_losses": int(st["consecutive_losses"]),
            },
            "inventory": inv,
            "risk_and_drawdown": dd_info,
        }
