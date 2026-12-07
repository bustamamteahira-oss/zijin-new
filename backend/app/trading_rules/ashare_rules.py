"""A-Share (SSE 601899.SH) trading rules, session clock, lot sizes, and price limits."""
from datetime import date, datetime, time
from typing import Dict, Any, Optional, Tuple

TARGET_SYMBOL = "601899.SH"
LOCKED_BASE_POSITION_CNY = 700000.0
MAX_SINGLE_ACTION_CNY = 100000.0


class AShareTradingRules:
    """Configurable SSE A-Share rule validator for 601899.SH."""

    def __init__(
        self,
        symbol: str = TARGET_SYMBOL,
        lot_size: int = 100,
        tick_size: float = 0.01,
        price_limit_pct: float = 0.10,
        max_single_action_cny: float = MAX_SINGLE_ACTION_CNY,
    ) -> None:
        self.symbol = symbol
        self.lot_size = lot_size
        self.tick_size = tick_size
        self.price_limit_pct = price_limit_pct
        self.max_single_action_cny = max_single_action_cny

    def validate_symbol(self, symbol: str) -> None:
        """Strictly allow only 601899.SH for actual trading suggestions or fills."""
        if symbol != self.symbol:
            raise ValueError(
                f"禁止非目标标的交易：当前系统唯一允许交易标的为 {self.symbol}（紫金矿业A股），拒绝标的 {symbol}。"
            )

    def round_to_tick(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, 2)

    def calc_limit_prices(self, prev_close: float) -> Tuple[float, float]:
        """Calculate SSE +/-10% daily price limits rounded to 0.01 tick."""
        lower = self.round_to_tick(prev_close * (1.0 - self.price_limit_pct))
        upper = self.round_to_tick(prev_close * (1.0 + self.price_limit_pct))
        return lower, upper

    def is_price_at_limit(self, price: float, prev_close: float) -> Dict[str, bool]:
        lower, upper = self.calc_limit_prices(prev_close)
        p = self.round_to_tick(price)
        return {
            "at_limit_up": p >= upper,
            "at_limit_down": p <= lower,
            "lower_limit": lower,
            "upper_limit": upper,
        }

    def is_trading_minute(self, dt: datetime, holidays: Optional[set] = None) -> Dict[str, Any]:
        """Check whether a timestamp in Asia/Shanghai is within continuous auction sessions."""
        if dt.weekday() >= 5:
            return {"is_open": False, "session": "WEEKEND", "reason": "周末休市"}
        if holidays and dt.date().isoformat() in holidays:
            return {"is_open": False, "session": "HOLIDAY", "reason": "法定节假日休市"}

        t = dt.time()
        # Morning continuous auction: 09:30 - 11:30
        if time(9, 30) <= t <= time(11, 30):
            return {"is_open": True, "session": "MORNING_CONTINUOUS", "reason": "上午连续竞价"}
        # Lunch break: 11:30:01 - 12:59:59
        if time(11, 30) < t < time(13, 0):
            return {"is_open": False, "session": "LUNCH_BREAK", "reason": "午间休市（禁止生成连续交易K线或信号）"}
        # Afternoon continuous auction: 13:00 - 14:57, closing call auction 14:57 - 15:00
        if time(13, 0) <= t < time(14, 57):
            return {"is_open": True, "session": "AFTERNOON_CONTINUOUS", "reason": "下午连续竞价"}
        if time(14, 57) <= t <= time(15, 0):
            return {"is_open": True, "session": "CLOSING_CALL_AUCTION", "reason": "收盘集合竞价"}
        if time(9, 15) <= t <= time(9, 25):
            return {"is_open": False, "session": "OPENING_CALL_AUCTION", "reason": "开盘集合竞价（默认不发出日内做T指令）"}
        return {"is_open": False, "session": "AFTER_HOURS", "reason": "非交易时段"}

    def validate_order_quantity(self, side: str, shares: int, available_sellable: int = 0) -> None:
        if shares <= 0:
            raise ValueError("委托股数必须大于 0。")
        if side.upper() == "BUY":
            if shares % self.lot_size != 0:
                raise ValueError(f"A股买入委托股数必须为 {self.lot_size} 股的整数倍，当前为 {shares} 股。")
        elif side.upper() == "SELL":
            if shares > available_sellable:
                raise ValueError(f"可卖股数不足：请求卖出 {shares} 股，当前可卖库存仅 {available_sellable} 股（遵守T+1规则）。")
            # A-share odd lot rule: odd lots (<100 remainder) must be sold in one shot if not a multiple of 100
            if shares % self.lot_size != 0 and shares != available_sellable:
                rem = available_sellable % self.lot_size
                if shares % self.lot_size != rem:
                    raise ValueError(f"A股零股卖出必须一次性卖出剩余零股（{rem}股），当前请求 {shares} 股不符合规则。")
        else:
            raise ValueError(f"未知交易方向: {side}")

    def validate_single_action_amount(self, price: float, shares: int, cumulative_action_amount: float = 0.0) -> float:
        """Enforce <= 100,000 CNY per strategy action (including split sub-orders)."""
        order_amount = round(price * shares, 2)
        total_action_amount = round(cumulative_action_amount + order_amount, 2)
        if total_action_amount > self.max_single_action_cny + 1e-6:
            raise ValueError(
                f"违反单次交易动作10万元上限：当前累计金额 {total_action_amount:.2f} 元 > 上限 {self.max_single_action_cny:.2f} 元（禁止拆单绕过）。"
            )
        return total_action_amount

    def clamp_shares_to_100k_and_cash(
        self,
        side: str,
        price: float,
        desired_shares: int,
        available_cash: float,
        available_sellable: int,
        estimated_fee_rate: float = 0.0008,
    ) -> int:
        """Clamp shares so single action <= 100,000 CNY and within available cash / sellable inventory."""
        if price <= 0 or desired_shares <= 0:
            return 0
        max_by_100k = int(self.max_single_action_cny // price)
        if side.upper() == "BUY":
            # Reserve min 5 CNY or proportional fee buffer
            spendable = max(0.0, available_cash - max(10.0, available_cash * estimated_fee_rate))
            max_by_cash = int(spendable // price)
            raw_max = min(desired_shares, max_by_100k, max_by_cash)
            return (raw_max // self.lot_size) * self.lot_size
        else:
            raw_max = min(desired_shares, max_by_100k, available_sellable)
            if raw_max < available_sellable:
                return (raw_max // self.lot_size) * self.lot_size
            return raw_max
