"""A-Share Transaction Cost Engine with explicit Net/All-in/Unverified commission modes."""
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional
from backend.app.core.config import AppSettings


@dataclass
class FeeBreakdown:
    side: str
    gross_amount_cny: float
    commission_mode: str
    min_fee_granularity: str
    charge_events: int
    broker_commission_cny: float
    exchange_handling_fee_cny: float
    regulatory_fee_cny: float
    transfer_fee_cny: float
    stamp_duty_cny: float
    explicit_fees_total_cny: float
    slippage_bp: float
    slippage_cost_cny: float
    market_impact_cost_cny: float
    total_all_in_cost_cny: float
    fee_version: str
    effective_date: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FeeEngine:
    """
    Calculates itemized transaction fees for 601899.SH without double-counting:
    - Broker commission: 0.000085 (0.85 bps), min 5.0 CNY per charge event, both sides.
    - Commission mode:
        * 'all_in_commission' (全佣): exchange handling fee & regulatory fee are included inside broker commission (not added separately).
        * 'net_commission' (净佣): exchange handling fee (0.00341%) + optional regulatory fee are added on top of broker commission.
        * 'unverified' (未核验): defaults conservative calculation to net_commission for safety and exposes side-by-side comparison of both.
    - Transfer fee (过户费): 0.001% both sides (CSDC fee, independent of broker commission).
    - Stamp duty (印花税): 0.05% on SELL side only, 0 on BUY side (effective 2023-08-28).
    - Slippage & Market Impact: strictly separated from statutory fees and commission.
    """

    def __init__(self, fee_config: Optional[Dict[str, Any]] = None) -> None:
        if fee_config is None:
            fee_config = AppSettings().fees_cfg
        self.cfg = fee_config
        self.fee_version = self.cfg.get("fee_version", "SSE_2023_08_28_V1")
        self.effective_date = self.cfg.get("effective_date", "2023-08-28")

        comm = self.cfg.get("commission", {})
        self.broker_rate = float(comm.get("broker_rate", 0.000085))
        self.min_commission_cny = float(comm.get("min_commission_cny", 5.0))
        self.commission_mode = comm.get("commission_mode", "unverified")
        self.min_fee_granularity = comm.get("min_fee_granularity", "per_order")

        stat = self.cfg.get("statutory_fees", {})
        self.exchange_handling_rate = float(stat.get("exchange_handling_fee_rate", 0.0000341))
        self.regulatory_rate = float(stat.get("regulatory_fee_rate", 0.00002))
        self.reg_included = bool(stat.get("regulatory_fee_included_in_exchange_or_broker", True))
        self.transfer_rate = float(stat.get("transfer_fee_rate", 0.00001))
        self.stamp_duty_buy = float(stat.get("stamp_duty_buy_rate", 0.0))
        self.stamp_duty_sell = float(stat.get("stamp_duty_sell_rate", 0.0005))

        slip = self.cfg.get("slippage_scenarios", {})
        self.slippage_scenarios = {
            "baseline": float(slip.get("baseline_bp", 2.0)),
            "conservative": float(slip.get("conservative_bp", 5.0)),
            "stress": float(slip.get("stress_bp", 10.0)),
        }
        self.default_slippage_scenario = slip.get("default_scenario", "conservative")

    def calculate(
        self,
        side: str,
        price: float,
        shares: int,
        commission_mode_override: Optional[str] = None,
        slippage_scenario: Optional[str] = None,
        custom_slippage_bp: Optional[float] = None,
        charge_events: int = 1,
        sub_order_amounts: Optional[List[float]] = None,
        minute_turnover_cny: float = 0.0,
        minute_volatility_pct: float = 0.001,
    ) -> FeeBreakdown:
        side_u = side.upper()
        if side_u not in ("BUY", "SELL"):
            raise ValueError(f"不支持的买卖方向: {side}")

        gross = round(price * shares, 2)
        if gross <= 0 or shares <= 0:
            return FeeBreakdown(
                side=side_u,
                gross_amount_cny=0.0,
                commission_mode=commission_mode_override or self.commission_mode,
                min_fee_granularity=self.min_fee_granularity,
                charge_events=0,
                broker_commission_cny=0.0,
                exchange_handling_fee_cny=0.0,
                regulatory_fee_cny=0.0,
                transfer_fee_cny=0.0,
                stamp_duty_cny=0.0,
                explicit_fees_total_cny=0.0,
                slippage_bp=0.0,
                slippage_cost_cny=0.0,
                market_impact_cost_cny=0.0,
                total_all_in_cost_cny=0.0,
                fee_version=self.fee_version,
                effective_date=self.effective_date,
            )

        mode = commission_mode_override or self.commission_mode

        # 1. Broker commission (respecting 5 CNY minimum per charging event)
        if sub_order_amounts and self.min_fee_granularity in ("per_order", "per_fill"):
            events = len(sub_order_amounts)
            broker_comm = sum(max(self.min_commission_cny, round(a * self.broker_rate, 2)) for a in sub_order_amounts)
        else:
            events = max(1, int(charge_events)) if self.min_fee_granularity != "per_action" else 1
            raw_comm = gross * self.broker_rate
            broker_comm = max(self.min_commission_cny * events, round(raw_comm, 2))

        # 2. Exchange handling fee & regulatory fee (strictly prevent double counting!)
        if mode == "all_in_commission":
            # All-in commission already covers exchange handling and regulatory fee
            exchange_fee = 0.0
            regulatory_fee = 0.0
        elif mode in ("net_commission", "unverified"):
            # Net commission charges exchange handling fee separately
            exchange_fee = round(gross * self.exchange_handling_rate, 2)
            regulatory_fee = 0.0 if self.reg_included else round(gross * self.regulatory_rate, 2)
        else:
            raise ValueError(f"未知的佣金模式: {mode}")

        # 3. Transfer fee (CSDC 0.001% both sides)
        transfer_fee = round(gross * self.transfer_rate, 2)

        # 4. Stamp duty (SELL side only 0.05%, BUY side 0)
        stamp_rate = self.stamp_duty_sell if side_u == "SELL" else self.stamp_duty_buy
        stamp_duty = round(gross * stamp_rate, 2)

        explicit_total = round(
            broker_comm + exchange_fee + regulatory_fee + transfer_fee + stamp_duty, 2
        )

        # 5. Slippage (separate from explicit fees)
        if custom_slippage_bp is not None:
            slip_bp = float(custom_slippage_bp)
        else:
            scen = slippage_scenario or self.default_slippage_scenario
            slip_bp = self.slippage_scenarios.get(scen, 5.0)
        slippage_cost = round(gross * (slip_bp / 10000.0), 2)

        # 6. Optional market impact cost
        impact_cost = 0.0
        if self.cfg.get("market_impact", {}).get("enabled", True) and minute_turnover_cny > 0:
            part_rate = min(1.0, gross / minute_turnover_cny)
            p_coeff = float(self.cfg.get("market_impact", {}).get("participation_coeff", 0.15))
            v_coeff = float(self.cfg.get("market_impact", {}).get("volatility_coeff", 0.50))
            impact_pct = p_coeff * (part_rate ** 0.5) * max(0.0005, minute_volatility_pct) * v_coeff
            impact_cost = round(gross * impact_pct, 2)

        total_all_in = round(explicit_total + slippage_cost + impact_cost, 2)

        return FeeBreakdown(
            side=side_u,
            gross_amount_cny=gross,
            commission_mode=mode,
            min_fee_granularity=self.min_fee_granularity,
            charge_events=events,
            broker_commission_cny=round(broker_comm, 2),
            exchange_handling_fee_cny=exchange_fee,
            regulatory_fee_cny=regulatory_fee,
            transfer_fee_cny=transfer_fee,
            stamp_duty_cny=stamp_duty,
            explicit_fees_total_cny=explicit_total,
            slippage_bp=slip_bp,
            slippage_cost_cny=slippage_cost,
            market_impact_cost_cny=impact_cost,
            total_all_in_cost_cny=total_all_in,
            fee_version=self.fee_version,
            effective_date=self.effective_date,
        )

    def compare_net_vs_all_in(self, side: str, price: float, shares: int) -> Dict[str, Any]:
        """Generate dual-scenario fee comparison when commission_mode is unverified."""
        net_res = self.calculate(side=side, price=price, shares=shares, commission_mode_override="net_commission")
        all_in_res = self.calculate(side=side, price=price, shares=shares, commission_mode_override="all_in_commission")
        return {
            "configured_mode": self.commission_mode,
            "net_commission_scenario": net_res.to_dict(),
            "all_in_commission_scenario": all_in_res.to_dict(),
            "explicit_fee_difference_cny": round(
                net_res.explicit_fees_total_cny - all_in_res.explicit_fees_total_cny, 2
            ),
        }

    def reconcile_broker_statement(
        self,
        side: str,
        price: float,
        shares: int,
        actual_total_fee_cny: float,
    ) -> Dict[str, Any]:
        """Compare user's broker settlement statement fee against net and all-in models."""
        comp = self.compare_net_vs_all_in(side, price, shares)
        net_fee = comp["net_commission_scenario"]["explicit_fees_total_cny"]
        all_in_fee = comp["all_in_commission_scenario"]["explicit_fees_total_cny"]
        diff_net = round(actual_total_fee_cny - net_fee, 2)
        diff_all_in = round(actual_total_fee_cny - all_in_fee, 2)
        inferred = "all_in_commission" if abs(diff_all_in) <= abs(diff_net) else "net_commission"
        return {
            "actual_total_fee_cny": actual_total_fee_cny,
            "net_model_fee_cny": net_fee,
            "all_in_model_fee_cny": all_in_fee,
            "diff_vs_net_cny": diff_net,
            "diff_vs_all_in_cny": diff_all_in,
            "recommended_mode": inferred,
        }
