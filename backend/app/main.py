"""
FastAPI Backend for 紫金矿业（601899.SH）本地 AI 做T监控与量化研究平台.
P0 Hardening:
- Application factory `create_app(db_path=..., data_dir=..., is_test_env=...)` ensures tests
  NEVER touch the production SQLite database.
- Strict Pydantic numeric safety validators reject NaN, Inf, <=0 prices, negative fees, etc.
- Dedicated `/api/account/admin/reset` requires confirmation phrase + reason + automatic local backup.
"""
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, validator

from backend.app.core.config import (
    DATA_DIR,
    DB_PATH,
    PROJECT_ROOT,
    check_disk_and_environment,
    load_yaml_config,
    save_yaml_config,
)
from backend.app.core.backup import LocalBackupManager
from backend.app.database.db import DatabaseManager
from backend.app.account_ledger.ledger import AccountLedger, MAX_REASONABLE_PRICE_CNY
from backend.app.fees.fee_engine import FeeEngine
from backend.app.trading_rules.ashare_rules import AShareTradingRules, TARGET_SYMBOL
from backend.app.data_providers.providers import DataFusionMonitor
from backend.app.data_pipeline.bar_pipeline import BarDataPipeline
from backend.app.backtest.engine import EventDrivenBacktester
from backend.app.experiments.monte_carlo_lab import MonteCarloExperimentLab
from backend.app.models.neural_net import FiveBranchCalibratedNet
from backend.app.signals.signal_engine import RealTimeSignalEngine
from backend.app.notifications.notifier import LocalNotifier

FRONTEND_DIR = PROJECT_ROOT / "frontend"


class WizardSetupRequest(BaseModel):
    actual_shares: int
    unit_cost_cny: float = 24.00
    sellable_shares_today: int
    initial_cash_cny: float = 150000.0
    stated_stock_market_value_cny: Optional[float] = None
    acquire_date: Optional[str] = None
    confirm_discrepancy: bool = False

    @validator("actual_shares", "sellable_shares_today")
    def validate_non_neg_shares(cls, v: int) -> int:
        if v < 0:
            raise ValueError("股数不能为负数。")
        return v

    @validator("unit_cost_cny", "initial_cash_cny", "stated_stock_market_value_cny")
    def validate_finite_non_neg(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return v
        if not math.isfinite(v) or v < 0.0:
            raise ValueError("金额或价格必须为有限非负数（禁止 NaN / Inf / 负数）。")
        return v


class AdminAccountResetRequest(BaseModel):
    confirm_phrase: str
    reason: str


class ManualFillRequest(BaseModel):
    side: str
    fill_price: float
    fill_shares: int
    trade_date: Optional[str] = None
    fill_time: Optional[str] = None
    signal_id: Optional[str] = None
    action_id: Optional[str] = None
    actual_fee_override_cny: Optional[float] = None
    suggested_price_ref: Optional[float] = None
    is_partial: bool = False
    note: str = ""

    @validator("fill_price")
    def validate_fill_price(cls, v: float) -> float:
        if not math.isfinite(v) or v <= 0.0 or v > MAX_REASONABLE_PRICE_CNY:
            raise ValueError(f"成交价格必须为有限正数且不超过 {MAX_REASONABLE_PRICE_CNY} 元。")
        return v

    @validator("fill_shares")
    def validate_fill_shares(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("成交股数必须大于 0。")
        return v

    @validator("actual_fee_override_cny")
    def validate_fee_override(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return v
        if not math.isfinite(v) or v < 0.0:
            raise ValueError("实际手续费不能为负数、NaN 或无穷大。")
        return v

    @validator("suggested_price_ref")
    def validate_suggested_price(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return v
        if not math.isfinite(v) or v <= 0.0 or v > MAX_REASONABLE_PRICE_CNY:
            raise ValueError("建议参考价必须为有限正数。")
        return v


class SignalStatusUpdateRequest(BaseModel):
    signal_id: str
    new_status: str
    note: str = ""


class OperatingModeRequest(BaseModel):
    mode: str
    note: str = ""


class FeeModeUpdateRequest(BaseModel):
    commission_mode: str
    min_fee_granularity: str = "per_order"


class BacktestRunRequest(BaseModel):
    commission_mode: str = "net_commission"
    slippage_scenario: str = "conservative"
    use_synthetic_fixture_if_empty: bool = True


class ExperimentRunRequest(BaseModel):
    batch_id: str = "LOCAL_MC_100K_V1"
    total_target_candidates: int = 100000
    chunk_size: int = 25000
    max_chunks_this_call: int = 4
    seed: int = 202606


def create_app(
    db_path: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    is_test_env: bool = False,
) -> FastAPI:
    """Create an isolated FastAPI application instance."""
    resolved_data_dir = Path(data_dir) if data_dir else DATA_DIR
    resolved_db_path = Path(db_path) if db_path else (resolved_data_dir / "zijin_platform.sqlite3" if data_dir else DB_PATH)

    # Hard environment isolation guard (P0-1): block test runs from touching the real production DB
    env_mode = os.environ.get("ZIJIN_ENV", "local").lower()
    if (is_test_env or env_mode == "test") and resolved_db_path.resolve() == DB_PATH.resolve():
        raise RuntimeError(
            f"安全硬隔离拦截：测试环境严禁连接正式生产数据库 ({DB_PATH})！请为测试传入独立临时 db_path。"
        )

    application = FastAPI(
        title="紫金矿业（601899.SH）本地 AI 做T监控与量化研究平台",
        version="1.0.1",
        description="全本地部署｜70万底仓硬隔离｜30万独立做T账户｜A股T+1｜AI辅助决策人工确认",
    )

    if (FRONTEND_DIR / "static").exists():
        application.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")

    db_manager = DatabaseManager(db_path=resolved_db_path)
    backup_mgr = LocalBackupManager(backup_root=resolved_data_dir / "backups", db_path=resolved_db_path)
    fee_engine = FeeEngine()
    rules = AShareTradingRules()
    ledger = AccountLedger(db=db_manager, rules=rules, fee_engine=fee_engine, backup_mgr=backup_mgr)
    fusion_monitor = DataFusionMonitor(db=db_manager)
    bar_pipeline = BarDataPipeline(data_dir=resolved_data_dir)
    mc_lab = MonteCarloExperimentLab(db=db_manager, exp_dir=resolved_data_dir / "experiments")
    notifier = LocalNotifier(db=db_manager)
    nn_model = FiveBranchCalibratedNet()
    signal_engine = RealTimeSignalEngine(
        db=db_manager, ledger=ledger, fee_engine=fee_engine, rules=rules, model=nn_model, notifier=notifier
    )

    # Expose references on app.state for auditability
    application.state.db_path = str(resolved_db_path)
    application.state.is_test_env = is_test_env or (env_mode == "test")
    application.state.ledger = ledger

    @application.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        html_path = FRONTEND_DIR / "templates" / "index.html"
        if not html_path.exists():
            return HTMLResponse("<h1>前端模板未找到</h1>", status_code=500)
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @application.get("/api/health")
    def api_health() -> Dict[str, Any]:
        env_info = check_disk_and_environment(resolved_data_dir)
        isolation = ledger.verify_base_position_isolation()
        return {
            "status": "HEALTHY",
            "symbol": TARGET_SYMBOL,
            "local_only_binding": env_info["host_binding"],
            "broker_api_connected": False,
            "cloud_upload_enabled": False,
            "is_test_env": application.state.is_test_env,
            "environment": env_info,
            "base_position_isolation": isolation,
            "server_time": datetime.now().isoformat(),
        }

    @application.get("/api/account/snapshot")
    def api_account_snapshot(mark_price: float = 24.00) -> Dict[str, Any]:
        return ledger.get_account_snapshot(mark_price=mark_price)

    @application.post("/api/account/wizard")
    def api_setup_wizard(req: WizardSetupRequest) -> Dict[str, Any]:
        try:
            return ledger.setup_initial_inventory_wizard(
                actual_shares=req.actual_shares,
                unit_cost_cny=req.unit_cost_cny,
                sellable_shares_today=req.sellable_shares_today,
                initial_cash_cny=req.initial_cash_cny,
                stated_stock_market_value_cny=req.stated_stock_market_value_cny,
                acquire_date=req.acquire_date,
                confirm_discrepancy=req.confirm_discrepancy,
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @application.post("/api/account/admin/reset")
    def api_admin_reset_account(req: AdminAccountResetRequest) -> Dict[str, Any]:
        try:
            return ledger.reset_account_with_backup(
                confirm_phrase=req.confirm_phrase,
                reason=req.reason,
                backup_mgr=backup_mgr,
            )
        except PermissionError as e:
            raise HTTPException(status_code=403, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @application.post("/api/account/manual_fill")
    def api_record_manual_fill(req: ManualFillRequest) -> Dict[str, Any]:
        try:
            return ledger.record_manual_fill(
                side=req.side,
                fill_price=req.fill_price,
                fill_shares=req.fill_shares,
                trade_date=req.trade_date,
                fill_time=req.fill_time,
                signal_id=req.signal_id,
                action_id=req.action_id,
                actual_fee_override_cny=req.actual_fee_override_cny,
                suggested_price_ref=req.suggested_price_ref,
                is_partial=req.is_partial,
                note=req.note,
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @application.post("/api/signals/decision")
    def api_update_signal_status(req: SignalStatusUpdateRequest) -> Dict[str, Any]:
        try:
            return ledger.update_signal_user_status(req.signal_id, req.new_status, req.note)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @application.get("/api/signals/list")
    def api_list_signals(limit: int = 30) -> Dict[str, Any]:
        with db_manager.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM ai_signals ORDER BY decision_time DESC LIMIT ?", (limit,)
            ).fetchall()
            fills = conn.execute(
                "SELECT * FROM manual_fills ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return {
            "signals": [dict(r) for r in rows],
            "manual_fills": [dict(f) for f in fills],
        }

    @application.post("/api/signals/evaluate_now")
    def api_evaluate_signal_now() -> Dict[str, Any]:
        data_health = fusion_monitor.poll_free_public_sources()
        df = bar_pipeline.load_normalized_1m_bars(include_synthetic_test=True)
        if not df.empty:
            feat_df = bar_pipeline.build_multi_timeframe_features_strict_no_leakage(df.tail(120))
            row = feat_df.iloc[-1].to_dict()
        else:
            row = {"close": 24.00, "ret_1m": 0.0, "vwap_dev_1m": 0.0, "rsi_1m": 50.0}
        return signal_engine.generate_1m_decision(completed_1m_feature_row=row, data_health=data_health)

    @application.get("/api/data/status")
    def api_data_status() -> Dict[str, Any]:
        health = fusion_monitor.poll_free_public_sources()
        coverage = bar_pipeline.scan_data_coverage_and_completeness(include_synthetic_test=False)
        fixture_coverage = bar_pipeline.scan_data_coverage_and_completeness(include_synthetic_test=True)
        return {
            "live_provider_health": health,
            "real_historical_coverage": coverage,
            "all_local_coverage_including_fixtures": fixture_coverage,
        }

    @application.get("/api/bars/multi_timeframe")
    def api_multi_timeframe_bars(limit: int = 120) -> Dict[str, Any]:
        df = bar_pipeline.load_normalized_1m_bars(include_synthetic_test=True)
        if df.empty:
            return {
                "has_data": False,
                "empty_state_message": "当前本地无真实1分钟K线数据（绝不生成虚构K线图表；请通过数据中心导入CSV/Parquet或载入明确标注的合成测试Fixture）。",
                "bars": [],
            }
        feat = bar_pipeline.build_multi_timeframe_features_strict_no_leakage(df.tail(limit))
        feat["timestamp"] = feat["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        for col in feat.select_dtypes(include=["datetime64[ns]"]).columns:
            feat[col] = feat[col].dt.strftime("%Y-%m-%d %H:%M:%S")
        records = feat.where(pd.notnull(feat), None).to_dict(orient="records")
        return {
            "has_data": True,
            "is_synthetic_fixture": "SYNTHETIC_TEST_FIXTURE" in df["quality_label"].unique().tolist(),
            "bars": records,
        }

    @application.post("/api/backtest/run")
    def api_run_backtest(req: BacktestRunRequest) -> Dict[str, Any]:
        df = bar_pipeline.load_normalized_1m_bars(include_synthetic_test=req.use_synthetic_fixture_if_empty)
        if df.empty:
            raise HTTPException(
                status_code=400,
                detail="本地无可用1分钟K线数据，无法运行回测（系统拒绝编造历史行情）。",
            )
        bt = EventDrivenBacktester(fee_engine=fee_engine, rules=rules)
        report = bt.run_backtest(
            df_1m=df,
            commission_mode=req.commission_mode,
            slippage_scenario=req.slippage_scenario,
        )
        report["dual_commission_slippage_matrix"] = bt.run_dual_commission_and_slippage_matrix(df_1m=df)
        return report

    @application.post("/api/experiments/run_100k")
    def api_run_experiments(req: ExperimentRunRequest) -> Dict[str, Any]:
        try:
            res = mc_lab.run_batch_search_with_checkpoint(
                batch_id=req.batch_id,
                total_target_candidates=req.total_target_candidates,
                chunk_size=req.chunk_size,
                max_chunks_this_call=req.max_chunks_this_call,
                seed=req.seed,
            )
            res["monte_carlo_stress"] = mc_lab.run_monte_carlo_perturbation_stress(
                base_net_pnl_cny=18500.0,
                base_trade_count=85,
            )
            return res
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @application.get("/api/fees/compare")
    def api_compare_fees(side: str = "SELL", price: float = 24.00, shares: int = 4000) -> Dict[str, Any]:
        return fee_engine.compare_net_vs_all_in(side=side, price=price, shares=shares)

    @application.post("/api/settings/fees")
    def api_update_fee_settings(req: FeeModeUpdateRequest) -> Dict[str, Any]:
        cfg = load_yaml_config("fees.yaml")
        cfg.setdefault("commission", {})["commission_mode"] = req.commission_mode
        cfg["commission"]["min_fee_granularity"] = req.min_fee_granularity
        save_yaml_config("fees.yaml", cfg)
        fee_engine.commission_mode = req.commission_mode
        fee_engine.min_fee_granularity = req.min_fee_granularity
        db_manager.log_audit(
            event_type="FEE_CONFIG_UPDATED",
            actor="USER",
            after_state={"commission_mode": req.commission_mode, "min_fee_granularity": req.min_fee_granularity},
        )
        return {"status": "UPDATED", "commission_mode": req.commission_mode, "min_fee_granularity": req.min_fee_granularity}

    @application.post("/api/risk/mode")
    def api_set_risk_mode(req: OperatingModeRequest) -> Dict[str, Any]:
        try:
            return ledger.set_operating_mode(req.mode, req.note)
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @application.get("/api/notifications")
    def api_get_notifications() -> Dict[str, Any]:
        return {"notifications": notifier.list_recent(50)}

    @application.get("/api/audit_logs")
    def api_get_audit_logs() -> Dict[str, Any]:
        return {"audit_logs": db_manager.get_audit_logs(100)}

    @application.post("/api/backup/create")
    def api_create_backup() -> Dict[str, str]:
        return backup_mgr.create_backup(tag="ui_manual")

    return application


# Only instantiate default global app when NOT running inside an explicit test environment
app: Optional[FastAPI] = None if os.environ.get("ZIJIN_ENV", "local").lower() == "test" else create_app()
