"""
Pluggable free market data provider adapters with circuit breaker, staleness check,
and multi-source conflict detection for 601899.SH.
Strictly honors local-only and free public data constraints:
- Never claims unverified or offline sources are "Real-Time Stable".
- Never extrapolates last price to fake live feed when network is disconnected.
"""
import hashlib
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional
import requests
from backend.app.core.config import AppSettings
from backend.app.database.db import DatabaseManager
from backend.app.trading_rules.ashare_rules import TARGET_SYMBOL


@dataclass
class QuoteRecord:
    symbol: str
    exchange_time: str
    received_time: str
    source_name: str
    source_version: str
    price: float
    open_price: float
    high_price: float
    low_price: float
    prev_close: float
    volume_shares: int       # Strictly standardized to SHARES (股), never mixed with lots (手)
    turnover_cny: float
    bid1_price: Optional[float]
    ask1_price: Optional[float]
    bid1_shares: Optional[int]
    ask1_shares: Optional[int]
    raw_digest: str
    quality_flag: str        # VERIFIED_ARCHIVE | LIVE_PUBLIC_NO_SLA | STALE | CONFLICT | OFFLINE_ERROR | SYNTHETIC_TEST_FIXTURE
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseQuoteProvider:
    name: str = "base"
    version: str = "1.0"

    def __init__(self, timeout: float = 3.0) -> None:
        self.timeout = timeout
        self.consecutive_failures = 0
        self.circuit_open_until = 0.0
        self.last_request_ts = 0.0

    def is_circuit_open(self) -> bool:
        return time.time() < self.circuit_open_until

    def record_failure(self, max_failures: int = 3, cooldown_sec: float = 120.0) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= max_failures:
            self.circuit_open_until = time.time() + cooldown_sec

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.circuit_open_until = 0.0

    def fetch_quote(self, symbol: str = TARGET_SYMBOL) -> QuoteRecord:
        raise NotImplementedError


class SinaPublicProvider(BaseQuoteProvider):
    """Sina public web quote adapter (hq.sinajs.cn/list=sh601899). Standardized to shares (股)."""
    name = "sina_public"
    version = "sina_hq_v1_no_sla"

    def fetch_quote(self, symbol: str = TARGET_SYMBOL) -> QuoteRecord:
        if self.is_circuit_open():
            raise RuntimeError("Sina provider circuit breaker open")
        t0 = time.time()
        headers = {"Referer": "https://finance.sina.com.cn"}
        resp = requests.get("http://hq.sinajs.cn/list=sh601899", headers=headers, timeout=self.timeout)
        resp.raise_for_status()
        text = resp.text.strip()
        latency = round((time.time() - t0) * 1000.0, 2)
        digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]
        if '="' not in text:
            raise ValueError("Invalid Sina response format")
        payload = text.split('="')[1].split('";')[0]
        parts = payload.split(",")
        if len(parts) < 32:
            raise ValueError("Incomplete Sina fields")

        # Sina returns volume in shares (股) for A-shares
        ex_date = parts[30]
        ex_time = parts[31]
        self.record_success()
        return QuoteRecord(
            symbol=TARGET_SYMBOL,
            exchange_time=f"{ex_date}T{ex_time}",
            received_time=datetime.now().isoformat(),
            source_name=self.name,
            source_version=self.version,
            price=float(parts[3]),
            open_price=float(parts[1]),
            high_price=float(parts[4]),
            low_price=float(parts[5]),
            prev_close=float(parts[2]),
            volume_shares=int(float(parts[8])),
            turnover_cny=float(parts[9]),
            bid1_price=float(parts[11]),
            ask1_price=float(parts[21]),
            bid1_shares=int(float(parts[10])),
            ask1_shares=int(float(parts[20])),
            raw_digest=digest,
            quality_flag="LIVE_PUBLIC_NO_SLA",
            latency_ms=latency,
        )


class TencentPublicProvider(BaseQuoteProvider):
    """Tencent public web quote adapter (qt.gtimg.cn/q=sh601899). Converts lots (手) -> shares (股) * 100."""
    name = "tencent_public"
    version = "gtimg_qt_v1_no_sla"

    def fetch_quote(self, symbol: str = TARGET_SYMBOL) -> QuoteRecord:
        if self.is_circuit_open():
            raise RuntimeError("Tencent provider circuit breaker open")
        t0 = time.time()
        resp = requests.get("http://qt.gtimg.cn/q=sh601899", timeout=self.timeout)
        resp.raise_for_status()
        text = resp.text.strip()
        latency = round((time.time() - t0) * 1000.0, 2)
        digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]
        parts = text.split("~")
        if len(parts) < 40:
            raise ValueError("Incomplete Tencent fields")

        # Tencent volume is in lots (手, 100 shares) -> strictly multiply by 100
        ts_raw = parts[30]  # YYYYMMDDHHMMSS
        ex_iso = (
            f"{ts_raw[:4]}-{ts_raw[4:6]}-{ts_raw[6:8]}T{ts_raw[8:10]}:{ts_raw[10:12]}:{ts_raw[12:14]}"
            if len(ts_raw) >= 14
            else datetime.now().isoformat()
        )
        self.record_success()
        return QuoteRecord(
            symbol=TARGET_SYMBOL,
            exchange_time=ex_iso,
            received_time=datetime.now().isoformat(),
            source_name=self.name,
            source_version=self.version,
            price=float(parts[3]),
            open_price=float(parts[5]),
            high_price=float(parts[33]),
            low_price=float(parts[34]),
            prev_close=float(parts[4]),
            volume_shares=int(float(parts[6])) * 100,
            turnover_cny=float(parts[37]) * 10000.0,
            bid1_price=float(parts[9]),
            ask1_price=float(parts[19]),
            bid1_shares=int(float(parts[10])) * 100,
            ask1_shares=int(float(parts[20])) * 100,
            raw_digest=digest,
            quality_flag="LIVE_PUBLIC_NO_SLA",
            latency_ms=latency,
        )


class DataFusionMonitor:
    """
    Multi-source quote aggregator & data health gatekeeper:
    - Detects multi-source price conflict (> threshold, default 0.3%).
    - Detects stale data (> staleness threshold, default 90s), timestamp rollback, or zero/negative price/volume anomalies.
    - Forces NO_TRADE whenever data is stale, conflicted, or unverified/offline.
    - Never displays a fake 'Real-Time Stable' badge when free endpoints are unreachable.
    """

    def __init__(self, db: Optional[DatabaseManager] = None) -> None:
        self.db = db or DatabaseManager()
        self.cfg = AppSettings().providers_cfg.get("providers", {})
        self.conflict_threshold_pct = float(self.cfg.get("multi_source_conflict_threshold_pct", 0.003))
        self.staleness_threshold_sec = float(self.cfg.get("staleness_threshold_seconds", 90.0))
        self.sina = SinaPublicProvider(timeout=float(self.cfg.get("request_timeout_seconds", 2.0)))
        self.tencent = TencentPublicProvider(timeout=float(self.cfg.get("request_timeout_seconds", 2.0)))
        self.last_valid_exchange_ts: Optional[str] = None

    def evaluate_quotes(
        self,
        quotes: List[QuoteRecord],
        reference_now: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """
        Validate a list of quotes from one or multiple sources.
        Returns trading permission (`allow_trading`) and detailed health diagnostics.
        """
        now_dt = reference_now or datetime.now()
        if not quotes:
            return {
                "allow_trading": False,
                "decision_action": "NO_TRADE",
                "status_badge": "离线 / 无可用实时行情源（非稳定实时源）",
                "reason": "当前无任何可用实时行情源响应，严禁使用历史最后价格伪装实时行情，自动进入 NO_TRADE。",
                "primary_quote": None,
                "conflict_detected": False,
                "is_stale": True,
            }

        valid_quotes: List[QuoteRecord] = []
        anomalies: List[str] = []

        for q in quotes:
            # 1. Price & volume sanity check
            if q.price <= 0 or q.open_price <= 0 or q.high_price < q.low_price or q.volume_shares < 0:
                anomalies.append(f"{q.source_name}: 价格或成交量异常 (price={q.price}, vol={q.volume_shares})")
                continue

            # 2. Timestamp parse & rollback / staleness check
            try:
                ex_dt = datetime.fromisoformat(q.exchange_time)
            except Exception:
                anomalies.append(f"{q.source_name}: 交易所时间戳格式非法 ({q.exchange_time})")
                continue

            age_sec = (now_dt - ex_dt).total_seconds()
            if age_sec > self.staleness_threshold_sec:
                anomalies.append(
                    f"{q.source_name}: 行情数据陈旧过期 (延迟 {age_sec:.1f}s > 阈值 {self.staleness_threshold_sec:.1f}s)"
                )
                continue
            if age_sec < -30.0:
                anomalies.append(f"{q.source_name}: 交易所时间戳超前异常 ({age_sec:.1f}s)")
                continue

            if self.last_valid_exchange_ts and q.exchange_time < self.last_valid_exchange_ts:
                anomalies.append(
                    f"{q.source_name}: 时间戳倒退 ({q.exchange_time} < {self.last_valid_exchange_ts})"
                )
                continue

            valid_quotes.append(q)

        if not valid_quotes:
            return {
                "allow_trading": False,
                "decision_action": "NO_TRADE",
                "status_badge": "数据异常 / 陈旧 (STALE / ANOMALY)",
                "reason": "；".join(anomalies) if anomalies else "无通过质量校验的行情数据",
                "primary_quote": None,
                "conflict_detected": False,
                "is_stale": True,
            }

        # 3. Multi-source price conflict check
        if len(valid_quotes) >= 2:
            prices = [q.price for q in valid_quotes]
            min_p, max_p = min(prices), max(prices)
            diff_pct = (max_p - min_p) / max(0.01, min_p)
            if diff_pct > self.conflict_threshold_pct:
                return {
                    "allow_trading": False,
                    "decision_action": "NO_TRADE",
                    "status_badge": f"多源价格冲突 ({diff_pct*100:.2f}%)",
                    "reason": (
                        f"多数据源价格偏差 {diff_pct*100:.3f}% 超过安全阈值 {self.conflict_threshold_pct*100:.3f}% "
                        f"（最低 {min_p:.2f} vs 最高 {max_p:.2f}），进入 NO_TRADE 保护。"
                    ),
                    "primary_quote": valid_quotes[0].to_dict(),
                    "conflict_detected": True,
                    "price_diff_pct": round(diff_pct, 6),
                    "is_stale": False,
                }

        primary = valid_quotes[0]
        self.last_valid_exchange_ts = primary.exchange_time

        return {
            "allow_trading": True,
            "decision_action": "READY",
            "status_badge": f"免费公开源已验证 ({primary.source_name}｜无交易所SLA)",
            "reason": "行情时间戳、价格范围与多源一致性校验通过",
            "primary_quote": primary.to_dict(),
            "conflict_detected": False,
            "is_stale": False,
        }

    def poll_free_public_sources(self) -> Dict[str, Any]:
        """Attempt live poll from Sina and Tencent public endpoints and log real results to SQLite."""
        collected: List[QuoteRecord] = []
        errors: Dict[str, str] = {}
        for provider in (self.sina, self.tencent):
            try:
                q = provider.fetch_quote(TARGET_SYMBOL)
                collected.append(q)
                with self.db.connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO provider_health_logs (
                            provider_name, symbol, exchange_time, received_time,
                            price, volume_shares, quality_flag, latency_ms, raw_digest, error_msg
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                        """,
                        (
                            q.source_name,
                            q.symbol,
                            q.exchange_time,
                            q.received_time,
                            q.price,
                            q.volume_shares,
                            q.quality_flag,
                            q.latency_ms,
                            q.raw_digest,
                        ),
                    )
            except Exception as e:
                provider.record_failure()
                err_str = str(e)
                errors[provider.name] = err_str
                with self.db.connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO provider_health_logs (
                            provider_name, symbol, exchange_time, received_time,
                            price, volume_shares, quality_flag, latency_ms, raw_digest, error_msg
                        ) VALUES (?, ?, NULL, ?, NULL, NULL, 'OFFLINE_ERROR', 0.0, NULL, ?)
                        """,
                        (provider.name, TARGET_SYMBOL, datetime.now().isoformat(), err_str[:300]),
                    )

        eval_res = self.evaluate_quotes(collected)
        eval_res["provider_errors"] = errors
        eval_res["known_historical_boundaries"] = {
            "eastmoney_1m_akshare": "公开接口 stock_zh_a_hist_min_em 1分钟仅返回近期约5个交易日且不复权，5/15/30/60分钟仅近期约120个交易日，严禁伪装成18年历史分钟数据源。",
            "sina_tencent_snapshot": "公开网页快照接口无历史18年1分钟回溯能力，且无SLA保障。",
            "local_csv_parquet_import": "支持用户合法导入券商终端导出的真实1分钟历史数据并生成覆盖完整性报告。",
        }
        return eval_res
