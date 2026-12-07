"""SQLite metadata/ledger/experiment database manager with atomic transaction support."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional
from backend.app.core.config import DB_PATH


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS account_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    symbol TEXT NOT NULL DEFAULT '601899.SH',
    locked_base_capital_cny REAL NOT NULL DEFAULT 700000.0,
    initial_strategy_capital_cny REAL NOT NULL DEFAULT 300000.0,
    cash_cny REAL NOT NULL DEFAULT 150000.0,
    external_net_deposit_cny REAL NOT NULL DEFAULT 0.0,
    high_water_mark_cny REAL NOT NULL DEFAULT 300000.0,
    realized_pnl_cny REAL NOT NULL DEFAULT 0.0,
    total_fees_paid_cny REAL NOT NULL DEFAULT 0.0,
    operating_mode TEXT NOT NULL DEFAULT 'NORMAL',
    wizard_completed INTEGER NOT NULL DEFAULT 0,
    consecutive_losses INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS inventory_lots (
    lot_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL DEFAULT '601899.SH',
    source_type TEXT NOT NULL, -- INITIAL_IMPORT | BUY_FILL
    acquire_date TEXT NOT NULL,
    unlock_date TEXT NOT NULL,
    initial_shares INTEGER NOT NULL,
    remaining_shares INTEGER NOT NULL,
    sold_shares INTEGER NOT NULL DEFAULT 0,
    manual_sellable_override INTEGER,
    unit_cost_cny REAL NOT NULL,
    entry_fees_cny REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS capital_adjustments (
    adjustment_id TEXT PRIMARY KEY,
    direction TEXT NOT NULL, -- DEPOSIT | WITHDRAWAL
    amount_cny REAL NOT NULL,
    note TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ai_signals (
    signal_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL DEFAULT '601899.SH',
    decision_time TEXT NOT NULL,
    valid_until TEXT NOT NULL,
    direction TEXT NOT NULL, -- BUY | SELL | WAIT
    t_category TEXT NOT NULL,
    suggested_price REAL,
    price_band_low REAL,
    price_band_high REAL,
    suggested_shares INTEGER NOT NULL DEFAULT 0,
    suggested_amount_cny REAL NOT NULL DEFAULT 0.0,
    within_100k_limit INTEGER NOT NULL DEFAULT 1,
    expected_gross_pnl_cny REAL NOT NULL DEFAULT 0.0,
    estimated_total_cost_cny REAL NOT NULL DEFAULT 0.0,
    expected_net_pnl_cny REAL NOT NULL DEFAULT 0.0,
    breakeven_price REAL,
    calibrated_prob REAL,
    uncertainty_score REAL,
    timeframe_alignment_json TEXT,
    macro_inputs_json TEXT,
    cost_breakdown_json TEXT,
    rationale TEXT,
    counter_evidence TEXT,
    why_not_wait_or_trade TEXT,
    invalidation_condition TEXT,
    data_quality_status TEXT NOT NULL,
    model_version TEXT NOT NULL,
    user_status TEXT NOT NULL DEFAULT 'PENDING',
    user_decision_time TEXT,
    raw_snapshot_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS manual_fills (
    fill_id TEXT PRIMARY KEY,
    signal_id TEXT,
    action_id TEXT NOT NULL,
    symbol TEXT NOT NULL DEFAULT '601899.SH',
    side TEXT NOT NULL, -- BUY | SELL
    fill_time TEXT NOT NULL,
    trade_date TEXT NOT NULL,
    fill_price REAL NOT NULL,
    fill_shares INTEGER NOT NULL,
    gross_amount_cny REAL NOT NULL,
    commission_cny REAL NOT NULL,
    stamp_duty_cny REAL NOT NULL,
    transfer_fee_cny REAL NOT NULL,
    exchange_fee_cny REAL NOT NULL,
    regulatory_fee_cny REAL NOT NULL,
    total_fee_cny REAL NOT NULL,
    suggested_price_ref REAL,
    realized_slippage_bp REAL,
    realized_pnl_cny REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL, -- FILLED | PARTIAL_FILL
    note TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_manual_fills_action_id ON manual_fills(action_id);
CREATE INDEX IF NOT EXISTS idx_manual_fills_signal_id ON manual_fills(signal_id);

CREATE TABLE IF NOT EXISTS provider_health_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider_name TEXT NOT NULL,
    symbol TEXT NOT NULL,
    exchange_time TEXT,
    received_time TEXT NOT NULL,
    price REAL,
    volume_shares INTEGER,
    quality_flag TEXT NOT NULL,
    latency_ms REAL,
    raw_digest TEXT,
    error_msg TEXT
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    exp_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    seed INTEGER NOT NULL,
    params_json TEXT NOT NULL,
    data_range TEXT NOT NULL,
    net_pnl_cny REAL,
    max_drawdown_pct REAL,
    total_cost_cny REAL,
    trade_count INTEGER,
    profit_factor REAL,
    win_rate REAL,
    oos_net_pnl_cny REAL,
    status TEXT NOT NULL,
    runtime_ms REAL,
    error_msg TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notifications (
    notif_id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    level TEXT NOT NULL,
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    is_read INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    entity_id TEXT,
    before_json TEXT,
    after_json TEXT,
    note TEXT,
    created_at TEXT NOT NULL
);
"""


class DatabaseManager:
    """Thread-safe SQLite manager with automatic schema initialization and IMMEDIATE transactions."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA_SQL)
            cur = conn.execute("SELECT COUNT(*) FROM account_state WHERE id = 1")
            if cur.fetchone()[0] == 0:
                now = datetime.now().isoformat()
                conn.execute(
                    """
                    INSERT INTO account_state (
                        id, symbol, locked_base_capital_cny, initial_strategy_capital_cny,
                        cash_cny, external_net_deposit_cny, high_water_mark_cny,
                        realized_pnl_cny, total_fees_paid_cny, operating_mode,
                        wizard_completed, consecutive_losses, updated_at
                    ) VALUES (1, '601899.SH', 700000.0, 300000.0, 150000.0, 0.0, 300000.0, 0.0, 0.0, 'NORMAL', 0, 0, ?)
                    """,
                    (now,),
                )

    @contextmanager
    def connection(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def immediate_transaction(self) -> Generator[sqlite3.Connection, None, None]:
        """Acquire a write lock immediately (BEGIN IMMEDIATE) for atomic balance/cap validation."""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def log_audit(
        self,
        event_type: str,
        actor: str,
        entity_id: Optional[str] = None,
        before_state: Any = None,
        after_state: Any = None,
        note: str = "",
    ) -> None:
        now = datetime.now().isoformat()
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (event_type, actor, entity_id, before_json, after_json, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_type,
                    actor,
                    entity_id,
                    json.dumps(before_state, ensure_ascii=False) if before_state is not None else None,
                    json.dumps(after_state, ensure_ascii=False) if after_state is not None else None,
                    note,
                    now,
                ),
            )

    def get_audit_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
