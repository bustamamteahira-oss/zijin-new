"""
Local In-App and Browser Notification API queue manager:
- No third-party cloud push (no WeChat, SMS, Email, Telegram).
- Supports quiet hours (免打扰时段), severity levels, and duplicate suppression.
"""
import uuid
from datetime import datetime, time
from typing import Any, Dict, List, Optional
from backend.app.core.config import AppSettings
from backend.app.database.db import DatabaseManager


class LocalNotifier:
    """Manages local in-app notifications and browser Notification API payloads."""

    def __init__(self, db: Optional[DatabaseManager] = None) -> None:
        self.db = db or DatabaseManager()
        self.cfg = AppSettings().app_cfg.get("notifications", {})
        self.min_repeat_sec = int(self.cfg.get("min_repeat_interval_seconds", 180))
        self._last_sent_by_key: Dict[str, datetime] = {}

    def _is_in_quiet_hours(self, dt: datetime) -> bool:
        q_start = self.cfg.get("quiet_hours_start", "23:00")
        q_end = self.cfg.get("quiet_hours_end", "08:00")
        try:
            s_h, s_m = [int(x) for x in q_start.split(":")]
            e_h, e_m = [int(x) for x in q_end.split(":")]
            t = dt.time()
            start_t, end_t = time(s_h, s_m), time(e_h, e_m)
            if start_t <= end_t:
                return start_t <= t <= end_t
            return t >= start_t or t <= end_t
        except Exception:
            return False

    def emit(
        self,
        category: str,
        level: str,
        title: str,
        message: str,
        now: Optional[datetime] = None,
        force: bool = False,
    ) -> Optional[Dict[str, Any]]:
        now_dt = now or datetime.now()
        dedup_key = f"{category}:{title}"
        if not force and dedup_key in self._last_sent_by_key:
            elapsed = (now_dt - self._last_sent_by_key[dedup_key]).total_seconds()
            if elapsed < self.min_repeat_sec:
                return None

        self._last_sent_by_key[dedup_key] = now_dt
        notif_id = f"NOTIF-{uuid.uuid4().hex[:8]}"
        in_quiet = self._is_in_quiet_hours(now_dt)

        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO notifications (notif_id, category, level, title, message, is_read, created_at)
                VALUES (?, ?, ?, ?, ?, 0, ?)
                """,
                (notif_id, category, level.upper(), title, message, now_dt.isoformat()),
            )

        return {
            "notif_id": notif_id,
            "category": category,
            "level": level.upper(),
            "title": title,
            "message": message,
            "browser_push_allowed": (not in_quiet) or (level.upper() == "CRITICAL"),
            "quiet_hours_active": in_quiet,
            "created_at": now_dt.isoformat(),
        }

    def list_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM notifications ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
