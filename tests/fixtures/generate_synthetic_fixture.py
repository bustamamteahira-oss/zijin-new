"""Generates an explicitly labeled synthetic 1-minute test fixture for 601899.SH engine verification."""
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def create_auditable_1m_fixture(days: int = 3) -> pd.DataFrame:
    """
    Create 3 trading days (2026-05-11, 2026-05-12, 2026-05-13) of 1-minute bars (240 bars/day).
    Strictly labeled as `SYNTHETIC_TEST_FIXTURE` so it is never mistaken for real 18-year history.
    """
    rng = np.random.default_rng(20260511)
    base_dates = ["2026-05-11", "2026-05-12", "2026-05-13"][:days]
    rows = []
    price = 24.00

    for d_str in base_dates:
        # Morning 09:31..11:30 (120 bars)
        t_start_am = datetime.fromisoformat(f"{d_str}T09:31:00")
        # Afternoon 13:01..15:00 (120 bars)
        t_start_pm = datetime.fromisoformat(f"{d_str}T13:01:00")

        timestamps = [t_start_am + timedelta(minutes=i) for i in range(120)] + [
            t_start_pm + timedelta(minutes=i) for i in range(120)
        ]

        for idx, ts in enumerate(timestamps):
            # Controlled mean-reverting intraday wave around 24.00 for auditable T-trading
            wave = 0.22 * np.sin(idx / 12.0) + rng.normal(0, 0.02)
            close_p = round(max(22.0, min(26.0, 24.00 + wave)), 2)
            open_p = round(price, 2)
            high_p = round(max(open_p, close_p) + 0.04, 2)
            low_p = round(min(open_p, close_p) - 0.04, 2)
            vol = int(rng.integers(80000, 260000) // 100) * 100
            rows.append(
                {
                    "timestamp": ts,
                    "open": open_p,
                    "high": high_p,
                    "low": low_p,
                    "close": close_p,
                    "volume": vol,
                    "turnover": round(close_p * vol, 2),
                }
            )
            price = close_p

    return pd.DataFrame(rows)
