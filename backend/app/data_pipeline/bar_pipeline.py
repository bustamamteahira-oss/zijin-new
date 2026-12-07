"""
Local 1-Minute Bar Storage (Parquet partitioned by symbol/year/month/timeframe),
Completeness Scanner, CSV/Parquet Importer, and Strict Anti-Leakage Multi-Timeframe (1/5/15/30/60m) Aggregator.
"""
from datetime import datetime, time
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from backend.app.core.config import DATA_DIR, assert_disk_space_safe
from backend.app.trading_rules.ashare_rules import AShareTradingRules, TARGET_SYMBOL


EXPECTED_ASHARE_1M_BARS_PER_DAY = 240  # Morning 09:31..11:30 (120 mins) + Afternoon 13:01..15:00 (120 mins)


class BarDataPipeline:
    """
    Manages raw, normalized, and feature layers on local disk using Parquet partitions.
    Never interpolates missing minutes as real trades!
    """

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self.data_dir = Path(data_dir) if data_dir else DATA_DIR
        self.raw_dir = self.data_dir / "raw"
        self.norm_dir = self.data_dir / "normalized"
        self.feat_dir = self.data_dir / "features"
        for d in (self.raw_dir, self.norm_dir, self.feat_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.rules = AShareTradingRules()

    def _standardize_1m_dataframe(
        self,
        df: pd.DataFrame,
        source_name: str,
        quality_label: str = "REAL_1M_IMPORT",
        adjust_status: str = "UNADJUSTED_RAW_TRADABLE",
    ) -> pd.DataFrame:
        required_cols = {"timestamp", "open", "high", "low", "close", "volume"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"导入分钟K线缺少必要字段: {missing}")

        out = df.copy()
        out["timestamp"] = pd.to_datetime(out["timestamp"])
        out = out.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")

        # Filter out lunch break (11:30:01 - 12:59:59) and outside trading hours so lunch break never becomes fake bars
        valid_mask = []
        for ts in out["timestamp"]:
            t = ts.time()
            in_morning = time(9, 30) <= t <= time(11, 30)
            in_afternoon = time(13, 0) <= t <= time(15, 0)
            valid_mask.append(bool((in_morning or in_afternoon) and ts.weekday() < 5))

        out = out[valid_mask].copy()
        if out.empty:
            return out

        out["symbol"] = TARGET_SYMBOL
        out["volume"] = out["volume"].astype(np.int64)
        if "turnover" not in out.columns:
            out["turnover"] = (out["close"] * out["volume"]).round(2)
        if "adj_factor" not in out.columns:
            out["adj_factor"] = 1.0
        out["source_name"] = source_name
        out["quality_label"] = quality_label  # Never overwrite or hide synthetic vs real labels
        out["adjust_status"] = adjust_status
        out["ingested_at"] = datetime.now().isoformat()
        return out.reset_index(drop=True)

    def import_bars_to_parquet(
        self,
        df: pd.DataFrame,
        source_name: str,
        quality_label: str = "REAL_1M_IMPORT",
        adjust_status: str = "UNADJUSTED_RAW_TRADABLE",
    ) -> Dict[str, Any]:
        """Save raw and normalized 1-minute bars into partitioned Parquet files: symbol/year/month/timeframe."""
        assert_disk_space_safe(self.data_dir)
        norm_df = self._standardize_1m_dataframe(
            df, source_name=source_name, quality_label=quality_label, adjust_status=adjust_status
        )
        if norm_df.empty:
            return {"imported_rows": 0, "partitions_written": 0}

        norm_df["year"] = norm_df["timestamp"].dt.year
        norm_df["month"] = norm_df["timestamp"].dt.month

        partitions = 0
        for (yr, mo), grp in norm_df.groupby(["year", "month"]):
            raw_part_dir = self.raw_dir / f"symbol={TARGET_SYMBOL}" / f"timeframe=1m" / f"year={yr}" / f"month={mo:02d}"
            norm_part_dir = self.norm_dir / f"symbol={TARGET_SYMBOL}" / f"timeframe=1m" / f"year={yr}" / f"month={mo:02d}"
            raw_part_dir.mkdir(parents=True, exist_ok=True)
            norm_part_dir.mkdir(parents=True, exist_ok=True)

            raw_file = raw_part_dir / f"part_{source_name}.parquet"
            norm_file = norm_part_dir / "bars_1m.parquet"

            clean_grp = grp.drop(columns=["year", "month"])
            clean_grp.to_parquet(raw_file, index=False)

            if norm_file.exists():
                existing = pd.read_parquet(norm_file)
                merged = pd.concat([existing, clean_grp], ignore_index=True)
                merged = merged.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
                merged.to_parquet(norm_file, index=False)
            else:
                clean_grp.to_parquet(norm_file, index=False)
            partitions += 1

        return {
            "imported_rows": len(norm_df),
            "partitions_written": partitions,
            "earliest_timestamp": norm_df["timestamp"].min().isoformat(),
            "latest_timestamp": norm_df["timestamp"].max().isoformat(),
            "source_name": source_name,
            "quality_label": quality_label,
        }

    def load_normalized_1m_bars(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        include_synthetic_test: bool = False,
    ) -> pd.DataFrame:
        base = self.norm_dir / f"symbol={TARGET_SYMBOL}" / "timeframe=1m"
        if not base.exists():
            return pd.DataFrame()
        files = sorted(base.rglob("*.parquet"))
        if not files:
            return pd.DataFrame()
        dfs = [pd.read_parquet(f) for f in files]
        df = pd.concat(dfs, ignore_index=True)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
        if not include_synthetic_test:
            df = df[df["quality_label"] != "SYNTHETIC_TEST_FIXTURE"]
        if start_time:
            df = df[df["timestamp"] >= pd.to_datetime(start_time)]
        if end_time:
            df = df[df["timestamp"] <= pd.to_datetime(end_time)]
        return df.reset_index(drop=True)

    def scan_data_coverage_and_completeness(
        self, df: Optional[pd.DataFrame] = None, include_synthetic_test: bool = False
    ) -> Dict[str, Any]:
        """
        Honestly scan 1-minute bar coverage from IPO (2008-04-25) to current date.
        Never fills or interpolates missing minutes as real trades!
        """
        if df is None:
            df = self.load_normalized_1m_bars(include_synthetic_test=include_synthetic_test)

        ipo_date = "2008-04-25"
        if df.empty:
            return {
                "symbol": TARGET_SYMBOL,
                "target_ipo_start_date": ipo_date,
                "has_real_data": False,
                "earliest_date": None,
                "latest_date": None,
                "actual_1m_bars": 0,
                "expected_1m_bars_in_covered_days": 0,
                "covered_trading_days": 0,
                "missing_minutes_in_covered_days": 0,
                "completeness_ratio_in_covered_days": 0.0,
                "full_18yr_coverage_achieved": False,
                "honest_coverage_title": "当前本地无真实1分钟历史数据（未覆盖2008-2026完整18年区间）",
                "sources": [],
                "timeframes": ["1m"],
                "adjust_status": "NONE",
            }

        df = df.sort_values("timestamp")
        df["date_str"] = df["timestamp"].dt.strftime("%Y-%m-%d")
        daily_counts = df.groupby("date_str")["timestamp"].count().to_dict()
        covered_days = len(daily_counts)
        actual_bars = int(len(df))
        expected_in_covered = covered_days * EXPECTED_ASHARE_1M_BARS_PER_DAY
        missing_in_covered = max(0, expected_in_covered - actual_bars)
        incomplete_days = {k: int(EXPECTED_ASHARE_1M_BARS_PER_DAY - v) for k, v in daily_counts.items() if v < EXPECTED_ASHARE_1M_BARS_PER_DAY}

        earliest = df["date_str"].min()
        latest = df["date_str"].max()
        sources = sorted(df["source_name"].unique().tolist()) if "source_name" in df.columns else ["in_memory_fixture"]
        qualities = sorted(df["quality_label"].unique().tolist()) if "quality_label" in df.columns else ["SYNTHETIC_TEST_FIXTURE"]
        adj_statuses = sorted(df["adjust_status"].unique().tolist()) if "adjust_status" in df.columns else ["UNADJUSTED_RAW_TRADABLE"]

        # Approximate 18 years of A-share trading days is ~4,350 trading days (~1,044,000 1m bars)
        full_18yr = (earliest <= "2008-05-01") and (covered_days >= 4000) and (missing_in_covered == 0)
        is_synthetic = "SYNTHETIC_TEST_FIXTURE" in qualities

        if is_synthetic:
            title = f"合成测试Fixture数据（{earliest} 至 {latest}，仅用于验证引擎逻辑，非真实历史策略收益）"
        elif full_18yr:
            title = f"{earliest} 至 {latest} 完整1分钟历史数据"
        else:
            title = f"{earliest} 至 {latest} 可用分钟数据（实际覆盖 {covered_days} 个交易日，非完整18年回测）"

        return {
            "symbol": TARGET_SYMBOL,
            "target_ipo_start_date": ipo_date,
            "has_real_data": not is_synthetic and actual_bars > 0,
            "is_synthetic_fixture": is_synthetic,
            "earliest_date": earliest,
            "latest_date": latest,
            "actual_1m_bars": actual_bars,
            "expected_1m_bars_in_covered_days": expected_in_covered,
            "covered_trading_days": covered_days,
            "missing_minutes_in_covered_days": missing_in_covered,
            "incomplete_trading_days_detail": incomplete_days,
            "completeness_ratio_in_covered_days": round(actual_bars / max(1, expected_in_covered), 4),
            "full_18yr_coverage_achieved": full_18yr,
            "honest_coverage_title": title,
            "sources": sources,
            "quality_labels": qualities,
            "timeframes": ["1m", "5m", "15m", "30m", "60m"],
            "adjust_status": ",".join(adj_statuses),
        }

    @staticmethod
    def build_multi_timeframe_features_strict_no_leakage(
        df_1m: pd.DataFrame,
        macro_events: Optional[List[Dict[str, Any]]] = None,
    ) -> pd.DataFrame:
        """
        Compute 1m, 5m, 15m, 30m, and 60m features with ZERO look-ahead leakage:
        - Rule #14: Unfinished higher-timeframe (5/15/30/60m) bars MUST NOT leak into 1m decisions.
          At 1-minute decision timestamp T, higher timeframe features ONLY reference bars whose
          closing timestamp <= T (i.e., strictly completed higher-timeframe bars!).
        - Rule #17: External/macro data with `published_at > T` or `fetched_at > T` is strictly masked out at T.
        """
        if df_1m.empty:
            return pd.DataFrame()

        df = df_1m.sort_values("timestamp").copy().reset_index(drop=True)
        df["timestamp"] = pd.to_datetime(df["timestamp"])

        # 1m completed features
        df["ret_1m"] = df["close"].pct_change().fillna(0.0)
        df["range_1m"] = ((df["high"] - df["low"]) / df["close"].replace(0, np.nan)).fillna(0.0)
        df["vol_chg_1m"] = df["volume"].pct_change().replace([np.inf, -np.inf], 0.0).fillna(0.0)

        # Rolling intraday VWAP & indicators using only past/completed 1m bars
        cum_pv = (df["close"] * df["volume"]).rolling(20, min_periods=1).sum()
        cum_v = df["volume"].rolling(20, min_periods=1).sum().replace(0, np.nan)
        df["vwap_20m"] = (cum_pv / cum_v).fillna(df["close"])
        df["vwap_dev_1m"] = ((df["close"] - df["vwap_20m"]) / df["vwap_20m"].replace(0, np.nan)).fillna(0.0)

        ema12 = df["close"].ewm(span=12, adjust=False).mean()
        ema26 = df["close"].ewm(span=26, adjust=False).mean()
        df["macd_1m"] = ema12 - ema26
        df["macd_sig_1m"] = df["macd_1m"].ewm(span=9, adjust=False).mean()

        delta = df["close"].diff().fillna(0.0)
        up = delta.clip(lower=0.0).rolling(14, min_periods=1).mean()
        down = (-delta.clip(upper=0.0)).rolling(14, min_periods=1).mean()
        rs = up / down.replace(0.0, np.nan)
        df["rsi_1m"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        # Higher timeframe bars: 5m, 15m, 30m, 60m
        # Using right-closed, right-labeled resampling so a 15m bar [09:30, 09:45] has label 09:45.
        # Merging via merge_asof(..., direction='backward') guarantees that at 09:44, only the
        # PREVIOUS completed 15m bar is visible, and the 09:45 bar is NOT visible until 09:45!
        base_idx = df.set_index("timestamp")[["open", "high", "low", "close", "volume"]]

        for tf_mins in (5, 15, 30, 60):
            rule = f"{tf_mins}min"
            htf = (
                base_idx.resample(rule, closed="right", label="right")
                .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                .dropna(subset=["close"])
                .reset_index()
            )
            htf[f"close_{tf_mins}m"] = htf["close"]
            htf[f"ret_{tf_mins}m"] = htf["close"].pct_change().fillna(0.0)
            htf[f"ema_diff_{tf_mins}m"] = (
                htf["close"].ewm(span=5, adjust=False).mean()
                - htf["close"].ewm(span=15, adjust=False).mean()
            )
            htf[f"completed_bar_time_{tf_mins}m"] = htf["timestamp"]

            htf_cols = [
                "timestamp",
                f"close_{tf_mins}m",
                f"ret_{tf_mins}m",
                f"ema_diff_{tf_mins}m",
                f"completed_bar_time_{tf_mins}m",
            ]
            df = pd.merge_asof(
                df,
                htf[htf_cols],
                on="timestamp",
                direction="backward",
            )

        # Macro / Cross-market feature point-in-time join (strictly block future publication timestamps)
        df["macro_gold_ret"] = np.nan
        df["macro_copper_ret"] = np.nan
        df["macro_usdcny_ret"] = np.nan
        df["macro_available"] = False

        if macro_events:
            m_rows = []
            for ev in macro_events:
                pub_ts = pd.to_datetime(ev["published_at"])
                fetch_ts = pd.to_datetime(ev.get("fetched_at", ev["published_at"]))
                effective_visible_ts = max(pub_ts, fetch_ts)
                m_rows.append(
                    {
                        "visible_ts": effective_visible_ts,
                        "gold_ret": ev.get("gold_ret"),
                        "copper_ret": ev.get("copper_ret"),
                        "usdcny_ret": ev.get("usdcny_ret"),
                    }
                )
            mdf = pd.DataFrame(m_rows).sort_values("visible_ts")
            df = pd.merge_asof(
                df,
                mdf,
                left_on="timestamp",
                right_on="visible_ts",
                direction="backward",
            )
            df["macro_gold_ret"] = df["gold_ret"]
            df["macro_copper_ret"] = df["copper_ret"]
            df["macro_usdcny_ret"] = df["usdcny_ret"]
            df["macro_available"] = df["visible_ts"].notna()
            df = df.drop(columns=["visible_ts", "gold_ret", "copper_ret", "usdcny_ret"], errors="ignore")

        return df
