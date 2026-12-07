# 系统架构设计（全本地部署 / Intel Mac 兼容）

1. **网络与隐私边界**：FastAPI 后端强制校验 `host != 0.0.0.0`，仅监听 `127.0.0.1`。无任何券商交易接口或云端遥测上传。
2. **存储分层**：
   - `SQLite` (`data/zijin_platform.sqlite3`)：存储账户状态、T+1 持仓批次、AI 建议快照、人工成交回填、数据源健康日志与不可篡改审计日志。
   - `Parquet` (`data/raw/`, `data/normalized/`, `data/features/`)：按 `symbol=601899.SH/timeframe=1m/year=YYYY/month=MM` 分区存储原始与标准化分钟 K 线。
3. **防未来函数架构**：
   - 在任意 1 分钟决策时刻 `T`，5/15/30/60 分钟重采样使用右闭合右标签（`closed='right', label='right'`）并通过 `merge_asof(..., direction='backward')` 对齐，确保未收盘的高周期 K 线绝不泄漏。
   - 外部宏观特征按 `max(published_at, fetched_at) <= T` 进行时点过滤。
   - 回测引擎在 `bar[t]` 收盘产生信号后，挂单严格在 `bar[t+1]` 及后续 K 线撮合，禁止同一根 K 线收盘既产信号又按该收盘价成交。
