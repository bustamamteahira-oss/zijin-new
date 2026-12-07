# 本地运维、备份恢复与故障排查手册

## 1. 服务启停与日志查看
- 启动：`./scripts/start_local.sh`（默认绑定 `127.0.0.1:8199`）
- 停止：`./scripts/stop_local.sh`
- 健康检查：`./scripts/healthcheck.sh`
- 日志路径：`logs/server.log`

## 2. 本地数据备份与恢复
- 在 Web 控制台首页点击“一键本地备份账本”或调用 `POST /api/backup/create`，系统会将 SQLite 账本与 `config/*.yaml` 完整备份至 `data/backups/backup_YYYYMMDD_HHMMSS/`。

## 3. 常见故障与限制说明
- **Mac 休眠/合盖/断网**：本机服务在系统休眠或断网期间无法轮询行情或发送浏览器通知；唤醒恢复后，系统会自动检测时间戳陈旧并在获取最新有效行情前保持 `WAIT / NO_TRADE` 保护状态。
- **磁盘空间告警**：当可用磁盘低于 `5.0 GB` 或项目数据目录达到 `30.0 GB` 预算上限时，系统自动阻断新的大规模参数搜索或数据导入任务。
