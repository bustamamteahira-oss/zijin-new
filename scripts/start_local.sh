#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

HOST="${ZIJIN_HOST:-127.0.0.1}"
PORT="${ZIJIN_PORT:-8199}"

if [[ "${HOST}" == "0.0.0.0" ]]; then
  echo "[SECURITY ERROR] 严禁绑定 0.0.0.0，强制要求仅绑定本机 127.0.0.1" >&2
  exit 1
fi

PID_FILE="${PROJECT_ROOT}/logs/server.pid"
LOG_FILE="${PROJECT_ROOT}/logs/server.log"

echo "正在启动 紫金矿业（601899.SH）本地 AI 做T监控与量化研究平台..."
echo "绑定地址: http://${HOST}:${PORT} (仅限本机访问)"
nohup python3 -m uvicorn backend.app.main:app --host "${HOST}" --port "${PORT}" > "${LOG_FILE}" 2>&1 &
echo $! > "${PID_FILE}"
echo "服务已启动，PID=$(cat "${PID_FILE}")，日志文件: ${LOG_FILE}"
