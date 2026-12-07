#!/usr/bin/env bash
set -euo pipefail
HOST="${ZIJIN_HOST:-127.0.0.1}"
PORT="${ZIJIN_PORT:-8199}"
python3 - << EOF
import urllib.request, json
url = "http://${HOST}:${PORT}/api/health"
with urllib.request.urlopen(url, timeout=5) as resp:
    data = json.loads(resp.read().decode("utf-8"))
    print("健康检查通过:", json.dumps(data, ensure_ascii=False, indent=2))
EOF
