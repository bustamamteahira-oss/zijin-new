"""Configuration and environment diagnostic module for Zijin 601899.SH Local AI T-Trading Platform."""
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = Path(os.environ.get("ZIJIN_DATA_DIR", str(PROJECT_ROOT / "data")))
DB_PATH = Path(os.environ.get("ZIJIN_DB_PATH", str(DATA_DIR / "zijin_platform.sqlite3")))


def load_yaml_config(filename: str) -> Dict[str, Any]:
    path = CONFIG_DIR / filename
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_yaml_config(filename: str, data: Dict[str, Any]) -> None:
    path = CONFIG_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


class AppSettings:
    """Centralized configuration loader enforcing local-only 127.0.0.1 constraints."""

    def __init__(self) -> None:
        self.reload()

    def reload(self) -> None:
        self.app_cfg = load_yaml_config("app.yaml")
        self.fees_cfg = load_yaml_config("fees.yaml")
        self.risk_cfg = load_yaml_config("risk.yaml")
        self.providers_cfg = load_yaml_config("providers.yaml")

    @property
    def host(self) -> str:
        configured = os.environ.get(
            "ZIJIN_HOST",
            self.app_cfg.get("deployment", {}).get("host", "127.0.0.1"),
        )
        # Hard guard: never default to 0.0.0.0
        if configured == "0.0.0.0":
            raise ValueError("安全策略禁止绑定 0.0.0.0，必须使用 127.0.0.1 本地地址。")
        return configured

    @property
    def port(self) -> int:
        return int(
            os.environ.get(
                "ZIJIN_PORT",
                self.app_cfg.get("deployment", {}).get("port", 8199),
            )
        )


def check_disk_and_environment(data_dir: Path = DATA_DIR) -> Dict[str, Any]:
    """Inspect OS, CPU architecture, Python, disk space, and installed packages honestly."""
    data_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(data_dir)
    total_gb = round(usage.total / (1024**3), 2)
    used_gb = round(usage.used / (1024**3), 2)
    free_gb = round(usage.free / (1024**3), 2)

    # Calculate project data directory size
    proj_bytes = 0
    for root, _, files in os.walk(data_dir):
        for fname in files:
            fp = Path(root) / fname
            if fp.exists():
                proj_bytes += fp.stat().st_size
    proj_data_gb = round(proj_bytes / (1024**3), 4)

    settings = AppSettings()
    budget_gb = float(
        settings.app_cfg.get("resources", {}).get("project_data_budget_gb", 30.0)
    )
    min_free_gb = float(
        settings.app_cfg.get("resources", {}).get("min_free_disk_alert_gb", 5.0)
    )

    deps = {}
    for mod in ["fastapi", "uvicorn", "pydantic", "yaml", "numpy", "pandas", "scipy", "pyarrow", "duckdb", "torch", "sklearn"]:
        try:
            m = __import__(mod)
            deps[mod] = {"available": True, "version": getattr(m, "__version__", "installed")}
        except Exception:
            deps[mod] = {"available": False, "version": None}

    disk_low = (free_gb < min_free_gb) or (proj_data_gb >= budget_gb)
    return {
        "os_system": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "architecture": platform.machine(),
        "python_version": sys.version.split()[0],
        "cpu_count": os.cpu_count() or 4,
        "gpu_acceleration": "CPU_ONLY (Intel Iris Plus / x86_64 禁用 CUDA/MPS 假加速)",
        "disk_total_gb": total_gb,
        "disk_used_gb": used_gb,
        "disk_free_gb": free_gb,
        "project_data_gb": proj_data_gb,
        "project_budget_gb": budget_gb,
        "min_free_alert_gb": min_free_gb,
        "disk_alert_triggered": disk_low,
        "dependencies": deps,
        "host_binding": settings.host,
        "broker_api_connected": False,
        "cloud_upload_enabled": False,
    }


def assert_disk_space_safe(data_dir: Path = DATA_DIR, simulated_free_gb: float = None, simulated_proj_gb: float = None) -> None:
    """Block large training/download tasks when disk space is below safety threshold or exceeds 30GB budget."""
    status = check_disk_and_environment(data_dir)
    free_gb = simulated_free_gb if simulated_free_gb is not None else status["disk_free_gb"]
    proj_gb = simulated_proj_gb if simulated_proj_gb is not None else status["project_data_gb"]
    if free_gb < status["min_free_alert_gb"]:
        raise RuntimeError(
            f"磁盘可用空间不足（当前可用 {free_gb:.2f}GB < 告警阈值 {status['min_free_alert_gb']:.2f}GB），已停止新大规模训练/下载任务。"
        )
    if proj_gb >= status["project_budget_gb"]:
        raise RuntimeError(
            f"项目数据目录已达预算上限（当前 {proj_gb:.2f}GB >= 预算 {status['project_budget_gb']:.2f}GB），已停止新大规模训练/下载任务。"
        )
