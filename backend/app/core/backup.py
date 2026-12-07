"""Local SQLite & Configuration Backup and Restore utility."""
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict
from backend.app.core.config import DATA_DIR, DB_PATH, CONFIG_DIR


class LocalBackupManager:
    """Provides local-only backup and restore of the SQLite ledger and YAML configs."""

    def __init__(self, backup_root: Path = None) -> None:
        self.backup_root = Path(backup_root) if backup_root else (DATA_DIR / "backups")
        self.backup_root.mkdir(parents=True, exist_ok=True)

    def create_backup(self, tag: str = "manual") -> Dict[str, str]:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest_dir = self.backup_root / f"backup_{ts}_{tag}"
        dest_dir.mkdir(parents=True, exist_ok=True)

        if DB_PATH.exists():
            shutil.copy2(DB_PATH, dest_dir / DB_PATH.name)
        cfg_dest = dest_dir / "config"
        cfg_dest.mkdir(parents=True, exist_ok=True)
        for f in CONFIG_DIR.glob("*.yaml"):
            shutil.copy2(f, cfg_dest / f.name)

        return {
            "backup_dir": str(dest_dir),
            "timestamp": ts,
            "db_backed_up": str(DB_PATH.exists()),
        }

    def restore_backup(self, backup_dir: Path) -> Dict[str, str]:
        bdir = Path(backup_dir)
        if not bdir.exists():
            raise FileNotFoundError(f"未找到本地备份目录: {bdir}")
        src_db = bdir / DB_PATH.name
        if src_db.exists():
            shutil.copy2(src_db, DB_PATH)
        src_cfg = bdir / "config"
        if src_cfg.exists():
            for f in src_cfg.glob("*.yaml"):
                shutil.copy2(f, CONFIG_DIR / f.name)
        return {"restored_from": str(bdir), "status": "SUCCESS"}
