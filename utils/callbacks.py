import shutil
from pathlib import Path

from lightning.pytorch.callbacks import Callback


BACKUP_DIRS = ["configs", "model", "extension", "scripts", "utils"]
IGNORE_PATTERNS = ["logs", "output", "results", "__pycache__"]


class ScriptBackupCallback(Callback):
    def __init__(self, source_dir="."):
        super().__init__()
        self.source_dir = Path(source_dir).resolve()

    def _is_ignored(self, path):
        parts = Path(path).relative_to(self.source_dir).parts
        return any(pattern in parts for pattern in IGNORE_PATTERNS)

    def _backup_file(self, src_path, backup_root):
        dst_path = backup_root / Path(src_path).relative_to(self.source_dir)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)

    def on_train_start(self, trainer, pl_module):
        backup_root = Path(trainer.log_dir) / "backup"

        for src_path in self.source_dir.iterdir():
            if src_path.suffix == ".py" and src_path.is_file():
                self._backup_file(src_path, backup_root)

        for folder in BACKUP_DIRS:
            folder_path = self.source_dir / folder
            if not folder_path.is_dir():
                continue
            for src_path in folder_path.rglob("*"):
                if src_path.is_file() and not self._is_ignored(src_path):
                    self._backup_file(src_path, backup_root)
