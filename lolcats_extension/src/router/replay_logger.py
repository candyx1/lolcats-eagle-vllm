from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any


class ReplayLogger:
    def __init__(self, save_path: str):
        self.save_path = Path(save_path)
        self.records = []

    def log(self, record: Dict[str, Any]) -> None:
        self.records.append(record)

    def flush(self) -> None:
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        with self.save_path.open("w", encoding="utf-8") as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2)