"""
apps/backend/storage.py

Thread-safe atomic JSON spatial store for inference runs and flood incidents
matching the PostGIS schema defined in infrastructure/init.sql.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any


class LocalSpatialStore:
    """Atomic JSON persistence for inference run records and emergency incidents."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = store_dir.resolve()
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.runs_path = self.store_dir / "runs.json"
        self.incidents_path = self.store_dir / "incidents.json"
        self._lock = threading.Lock()

    def _read_list(self, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, list):
            return []
        return [dict(item) for item in raw]

    def _write_list(self, path: Path, items: list[dict[str, Any]]) -> None:
        tmp_path = path.with_suffix(".tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(items, f, indent=2, allow_nan=False)
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def save_run(self, run_dict: dict[str, Any]) -> None:
        with self._lock:
            items = self._read_list(self.runs_path)
            items = [it for it in items if it.get("run_id") != run_dict.get("run_id")]
            items.insert(0, run_dict)
            self._write_list(self.runs_path, items)

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_list(self.runs_path)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            for item in self._read_list(self.runs_path):
                if item.get("run_id") == run_id:
                    return item
        return None

    def save_incident(self, incident_dict: dict[str, Any]) -> None:
        with self._lock:
            items = self._read_list(self.incidents_path)
            items = [
                it for it in items if it.get("incident_id") != incident_dict.get("incident_id")
            ]
            items.insert(0, incident_dict)
            self._write_list(self.incidents_path, items)

    def list_incidents(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._read_list(self.incidents_path)

    def delete_incident(self, incident_id: str) -> bool:
        with self._lock:
            items = self._read_list(self.incidents_path)
            filtered = [it for it in items if it.get("incident_id") != incident_id]
            if len(filtered) == len(items):
                return False
            self._write_list(self.incidents_path, filtered)
            return True
