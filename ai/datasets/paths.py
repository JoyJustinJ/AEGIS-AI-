"""
ai/datasets/paths.py

Platform-aware path resolution and security containment utilities for AEGIS AI datasets.
Supports Windows native execution (C:\\AEGIS-DATA) and WSL2 Linux (/mnt/c/AEGIS-DATA)
while reading optional overrides from environment variables.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path


def get_default_data_root() -> Path:
    """Return the platform-aware default external AEGIS-DATA root directory."""
    env_root = os.environ.get("DATA_ROOT")
    if env_root:
        return Path(env_root)
    if platform.system() == "Linux":
        return Path("/mnt/c/AEGIS-DATA")
    return Path(r"C:\AEGIS-DATA")


@dataclass(frozen=True)
class DataPaths:
    """Resolved storage layout matching ADR-0001 external SSD separation."""

    data_root: Path
    raw_dir: Path
    processed_dir: Path
    splits_dir: Path
    checkpoints_dir: Path
    experiments_dir: Path

    @classmethod
    def from_env(cls, data_root: Path | None = None) -> DataPaths:
        """Construct DataPaths from explicit root or environment overrides."""
        root = (data_root or get_default_data_root()).resolve()

        def _resolve_sub(env_var: str, default_sub: str) -> Path:
            val = os.environ.get(env_var)
            return Path(val).resolve() if val else (root / default_sub).resolve()

        return cls(
            data_root=root,
            raw_dir=_resolve_sub("DATA_RAW_DIR", "raw"),
            processed_dir=_resolve_sub("DATA_PROCESSED_DIR", "processed"),
            splits_dir=_resolve_sub("DATA_SPLITS_DIR", "splits"),
            checkpoints_dir=_resolve_sub("CHECKPOINT_DIR", "checkpoints"),
            experiments_dir=_resolve_sub("EXPERIMENT_OUTPUT_DIR", "experiments"),
        )

    @property
    def sen1floods11_raw_dir(self) -> Path:
        """Return path to raw Sen1Floods11 v1.1 root directory."""
        env_raw = os.environ.get("AEGIS_DATA_RAW")
        if env_raw:
            return Path(env_raw).resolve()
        return (self.raw_dir / "sen1floods11").resolve()


def ensure_contained(path: Path, parent_root: Path) -> Path:
    """Verify resolved path resides strictly within resolved parent_root."""
    resolved_parent = parent_root.resolve()
    resolved_path = path.resolve()
    try:
        resolved_path.relative_to(resolved_parent)
    except ValueError as err:
        raise ValueError(
            f"Path containment violation: {resolved_path} escapes {resolved_parent}"
        ) from err
    return resolved_path
