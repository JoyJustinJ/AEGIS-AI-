"""
apps/backend/config.py

Environment-driven backend settings (AGENTS.md Rule 8 & ADR-0001).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ai.datasets.paths import DataPaths


@dataclass(frozen=True)
class BackendSettings:
    """Resolved backend paths, model checkpoint path, and CORS configuration."""

    paths: DataPaths
    checkpoint_path: Path | None
    database_url: str | None
    cors_origins: tuple[str, ...]
    api_store_dir: Path

    @classmethod
    def from_env(cls, data_root: Path | None = None) -> BackendSettings:
        """Build settings from environment variables or DataPaths defaults."""
        paths = DataPaths.from_env(data_root)
        env_ckpt = os.environ.get("AEGIS_CHECKPOINT_PATH")
        ckpt_path: Path | None = None
        if env_ckpt:
            ckpt_path = Path(env_ckpt).resolve()
        else:
            default_ckpt = paths.checkpoints_dir / "baseline_attunet_e15_s42" / "best_model.pt"
            if default_ckpt.exists():
                ckpt_path = default_ckpt.resolve()
            elif paths.checkpoints_dir.exists():
                candidates = sorted(paths.checkpoints_dir.glob("*/best_model.pt"))
                if candidates:
                    ckpt_path = candidates[-1].resolve()

        origins_raw = os.environ.get(
            "AEGIS_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
        )
        cors_origins = tuple(o.strip() for o in origins_raw.split(",") if o.strip())

        api_store_dir = (paths.experiments_dir / "api_store").resolve()
        return cls(
            paths=paths,
            checkpoint_path=ckpt_path,
            database_url=os.environ.get("DATABASE_URL"),
            cors_origins=cors_origins,
            api_store_dir=api_store_dir,
        )
