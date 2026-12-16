"""
ai/training/config.py

Versioned, schema-validated training configuration (Pydantic v2 + YAML persistence)
tailored to AEGIS AI's 6 GB VRAM / 16 GB host RAM workstation constraints.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator


class TrainingConfig(BaseModel):
    """Typed training configuration persisted alongside every experiment run."""

    run_id: str = Field(..., min_length=1)
    arch: Literal["unet", "attention_unet"] = "attention_unet"
    base_channels: int = Field(default=32, gt=0)
    bilinear: bool = False
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)

    seed: int = 42
    deterministic: bool = False

    epochs: int = Field(default=20, gt=0)
    batch_size: int = Field(default=2, gt=0)
    grad_accum_steps: int = Field(default=4, gt=0)
    num_workers: int = Field(default=2, ge=0, le=2)
    tile_size: int | None = Field(default=256)

    learning_rate: float = Field(default=3e-4, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    bce_weight: float = Field(default=0.5, ge=0.0)
    dice_weight: float = Field(default=0.5, ge=0.0)
    pos_weight: float | None = Field(default=3.0, gt=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)

    use_amp: bool = True
    checkpoint_metric: Literal["water_iou", "miou", "f1"] = "water_iou"

    val_events: tuple[str, ...] = ("Spain", "Sri-Lanka")
    test_events: tuple[str, ...] = ("Bolivia",)

    @field_validator("tile_size")
    @classmethod
    def _validate_tile_size(cls, v: int | None) -> int | None:
        if v is not None and (v <= 0 or v > 512):
            raise ValueError(f"tile_size must be None or within (0, 512], got {v}")
        return v

    def save_yaml(self, output_path: Path) -> Path:
        """Atomically persist configuration to YAML."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(".tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(self.model_dump(mode="json"), f, sort_keys=False)
            os.replace(tmp_path, output_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return output_path

    @classmethod
    def load_yaml(cls, input_path: Path) -> TrainingConfig:
        """Load and validate TrainingConfig from YAML."""
        with open(input_path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls.model_validate(raw)
