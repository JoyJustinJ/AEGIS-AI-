"""
ai/training/trainer.py

Reproducible AMP training and validation loop for Sen1Floods11 flood segmentation.
Enforces:
- AGENTS.md Rule 3: Seed fixation + persisted config and norm_stats provenance
- AGENTS.md Rule 9: Protected versioned run directories (no silent overwrite)
- AGENTS.md Section 1: Gradient accumulation, AMP FP16, explicit CUDA cache cleanup
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ai.datasets.splits import NormalizationStats
from ai.evaluation.metrics import SegmentationMetrics, StreamingSegmentationEvaluator
from ai.training.config import TrainingConfig
from ai.training.losses import MaskedBCEDiceLoss


def set_global_seed(seed: int, deterministic: bool = False) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch/CUDA (AGENTS.md Rule 3)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class EpochResult:
    """Logged scalar summary for a single training + validation epoch."""

    epoch: int
    train_loss: float
    val_loss: float
    val_water_iou: float
    val_nonwater_iou: float
    val_miou: float
    val_f1: float
    val_precision: float
    val_recall: float
    val_accuracy: float
    learning_rate: float
    is_best: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert epoch summary to plain dictionary."""
        return asdict(self)


def load_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load model (and optional optimizer) state cleanly from a checkpoint artifact."""
    payload: dict[str, Any] = torch.load(
        checkpoint_path, map_location=map_location, weights_only=False
    )
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload


class FloodSegmentationTrainer:
    """
    Managed training orchestrator with AMP, gradient accumulation, streaming evaluation,
    atomic checkpointing, and structured JSONL/CSV experiment logging.
    """

    def __init__(
        self,
        config: TrainingConfig,
        model: nn.Module,
        train_loader: DataLoader[dict[str, Any]],
        val_loader: DataLoader[dict[str, Any]],
        checkpoints_root: Path,
        experiments_root: Path,
        norm_stats: NormalizationStats | None = None,
        device: torch.device | None = None,
        allow_overwrite: bool = False,
    ) -> None:
        self.config = config
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.norm_stats = norm_stats

        self.checkpoint_dir = (checkpoints_root / config.run_id).resolve()
        self.experiment_dir = (experiments_root / config.run_id).resolve()

        if not allow_overwrite:
            for d in (self.checkpoint_dir, self.experiment_dir):
                if d.exists() and any(d.iterdir()):
                    raise FileExistsError(
                        f"Run directory already exists and is non-empty (Rule 9 protection): {d}"
                    )

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_dir.mkdir(parents=True, exist_ok=True)

        self.criterion = MaskedBCEDiceLoss(
            bce_weight=config.bce_weight,
            dice_weight=config.dice_weight,
            pos_weight=config.pos_weight,
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.epochs, eta_min=1e-6
        )

        self.amp_enabled = config.use_amp and self.device.type == "cuda"
        self.scaler: torch.amp.GradScaler | None = (
            torch.amp.GradScaler("cuda", enabled=True) if self.amp_enabled else None
        )

        self.best_score = -1.0
        self.history: list[EpochResult] = []

    def _save_run_provenance(self) -> None:
        """Persist TrainingConfig and NormalizationStats cleanly before epoch 1."""
        self.config.save_yaml(self.experiment_dir / "config.yaml")
        if self.norm_stats is not None:
            norm_path = self.experiment_dir / "norm_stats.json"
            tmp_norm = norm_path.with_suffix(".tmp")
            try:
                with open(tmp_norm, "w", encoding="utf-8") as f:
                    json.dump(self.norm_stats.to_dict(), f, indent=2, allow_nan=False)
                os.replace(tmp_norm, norm_path)
            except Exception:
                if tmp_norm.exists():
                    tmp_norm.unlink(missing_ok=True)
                raise

    def _step_optimizer(self) -> None:
        """Unscale gradients, clip norm, and step optimizer + AMP scaler."""
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=self.config.max_grad_norm
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=self.config.max_grad_norm
            )
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def _train_one_epoch(self, epoch: int) -> float:
        """Execute one epoch with gradient accumulation and optional FP16 AMP."""
        self.model.train()
        ds = getattr(self.train_loader, "dataset", None)
        if ds is not None and hasattr(ds, "set_epoch"):
            ds.set_epoch(epoch)

        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        num_batches = 0
        accum = self.config.grad_accum_steps

        for step_idx, batch in enumerate(self.train_loader, start=1):
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["label"].to(self.device, non_blocking=True)

            with torch.amp.autocast(self.device.type, enabled=self.amp_enabled):
                logits = self.model(images)
                loss = self.criterion(logits, targets)

            scaled_loss = loss / accum
            if self.scaler is not None:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            total_loss += float(loss.detach().item())
            num_batches += 1

            if step_idx % accum == 0:
                self._step_optimizer()

        if num_batches % accum != 0:
            self._step_optimizer()

        return total_loss / num_batches if num_batches > 0 else 0.0

    @torch.no_grad()
    def evaluate(
        self, loader: DataLoader[dict[str, Any]], include_jrc: bool = False
    ) -> tuple[float, SegmentationMetrics]:
        """Run memory-safe evaluation over a DataLoader and return loss + metrics."""
        self.model.eval()
        evaluator = StreamingSegmentationEvaluator(threshold=0.5, ignore_index=-1)
        total_loss = 0.0
        num_batches = 0

        for batch in loader:
            images = batch["image"].to(self.device, non_blocking=True)
            targets = batch["label"].to(self.device, non_blocking=True)
            jrc = batch["jrc"].to(self.device, non_blocking=True) if (
                include_jrc and "jrc" in batch
            ) else None

            with torch.amp.autocast(self.device.type, enabled=self.amp_enabled):
                logits = self.model(images)
                loss = self.criterion(logits, targets)

            evaluator.update(logits, targets, jrc_mask=jrc, is_logits=True)
            total_loss += float(loss.detach().item())
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return avg_loss, evaluator.compute()

    def _save_checkpoint(self, filename: str, epoch: int, score: float) -> Path:
        """Atomically save model/optimizer checkpoint."""
        ckpt_path = self.checkpoint_dir / filename
        tmp_path = ckpt_path.with_suffix(".tmp")
        payload: dict[str, Any] = {
            "epoch": epoch,
            "score": score,
            "checkpoint_metric": self.config.checkpoint_metric,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config.model_dump(mode="json"),
            "norm_stats": self.norm_stats.to_dict() if self.norm_stats is not None else None,
            "saved_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        }
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, ckpt_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return ckpt_path

    def _append_epoch_logs(self, res: EpochResult) -> None:
        """Append epoch telemetry to metrics.jsonl and atomically update metrics.csv."""
        jsonl_path = self.experiment_dir / "metrics.jsonl"
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(res.to_dict(), allow_nan=False) + "\n")

        csv_path = self.experiment_dir / "metrics.csv"
        tmp_csv = csv_path.with_suffix(".tmp")
        rows = [r.to_dict() for r in self.history]
        try:
            with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            os.replace(tmp_csv, csv_path)
        except Exception:
            if tmp_csv.exists():
                tmp_csv.unlink(missing_ok=True)
            raise

    def fit(self) -> list[EpochResult]:
        """Execute full training run across configured epochs."""
        set_global_seed(self.config.seed, deterministic=self.config.deterministic)
        self._save_run_provenance()

        for epoch in range(1, self.config.epochs + 1):
            train_loss = self._train_one_epoch(epoch)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            val_loss, val_metrics = self.evaluate(self.val_loader)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            current_lr = float(self.optimizer.param_groups[0]["lr"])
            self.scheduler.step()

            metric_score = float(getattr(val_metrics, self.config.checkpoint_metric))
            is_best = metric_score > self.best_score
            if is_best:
                self.best_score = metric_score
                self._save_checkpoint("best_model.pt", epoch=epoch, score=metric_score)

            self._save_checkpoint("last_model.pt", epoch=epoch, score=metric_score)

            res = EpochResult(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                val_water_iou=val_metrics.water_iou,
                val_nonwater_iou=val_metrics.nonwater_iou,
                val_miou=val_metrics.miou,
                val_f1=val_metrics.f1,
                val_precision=val_metrics.precision,
                val_recall=val_metrics.recall,
                val_accuracy=val_metrics.accuracy,
                learning_rate=current_lr,
                is_best=is_best,
            )
            self.history.append(res)
            self._append_epoch_logs(res)
            print(
                f"[Epoch {epoch}/{self.config.epochs}] "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"water_iou={val_metrics.water_iou:.4f} miou={val_metrics.miou:.4f} "
                f"f1={val_metrics.f1:.4f} best={is_best}",
                flush=True,
            )

        return list(self.history)
