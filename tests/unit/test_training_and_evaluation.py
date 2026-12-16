"""
tests/unit/test_training_and_evaluation.py

Unit tests for AEGIS AI evaluation metrics, masked losses, TrainingConfig,
and reproducible AMP training pipeline (FloodSegmentationTrainer).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from ai.datasets import NormalizationStats
from ai.evaluation import StreamingSegmentationEvaluator
from ai.models import UNet
from ai.training import (
    FloodSegmentationTrainer,
    MaskedBCEDiceLoss,
    TrainingConfig,
    load_checkpoint,
)


class _SyntheticBatchDataset(Dataset[dict[str, Any]]):
    """Minimal synthetic dataset emitting tensors matching Sen1Floods11SARDataset schema."""

    def __init__(self, num_items: int = 3, include_all_ignored: bool = False) -> None:
        self.num_items = num_items
        self.include_all_ignored = include_all_ignored
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.num_items

    def __getitem__(self, idx: int) -> dict[str, Any]:
        g = torch.Generator().manual_seed(100 + idx)
        image = torch.randn((2, 64, 64), generator=g, dtype=torch.float32)
        if self.include_all_ignored and idx == (self.num_items - 1):
            label = torch.full((64, 64), -1, dtype=torch.int64)
        else:
            label = torch.zeros((64, 64), dtype=torch.int64)
            label[:16, :] = -1
            label[40:, :] = 1
        return {
            "image": image,
            "label": label,
            "valid_s1_mask": label != -1,
            "chip_id": f"Bolivia_{idx}",
            "event": "Bolivia",
        }


def test_streaming_evaluator_metrics_and_jrc_breakdown():
    evaluator = StreamingSegmentationEvaluator(threshold=0.5, ignore_index=-1)
    # Construct 2x2x2 grid:
    # row 0: [TP, FP]
    # row 1: [FN, TN]
    # second batch element: all ignored (-1)
    preds = torch.tensor(
        [
            [[2.0, 2.0], [-2.0, -2.0]],
            [[10.0, -10.0], [10.0, -10.0]],
        ],
        dtype=torch.float32,
    )
    target = torch.tensor(
        [
            [[1, 0], [1, 0]],
            [[-1, -1], [-1, -1]],
        ],
        dtype=torch.int64,
    )
    jrc = torch.tensor(
        [
            [[1, 0], [0, 0]],
            [[0, 0], [0, 0]],
        ],
        dtype=torch.uint8,
    )

    evaluator.update(preds, target, jrc_mask=jrc, is_logits=True)
    m = evaluator.compute()

    assert m.tp == 1
    assert m.fp == 1
    assert m.fn == 1
    assert m.tn == 1
    assert m.valid_pixels == 4
    assert m.ignored_pixels == 4
    assert m.water_iou == pytest.approx(1.0 / 3.0)
    assert m.nonwater_iou == pytest.approx(1.0 / 3.0)
    assert m.miou == pytest.approx(1.0 / 3.0)
    assert m.f1 == pytest.approx(0.5)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
    assert m.accuracy == pytest.approx(0.5)
    assert m.perm_water_pixels == 1
    assert m.perm_water_recall == pytest.approx(1.0)
    assert m.temp_flood_water_pixels == 1
    assert m.temp_flood_recall == pytest.approx(0.0)


def test_streaming_evaluator_empty_or_invalid_target():
    evaluator = StreamingSegmentationEvaluator()
    evaluator.update(torch.zeros((1, 4, 4)), torch.full((1, 4, 4), -1, dtype=torch.int64))
    m = evaluator.compute()
    assert m.valid_pixels == 0
    assert m.ignored_pixels == 16
    assert m.miou == 0.0

    with pytest.raises(ValueError, match="unexpected labels"):
        evaluator.update(torch.zeros((1, 4, 4)), torch.full((1, 4, 4), 2, dtype=torch.int64))


def test_masked_bce_dice_loss_ignores_nodata_and_all_ignored_batch():
    criterion = MaskedBCEDiceLoss(bce_weight=0.5, dice_weight=0.5, pos_weight=2.0)

    logits_a = torch.tensor([[[2.0, -2.0], [50.0, -50.0]]], requires_grad=True)
    logits_b = torch.tensor([[[2.0, -2.0], [-50.0, 50.0]]], requires_grad=True)
    target = torch.tensor([[[1, 0], [-1, -1]]], dtype=torch.int64)

    loss_a = criterion(logits_a, target)
    loss_b = criterion(logits_b, target)
    # Changing logits on -1 pixels must not affect the loss value
    assert torch.isclose(loss_a, loss_b)

    # All-ignored batch must return finite 0 loss and allow backward() without NaNs
    logits_all_ign = torch.randn((1, 1, 8, 8), requires_grad=True)
    target_all_ign = torch.full((1, 8, 8), -1, dtype=torch.int64)
    loss_ign = criterion(logits_all_ign, target_all_ign)
    assert float(loss_ign.item()) == 0.0
    loss_ign.backward()
    assert logits_all_ign.grad is not None
    assert torch.all(logits_all_ign.grad == 0.0)


def test_training_config_yaml_roundtrip_and_validation(tmp_path):
    cfg = TrainingConfig(run_id="exp_test_001", arch="unet", epochs=5, tile_size=256)
    yaml_path = tmp_path / "config.yaml"
    cfg.save_yaml(yaml_path)
    loaded = TrainingConfig.load_yaml(yaml_path)
    assert loaded == cfg

    with pytest.raises(ValueError):
        TrainingConfig(run_id="bad_workers", num_workers=4)

    with pytest.raises(ValueError):
        TrainingConfig(run_id="bad_tile", tile_size=1024)


def test_trainer_end_to_end_cpu_or_cuda_amp_and_checkpoint_protection(tmp_path):
    train_ds = _SyntheticBatchDataset(num_items=3, include_all_ignored=True)
    val_ds = _SyntheticBatchDataset(num_items=2, include_all_ignored=False)

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    cfg = TrainingConfig(
        run_id="run_unit_001",
        arch="unet",
        base_channels=8,
        epochs=2,
        batch_size=1,
        grad_accum_steps=2,
        num_workers=0,
        tile_size=None,
        use_amp=torch.cuda.is_available(),
    )
    norm_stats = NormalizationStats(
        vv_mean=-10.5,
        vv_std=4.1,
        vh_mean=-17.3,
        vh_std=4.8,
        valid_pixel_count=1000,
        source_split="train",
    )

    ckpts_root = tmp_path / "checkpoints"
    exps_root = tmp_path / "experiments"
    model = UNet(in_channels=2, num_classes=1, base_channels=8)

    trainer = FloodSegmentationTrainer(
        config=cfg,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoints_root=ckpts_root,
        experiments_root=exps_root,
        norm_stats=norm_stats,
    )
    history = trainer.fit()

    assert len(history) == 2
    assert all(torch.isfinite(torch.tensor(h.train_loss)) for h in history)
    assert history[0].is_best is True

    exp_dir = exps_root / "run_unit_001"
    ckpt_dir = ckpts_root / "run_unit_001"
    assert (exp_dir / "config.yaml").exists()
    assert (exp_dir / "norm_stats.json").exists()
    assert (exp_dir / "metrics.jsonl").exists()
    assert (exp_dir / "metrics.csv").exists()
    assert (ckpt_dir / "best_model.pt").exists()
    assert (ckpt_dir / "last_model.pt").exists()

    jsonl_lines = (exp_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(jsonl_lines) == 2
    assert json.loads(jsonl_lines[0])["epoch"] == 1

    # Verify Rule 9 protection blocks accidental overwrite of non-empty run dirs
    with pytest.raises(FileExistsError, match="Rule 9 protection"):
        FloodSegmentationTrainer(
            config=cfg,
            model=UNet(in_channels=2, num_classes=1, base_channels=8),
            train_loader=train_loader,
            val_loader=val_loader,
            checkpoints_root=ckpts_root,
            experiments_root=exps_root,
        )

    # Verify load_checkpoint restores exact model parameters
    restored_model = UNet(in_channels=2, num_classes=1, base_channels=8)
    payload = load_checkpoint(ckpt_dir / "last_model.pt", restored_model, map_location="cpu")
    assert payload["epoch"] == 2
    for p_orig, p_restored in zip(
        model.cpu().state_dict().values(), restored_model.state_dict().values(), strict=True
    ):
        assert torch.equal(p_orig, p_restored)
