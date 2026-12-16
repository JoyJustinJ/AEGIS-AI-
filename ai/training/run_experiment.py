"""
ai/training/run_experiment.py

Reproducible CLI experiment runner integrating Sen1Floods11 partitioning,
training-split-only normalization, AMP segmentation training, and held-out
event evaluation (AGENTS.md Rules 1, 3, 4, 9).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from ai.datasets import (
    DataPaths,
    Sen1Floods11SARDataset,
    build_event_isolated_splits,
    compute_split_sar_stats,
    create_dataloader,
    load_official_splits,
    save_split_manifest,
)
from ai.models import build_segmentation_model
from ai.training import FloodSegmentationTrainer, TrainingConfig, load_checkpoint


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for AEGIS AI segmentation experiments."""
    parser = argparse.ArgumentParser(
        description="Run reproducible Sen1Floods11 SAR flood segmentation experiment."
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Unique experiment run identifier (defaults to UTC timestamp + arch).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        choices=("unet", "attention_unet"),
        default="attention_unet",
    )
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument(
        "--val-events",
        nargs="+",
        default=["Spain", "Sri-Lanka"],
        help="Flood events held out for validation under event_isolated strategy.",
    )
    parser.add_argument(
        "--test-events",
        nargs="+",
        default=["Bolivia"],
        help="Flood events held out for final test under event_isolated strategy.",
    )
    parser.add_argument(
        "--use-official-splits",
        action="store_true",
        help="Use official random 252/89/90 + Bolivia CSVs instead of event_isolated.",
    )
    parser.add_argument(
        "--no-eval-test-holdout",
        action="store_true",
        help="Skip final best_model.pt evaluation on held-out test split.",
    )
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help="Allow reusing an existing non-empty run_id directory.",
    )
    return parser


def run_experiment(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Execute end-to-end training and held-out evaluation from CLI arguments."""
    args = build_arg_parser().parse_args(argv)
    run_id = args.run_id or (
        f"{datetime.datetime.now(datetime.UTC).strftime('%Y%m%d_%H%M%S')}_{args.arch}"
    )

    paths = DataPaths.from_env(args.data_root)
    raw_sen1 = paths.sen1floods11_raw_dir

    config = TrainingConfig(
        run_id=run_id,
        arch=args.arch,
        base_channels=args.base_channels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        num_workers=args.num_workers,
        tile_size=args.tile_size,
        learning_rate=args.lr,
        seed=args.seed,
        val_events=tuple(args.val_events),
        test_events=tuple(args.test_events),
    )

    if args.use_official_splits:
        manifest = load_official_splits(raw_sen1)
    else:
        manifest = build_event_isolated_splits(
            raw_sen1, val_events=config.val_events, test_events=config.test_events
        )

    norm_stats = compute_split_sar_stats(manifest.splits["train"], source_split="train")
    manifest = replace(manifest, train_sar_stats=norm_stats)

    train_ds = Sen1Floods11SARDataset(
        manifest.splits["train"],
        mode="train",
        tile_size=config.tile_size,
        norm_stats=norm_stats,
        augment=True,
        seed=config.seed,
    )
    val_ds = Sen1Floods11SARDataset(
        manifest.splits["val"],
        mode="eval",
        tile_size=None,
        norm_stats=norm_stats,
        include_jrc=True,
        seed=config.seed,
    )

    train_loader = create_dataloader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        seed=config.seed,
    )
    val_loader = create_dataloader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=config.num_workers,
        seed=config.seed,
    )

    model = build_segmentation_model(
        arch=config.arch,
        in_channels=2,
        num_classes=1,
        base_channels=config.base_channels,
        bilinear=config.bilinear,
        dropout=config.dropout,
    )

    trainer = FloodSegmentationTrainer(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        checkpoints_root=paths.checkpoints_dir,
        experiments_root=paths.experiments_dir,
        norm_stats=norm_stats,
        allow_overwrite=args.allow_overwrite,
    )

    save_split_manifest(manifest, trainer.experiment_dir / "split_manifest.json")
    history = trainer.fit()

    summary: dict[str, Any] = {
        "run_id": run_id,
        "strategy": manifest.strategy,
        "epochs_completed": len(history),
        "best_val_score": trainer.best_score,
        "checkpoint_dir": str(trainer.checkpoint_dir),
        "experiment_dir": str(trainer.experiment_dir),
    }

    if not args.no_eval_test_holdout:
        best_ckpt = trainer.checkpoint_dir / "best_model.pt"
        load_checkpoint(best_ckpt, trainer.model, map_location=trainer.device)

        eval_targets: dict[str, Any] = {}
        target_splits = (
            ("test", "bolivia_holdout") if args.use_official_splits else ("test",)
        )
        for split_name in target_splits:
            if split_name not in manifest.splits:
                continue
            test_ds = Sen1Floods11SARDataset(
                manifest.splits[split_name],
                mode="eval",
                tile_size=None,
                norm_stats=norm_stats,
                include_jrc=True,
                seed=config.seed,
            )
            test_loader = create_dataloader(
                test_ds,
                batch_size=1,
                shuffle=False,
                num_workers=config.num_workers,
                seed=config.seed,
            )
            test_loss, test_metrics = trainer.evaluate(test_loader, include_jrc=True)
            eval_targets[split_name] = {
                "loss": test_loss,
                "metrics": test_metrics.to_dict(),
            }

        eval_path = trainer.experiment_dir / "test_evaluation.json"
        tmp_eval = eval_path.with_suffix(".tmp")
        try:
            with open(tmp_eval, "w", encoding="utf-8") as f:
                json.dump(eval_targets, f, indent=2, allow_nan=False)
            os.replace(tmp_eval, eval_path)
        except Exception:
            if tmp_eval.exists():
                tmp_eval.unlink(missing_ok=True)
            raise
        summary["test_evaluation"] = eval_targets

    return summary


def main() -> None:
    """CLI entry point."""
    result = run_experiment()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
