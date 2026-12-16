"""
ai/datasets/sen1floods11.py

PyTorch Dataset and DataLoader factory for Sen1Floods11 v1.1 Sentinel-1 SAR chips.
Enforces:
- AGENTS.md Rule 2: Never modifies raw GeoTIFFs; preserves -1/0/1 label semantics safely
  even on Ghana_24858_LabelHand.tif (which carries an upstream GDAL nodata=0.0 tag).
- AGENTS.md Rule 3: Deterministic seeding for cropping, augmentations, and DataLoader workers.
- AGENTS.md Section 1: Windowed rasterio reads (rasterio.windows.Window) and conservative
  worker/batch defaults for 6 GB VRAM / 16 GB RAM workstations.
- NaN safety: Masks non-finite / NoData SAR pixels, zeroes invalid inputs, and maps their
  corresponding target labels to ignore_index (-1) so NaN gradients never occur.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from torch.utils.data import DataLoader, Dataset

from ai.datasets.splits import NormalizationStats, SplitRecord

VALID_LABEL_VALUES = frozenset({-1, 0, 1})
DEFAULT_EPSILON = 1e-6


def seed_worker(worker_id: int) -> None:
    """Deterministically seed Python, NumPy, and PyTorch per DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class Sen1Floods11SARDataset(Dataset[dict[str, Any]]):
    """
    Windowed PyTorch Dataset for 2-band Sentinel-1 SAR (VV, VH) flood segmentation.

    Labels follow Sen1Floods11 semantics:
      -1 : NoData / invalid / masked SAR pixel (ignore_index)
       0 : Non-water
       1 : Water (permanent + flood water)
    """

    def __init__(
        self,
        records: Sequence[SplitRecord],
        mode: Literal["train", "eval"] = "train",
        tile_size: int | None = 256,
        norm_stats: NormalizationStats | None = None,
        augment: bool = False,
        include_jrc: bool = False,
        seed: int = 42,
        epsilon: float = DEFAULT_EPSILON,
    ) -> None:
        if mode not in ("train", "eval"):
            raise ValueError(f"Invalid dataset mode '{mode}'; expected 'train' or 'eval'")
        if tile_size is not None and (tile_size <= 0 or tile_size > 512):
            raise ValueError(f"tile_size must be None or within (0, 512], got {tile_size}")
        if epsilon <= 0.0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")

        self.records: list[SplitRecord] = list(records)
        self.mode = mode
        self.tile_size = tile_size
        self.norm_stats = norm_stats
        self.augment = augment if mode == "train" else False
        self.include_jrc = include_jrc
        self.seed = seed
        self.epoch = 0
        self.epsilon = epsilon

    def set_epoch(self, epoch: int) -> None:
        """Update epoch index for deterministic per-epoch random cropping/augmentation."""
        if epoch < 0:
            raise ValueError(f"epoch cannot be negative, got {epoch}")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def _select_window(
        self, height: int, width: int, rng: np.random.Generator
    ) -> tuple[Window, int, int]:
        """Compute windowed crop bounds cleanly for train (random) vs eval (center)."""
        if self.tile_size is None or (self.tile_size == height and self.tile_size == width):
            return Window(0, 0, width, height), height, width

        if height < self.tile_size or width < self.tile_size:
            raise ValueError(
                f"Chip dimensions ({height}, {width}) smaller than tile_size {self.tile_size}"
            )

        if self.mode == "train":
            max_row = height - self.tile_size
            max_col = width - self.tile_size
            row_off = int(rng.integers(0, max_row + 1)) if max_row > 0 else 0
            col_off = int(rng.integers(0, max_col + 1)) if max_col > 0 else 0
        else:
            row_off = (height - self.tile_size) // 2
            col_off = (width - self.tile_size) // 2

        return (
            Window(col_off, row_off, self.tile_size, self.tile_size),
            self.tile_size,
            self.tile_size,
        )

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        # Deterministic per-(seed, epoch, idx) RNG supports multi-worker determinism
        item_seed = (self.seed * 1_000_003 + self.epoch * 10_007 + idx) % (2**32)
        rng = np.random.default_rng(item_seed)

        with (
            rasterio.open(rec.s1_path) as src_s1,
            rasterio.open(rec.label_path) as src_lbl,
        ):
            if src_s1.height != src_lbl.height or src_s1.width != src_lbl.width:
                raise ValueError(
                    f"Shape mismatch in {rec.chip_id}: "
                    f"S1=({src_s1.height}, {src_s1.width}) vs "
                    f"LBL=({src_lbl.height}, {src_lbl.width})"
                )

            window, _, _ = self._select_window(src_s1.height, src_s1.width, rng)

            s1_arr = src_s1.read([1, 2], window=window).astype(np.float32, copy=False)
            s1_mask_b1 = src_s1.read_masks(1, window=window)
            s1_mask_b2 = src_s1.read_masks(2, window=window)

            # Read semantic labels directly without GDAL mask tag (safe for Ghana_24858 nodata=0.0)
            lbl_arr = src_lbl.read(1, window=window).astype(np.int64, copy=False)

            jrc_arr: np.ndarray | None = None
            if self.include_jrc:
                with rasterio.open(rec.jrc_path) as src_jrc:
                    jrc_arr = src_jrc.read(1, window=window).astype(np.uint8, copy=False)

            # Validate label class invariants
            uniques = set(np.unique(lbl_arr).tolist())
            if not uniques.issubset(VALID_LABEL_VALUES):
                raise ValueError(f"Illegal label values in {rec.chip_id}: {uniques}")

            # Build strict SAR pixel validity mask (finite + GDAL mask + finite nodata tag)
            valid_s1_mask = (
                np.isfinite(s1_arr[0])
                & np.isfinite(s1_arr[1])
                & (s1_mask_b1 > 0)
                & (s1_mask_b2 > 0)
            )
            if src_s1.nodata is not None and not (
                isinstance(src_s1.nodata, float) and math.isnan(src_s1.nodata)
            ):
                valid_s1_mask &= (s1_arr[0] != src_s1.nodata) & (s1_arr[1] != src_s1.nodata)

        # Normalize valid SAR pixels only; zero-fill invalid SAR pixels cleanly
        image = np.zeros_like(s1_arr, dtype=np.float32)
        if self.norm_stats is not None:
            vv_std = max(self.norm_stats.vv_std, self.epsilon)
            vh_std = max(self.norm_stats.vh_std, self.epsilon)
            image[0] = np.where(
                valid_s1_mask, (s1_arr[0] - self.norm_stats.vv_mean) / vv_std, 0.0
            )
            image[1] = np.where(
                valid_s1_mask, (s1_arr[1] - self.norm_stats.vh_mean) / vh_std, 0.0
            )
        else:
            image[0] = np.where(valid_s1_mask, s1_arr[0], 0.0)
            image[1] = np.where(valid_s1_mask, s1_arr[1], 0.0)

        # Propagate invalid SAR pixels to target ignore_index (-1) so NaN S1 regions are ignored
        target = np.where(valid_s1_mask, lbl_arr, -1).astype(np.int64, copy=False)

        # Apply deterministic spatial augmentations when enabled in training mode
        if self.augment:
            if bool(rng.integers(0, 2)):
                image = np.flip(image, axis=2)
                target = np.flip(target, axis=1)
                valid_s1_mask = np.flip(valid_s1_mask, axis=1)
                if jrc_arr is not None:
                    jrc_arr = np.flip(jrc_arr, axis=1)
            if bool(rng.integers(0, 2)):
                image = np.flip(image, axis=1)
                target = np.flip(target, axis=0)
                valid_s1_mask = np.flip(valid_s1_mask, axis=0)
                if jrc_arr is not None:
                    jrc_arr = np.flip(jrc_arr, axis=0)
            k_rot = int(rng.integers(0, 4))
            if k_rot > 0:
                image = np.rot90(image, k=k_rot, axes=(1, 2))
                target = np.rot90(target, k=k_rot, axes=(0, 1))
                valid_s1_mask = np.rot90(valid_s1_mask, k=k_rot, axes=(0, 1))
                if jrc_arr is not None:
                    jrc_arr = np.rot90(jrc_arr, k=k_rot, axes=(0, 1))

        sample: dict[str, Any] = {
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "label": torch.from_numpy(np.ascontiguousarray(target)),
            "valid_s1_mask": torch.from_numpy(np.ascontiguousarray(valid_s1_mask)),
            "chip_id": rec.chip_id,
            "event": rec.event,
        }
        if jrc_arr is not None:
            sample["jrc"] = torch.from_numpy(np.ascontiguousarray(jrc_arr))
        return sample


def create_dataloader(
    dataset: Dataset[dict[str, Any]],
    batch_size: int = 2,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool | None = None,
) -> DataLoader[dict[str, Any]]:
    """
    Create a hardware-safe, reproducible PyTorch DataLoader adhering to AGENTS.md ADR-0001
    (num_workers capped at 2 for 16 GB host RAM, deterministic generator and worker seeding).
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if num_workers < 0 or num_workers > 2:
        raise ValueError(
            f"num_workers must be in [0, 2] per 16 GB host RAM constraint, got {num_workers}"
        )

    use_pin = torch.cuda.is_available() if pin_memory is None else pin_memory
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=use_pin,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
        persistent_workers=num_workers > 0,
    )
