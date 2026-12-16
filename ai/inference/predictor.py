"""
ai/inference/predictor.py

Windowed sliding-window inference engine and georeferenced GeoTIFF exporter.
Decoupled from training pipelines (AGENTS.md Rule 5) and optimized for 6 GB VRAM
(FP16 AMP) and 16 GB host RAM (windowed rasterio reads + overlap blending).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
import torch.nn as nn
from rasterio.windows import Window

from ai.datasets.splits import NormalizationStats
from ai.models import build_segmentation_model

MASK_NODATA_VALUE = 255
DEFAULT_EPSILON = 1e-6


@dataclass(frozen=True)
class InferenceResult:
    """Summary metadata and statistics from a single GeoTIFF inference pass."""

    input_path: Path
    prob_output_path: Path | None
    mask_output_path: Path | None
    height: int
    width: int
    crs: str
    tile_size: int
    stride: int
    valid_pixel_count: int
    water_pixel_count: int
    water_fraction: float


def compute_tile_origins(length: int, tile_size: int, stride: int) -> list[int]:
    """Compute sorted tile start indices guaranteeing 100% spatial coverage."""
    if length <= 0 or tile_size <= 0 or stride <= 0:
        raise ValueError("length, tile_size, and stride must be positive")
    if length <= tile_size:
        return [0]
    origins = list(range(0, length - tile_size + 1, stride))
    last_origin = length - tile_size
    if origins[-1] != last_origin:
        origins.append(last_origin)
    return origins


def build_blend_kernel(tile_size: int) -> np.ndarray:
    """Build 2D raised-cosine overlap blending kernel with positive edge floor."""
    if tile_size == 1:
        return np.ones((1, 1), dtype=np.float32)
    coords = np.linspace(0.0, math.pi, tile_size, dtype=np.float64)
    # 0.05 floor prevents division-by-zero on single-tile edges while smoothing seams
    weights_1d = 0.05 + 0.95 * (np.sin(coords) ** 2)
    kernel = np.outer(weights_1d, weights_1d).astype(np.float32)
    return kernel


class FloodSegmentationPredictor:
    """Windowed AMP inference engine producing probability and binary flood GeoTIFFs."""

    def __init__(
        self,
        model: nn.Module,
        norm_stats: NormalizationStats | None = None,
        device: torch.device | None = None,
        use_amp: bool = True,
        threshold: float = 0.5,
        epsilon: float = DEFAULT_EPSILON,
    ) -> None:
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must be strictly inside (0, 1), got {threshold}")
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.model.eval()
        self.norm_stats = norm_stats
        self.amp_enabled = use_amp and self.device.type == "cuda"
        self.threshold = threshold
        self.epsilon = epsilon

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        device: torch.device | None = None,
        use_amp: bool = True,
        threshold: float = 0.5,
    ) -> FloodSegmentationPredictor:
        """Reconstruct model architecture, weights, and norm_stats from a saved checkpoint."""
        target_device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        payload: dict[str, Any] = torch.load(
            checkpoint_path, map_location=target_device, weights_only=False
        )
        cfg = payload["config"]
        model = build_segmentation_model(
            arch=str(cfg["arch"]),
            in_channels=2,
            num_classes=1,
            base_channels=int(cfg.get("base_channels", 32)),
            bilinear=bool(cfg.get("bilinear", False)),
            dropout=0.0,
        )
        model.load_state_dict(payload["model_state_dict"])
        norm_raw = payload.get("norm_stats")
        norm_stats = NormalizationStats.from_dict(norm_raw) if norm_raw is not None else None
        return cls(
            model=model,
            norm_stats=norm_stats,
            device=target_device,
            use_amp=use_amp,
            threshold=threshold,
        )

    def _normalize_tile(
        self, s1_tile: np.ndarray, valid_mask: np.ndarray
    ) -> np.ndarray:
        """Normalize valid (VV, VH) pixels and zero-fill invalid pixels cleanly."""
        out = np.zeros_like(s1_tile, dtype=np.float32)
        if self.norm_stats is not None:
            vv_std = max(self.norm_stats.vv_std, self.epsilon)
            vh_std = max(self.norm_stats.vh_std, self.epsilon)
            out[0] = np.where(
                valid_mask, (s1_tile[0] - self.norm_stats.vv_mean) / vv_std, 0.0
            )
            out[1] = np.where(
                valid_mask, (s1_tile[1] - self.norm_stats.vh_mean) / vh_std, 0.0
            )
        else:
            out[0] = np.where(valid_mask, s1_tile[0], 0.0)
            out[1] = np.where(valid_mask, s1_tile[1], 0.0)
        return out

    @staticmethod
    def _atomic_write_geotiff(
        output_path: Path,
        data: np.ndarray,
        profile: dict[str, Any],
    ) -> None:
        """Write single-band GeoTIFF atomically using a temporary file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_name(f"{output_path.stem}.tmp{output_path.suffix}")
        try:
            with rasterio.open(tmp_path, "w", **profile) as dst:
                dst.write(data, 1)
            os.replace(tmp_path, output_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    @torch.no_grad()
    def predict_geotiff(
        self,
        input_s1_path: Path,
        prob_output_path: Path | None = None,
        mask_output_path: Path | None = None,
        tile_size: int = 256,
        stride: int = 192,
    ) -> InferenceResult:
        """
        Run sliding-window inference over a Sentinel-1 SAR GeoTIFF and optionally
        write georeferenced probability (float32) and binary mask (uint8) GeoTIFFs.
        """
        if tile_size <= 0 or stride <= 0 or stride > tile_size:
            raise ValueError(
                f"Invalid tiling config tile_size={tile_size}, stride={stride}; "
                "require 0 < stride <= tile_size"
            )

        with rasterio.open(input_s1_path) as src:
            if src.count < 2:
                raise ValueError(
                    f"Expected at least 2 SAR bands (VV, VH) in {input_s1_path}, got {src.count}"
                )
            if src.crs is None:
                raise ValueError(f"Input GeoTIFF missing CRS: {input_s1_path}")

            height, width = src.height, src.width
            crs_str = str(src.crs)
            base_profile: dict[str, Any] = {
                "driver": "GTiff",
                "height": height,
                "width": width,
                "count": 1,
                "crs": src.crs,
                "transform": src.transform,
                "compress": "deflate",
            }

            row_origins = compute_tile_origins(height, tile_size, stride)
            col_origins = compute_tile_origins(width, tile_size, stride)
            blend_kernel = build_blend_kernel(tile_size)

            prob_accum = np.zeros((height, width), dtype=np.float32)
            weight_accum = np.zeros((height, width), dtype=np.float32)
            valid_global = np.zeros((height, width), dtype=bool)

            has_finite_nodata = src.nodata is not None and not (
                isinstance(src.nodata, float) and math.isnan(src.nodata)
            )

            for r0 in row_origins:
                win_h = min(tile_size, height - r0)
                for c0 in col_origins:
                    win_w = min(tile_size, width - c0)
                    window = Window(c0, r0, win_w, win_h)

                    tile_s1 = src.read([1, 2], window=window).astype(np.float32, copy=False)
                    m1 = src.read_masks(1, window=window)
                    m2 = src.read_masks(2, window=window)

                    tile_valid = (
                        np.isfinite(tile_s1[0])
                        & np.isfinite(tile_s1[1])
                        & (m1 > 0)
                        & (m2 > 0)
                    )
                    if has_finite_nodata:
                        tile_valid &= (tile_s1[0] != src.nodata) & (tile_s1[1] != src.nodata)

                    valid_global[r0 : r0 + win_h, c0 : c0 + win_w] |= tile_valid
                    norm_tile = self._normalize_tile(tile_s1, tile_valid)

                    # Reflect/zero-pad if input scene is smaller than tile_size
                    if win_h < tile_size or win_w < tile_size:
                        padded = np.zeros((2, tile_size, tile_size), dtype=np.float32)
                        padded[:, :win_h, :win_w] = norm_tile
                        tensor_in = torch.from_numpy(padded).unsqueeze(0).to(self.device)
                    else:
                        tensor_in = torch.from_numpy(norm_tile).unsqueeze(0).to(self.device)

                    with torch.amp.autocast(self.device.type, enabled=self.amp_enabled):
                        logits = self.model(tensor_in)
                        probs = torch.sigmoid(logits.float())

                    tile_prob = probs[0, 0, :win_h, :win_w].detach().cpu().numpy()
                    tile_weight = blend_kernel[:win_h, :win_w]

                    prob_accum[r0 : r0 + win_h, c0 : c0 + win_w] += tile_prob * tile_weight
                    weight_accum[r0 : r0 + win_h, c0 : c0 + win_w] += tile_weight

        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        prob_map = np.full((height, width), np.nan, dtype=np.float32)
        np.divide(prob_accum, weight_accum, out=prob_map, where=valid_global & (weight_accum > 0))

        binary_mask = np.full((height, width), MASK_NODATA_VALUE, dtype=np.uint8)
        binary_mask[valid_global] = (prob_map[valid_global] >= self.threshold).astype(np.uint8)

        valid_count = int(np.sum(valid_global))
        water_count = int(np.sum(binary_mask == 1))
        water_frac = (water_count / valid_count) if valid_count > 0 else 0.0

        if prob_output_path is not None:
            prob_profile = {**base_profile, "dtype": "float32", "nodata": float("nan")}
            self._atomic_write_geotiff(prob_output_path, prob_map, prob_profile)

        if mask_output_path is not None:
            mask_profile = {**base_profile, "dtype": "uint8", "nodata": MASK_NODATA_VALUE}
            self._atomic_write_geotiff(mask_output_path, binary_mask, mask_profile)

        return InferenceResult(
            input_path=input_s1_path.resolve(),
            prob_output_path=prob_output_path.resolve() if prob_output_path is not None else None,
            mask_output_path=mask_output_path.resolve() if mask_output_path is not None else None,
            height=height,
            width=width,
            crs=crs_str,
            tile_size=tile_size,
            stride=stride,
            valid_pixel_count=valid_count,
            water_pixel_count=water_count,
            water_fraction=water_frac,
        )
