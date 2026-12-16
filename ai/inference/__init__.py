"""AEGIS AI — Sliding-Window Tiled Inference Engine and Geospatial Exporters."""

from ai.inference.predictor import (
    MASK_NODATA_VALUE,
    FloodSegmentationPredictor,
    InferenceResult,
    build_blend_kernel,
    compute_tile_origins,
)

__all__ = [
    "FloodSegmentationPredictor",
    "InferenceResult",
    "MASK_NODATA_VALUE",
    "build_blend_kernel",
    "compute_tile_origins",
]
