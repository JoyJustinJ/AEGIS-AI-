"""
apps/backend/schemas.py

Strict Pydantic v2 request/response schemas for AEGIS AI REST API.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    cuda_available: bool
    device: str
    model_loaded: bool
    checkpoint_path: str | None
    storage_backend: str


class DatasetOverviewResponse(BaseModel):
    dataset_present: bool
    verification_status: str | None
    total_chips: int
    total_rasters: int
    water_fraction_of_valid: float | None
    events: list[dict[str, Any]]
    label_distribution: list[dict[str, Any]]
    sar_band_statistics: dict[str, Any] | None
    known_upstream_anomalies: list[dict[str, Any]]


class ChipSummary(BaseModel):
    chip_id: str
    event: str
    crs: str
    bounds_wgs84: list[float]  # [west, south, east, north]
    water_pixels: int
    nonwater_pixels: int
    nodata_pixels: int


class ExperimentSummary(BaseModel):
    run_id: str
    config: dict[str, Any]
    epochs: list[dict[str, Any]]
    test_evaluation: dict[str, Any] | None


class InferenceRequest(BaseModel):
    chip_id: str | None = Field(
        default=None, description="Existing Sen1Floods11 chip_id (e.g., Bolivia_103757)"
    )
    scene_path: str | None = Field(
        default=None, description="Path to S1 GeoTIFF strictly inside authorized DATA_ROOT"
    )
    tile_size: int = Field(default=256, gt=0, le=512)
    stride: int = Field(default=192, gt=0, le=512)
    threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    include_polygons: bool = True


class InferenceRunRecord(BaseModel):
    run_id: str
    chip_id: str | None
    source_filename: str
    checkpoint_name: str
    status: Literal["COMPLETED", "FAILED"]
    created_at_utc: str
    height: int
    width: int
    crs: str
    tile_size: int
    stride: int
    valid_pixel_count: int
    water_pixel_count: int
    water_fraction: float
    flood_area_km2: float
    bounds_wgs84: list[float]  # [west, south, east, north]
    prob_tif_url: str
    mask_tif_url: str
    overlay_png_url: str
    geojson_feature_collection: dict[str, Any] | None = None


class IncidentCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    event_name: str = Field(..., min_length=1, max_length=100)
    severity: Literal["low", "moderate", "high", "critical"] = "high"
    status: Literal["monitoring", "active", "contained", "resolved"] = "active"
    run_id: str | None = None
    estimated_area_km2: float = Field(default=0.0, ge=0.0)
    notes: str = Field(default="", max_length=2000)
    geometry: dict[str, Any] | None = None


class IncidentRecord(IncidentCreate):
    incident_id: str
    created_at_utc: str
