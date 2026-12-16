"""
apps/backend/service.py

Decoupled inference, spatial dataset catalog, experiment telemetry, and
incident management service backing the AEGIS AI FastAPI application.
"""

from __future__ import annotations

import csv
import datetime
import json
import re
import uuid
from pathlib import Path
from typing import Any

import torch
import yaml

from ai.datasets.paths import ensure_contained
from ai.inference import FloodSegmentationPredictor
from apps.backend.config import BackendSettings
from apps.backend.schemas import (
    ChipSummary,
    DatasetOverviewResponse,
    ExperimentSummary,
    HealthResponse,
    IncidentCreate,
    IncidentRecord,
    InferenceRequest,
    InferenceRunRecord,
)
from apps.backend.storage import LocalSpatialStore
from apps.backend.vectorize import render_flood_overlay_png, vectorize_flood_mask

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def validate_safe_identifier(value: str, label: str = "identifier") -> str:
    """Reject path separators, dots, or unsafe characters in chip/run IDs."""
    if not SAFE_ID_RE.match(value):
        raise ValueError(f"Unsafe {label}: {value!r}")
    return value


class AegisBackendService:
    """Service layer orchestrating model inference, dataset metadata, and spatial store."""

    def __init__(self, settings: BackendSettings) -> None:
        self.settings = settings
        self.store = LocalSpatialStore(settings.api_store_dir)
        self.artifacts_dir = (settings.api_store_dir / "artifacts").resolve()
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._predictor: FloodSegmentationPredictor | None = None
        self._predictor_threshold: float | None = None

    def get_health(self) -> HealthResponse:
        cuda_ok = torch.cuda.is_available()
        device = torch.cuda.get_device_name(0) if cuda_ok else "cpu"
        ckpt_str = (
            str(self.settings.checkpoint_path) if self.settings.checkpoint_path else None
        )
        return HealthResponse(
            cuda_available=cuda_ok,
            device=device,
            model_loaded=self._predictor is not None,
            checkpoint_path=ckpt_str,
            storage_backend="local_spatial_store"
            if not self.settings.database_url
            else "postgis_configured_with_local_store",
        )

    def _get_predictor(self, threshold: float = 0.5) -> FloodSegmentationPredictor:
        if self.settings.checkpoint_path is None or not self.settings.checkpoint_path.exists():
            raise FileNotFoundError(
                "No trained segmentation checkpoint found. "
                "Train a model or set AEGIS_CHECKPOINT_PATH."
            )
        if self._predictor is None or self._predictor_threshold != threshold:
            self._predictor = FloodSegmentationPredictor.from_checkpoint(
                self.settings.checkpoint_path,
                use_amp=torch.cuda.is_available(),
                threshold=threshold,
            )
            self._predictor_threshold = threshold
        return self._predictor

    def get_dataset_overview(self) -> DatasetOverviewResponse:
        raw_root = self.settings.paths.sen1floods11_raw_dir
        audit_dir = raw_root / "audit"
        rep_path = audit_dir / "verification_report.json"

        if not rep_path.exists():
            return DatasetOverviewResponse(
                dataset_present=False,
                verification_status=None,
                total_chips=0,
                total_rasters=0,
                water_fraction_of_valid=None,
                events=[],
                label_distribution=[],
                sar_band_statistics=None,
                known_upstream_anomalies=[],
            )

        report = json.loads(rep_path.read_text(encoding="utf-8"))
        checks = report.get("checks", {})
        census = checks.get("raster_census_and_profiles", {})
        splits = checks.get("split_manifests", {})

        events: list[dict[str, Any]] = []
        ev_csv = audit_dir / "event_distribution.csv"
        if ev_csv.exists():
            with open(ev_csv, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    events.append(dict(row))

        label_dist: list[dict[str, Any]] = []
        lbl_csv = audit_dir / "label_distribution.csv"
        if lbl_csv.exists():
            with open(lbl_csv, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    label_dist.append(dict(row))

        sar_stats: dict[str, Any] | None = None
        sar_json = audit_dir / "sar_band_statistics.json"
        if sar_json.exists():
            sar_stats = json.loads(sar_json.read_text(encoding="utf-8"))

        return DatasetOverviewResponse(
            dataset_present=True,
            verification_status=report.get("status"),
            total_chips=int(splits.get("unique_chips", 0)),
            total_rasters=int(census.get("rasters_audited", 0)),
            water_fraction_of_valid=census.get("water_fraction_of_valid"),
            events=events,
            label_distribution=label_dist,
            sar_band_statistics=sar_stats,
            known_upstream_anomalies=list(census.get("known_upstream_anomalies", [])),
        )

    def list_chips(
        self, event: str | None = None, limit: int = 100
    ) -> list[ChipSummary]:
        inv_csv = (
            self.settings.paths.sen1floods11_raw_dir / "audit" / "raster_inventory.csv"
        )
        if not inv_csv.exists():
            return []

        results: list[ChipSummary] = []
        with open(inv_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if event and row["event"].lower() != event.lower():
                    continue
                results.append(
                    ChipSummary(
                        chip_id=row["chip_id"],
                        event=row["event"],
                        crs=row["crs"],
                        bounds_wgs84=[
                            float(row["bounds_west"]),
                            float(row["bounds_south"]),
                            float(row["bounds_east"]),
                            float(row["bounds_north"]),
                        ],
                        water_pixels=int(row["water_pixels"]),
                        nonwater_pixels=int(row["nonwater_pixels"]),
                        nodata_pixels=int(row["nodata_pixels"]),
                    )
                )
                if len(results) >= limit:
                    break
        return results

    def list_experiments(self) -> list[ExperimentSummary]:
        exp_root = self.settings.paths.experiments_dir
        if not exp_root.exists():
            return []

        summaries: list[ExperimentSummary] = []
        for sub in sorted(exp_root.iterdir()):
            if not sub.is_dir() or sub.name == "api_store":
                continue
            cfg_path = sub / "config.yaml"
            if not cfg_path.exists():
                continue

            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            epochs: list[dict[str, Any]] = []
            jsonl_path = sub / "metrics.jsonl"
            if jsonl_path.exists():
                for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        epochs.append(json.loads(line))

            test_eval: dict[str, Any] | None = None
            eval_path = sub / "test_evaluation.json"
            if eval_path.exists():
                test_eval = json.loads(eval_path.read_text(encoding="utf-8"))

            summaries.append(
                ExperimentSummary(
                    run_id=sub.name,
                    config=cfg,
                    epochs=epochs,
                    test_evaluation=test_eval,
                )
            )
        return summaries

    def _resolve_input_scene(self, req: InferenceRequest) -> tuple[Path, str | None]:
        if req.chip_id:
            cid = validate_safe_identifier(req.chip_id, label="chip_id")
            candidate = (
                self.settings.paths.sen1floods11_raw_dir
                / "data"
                / "flood_events"
                / "HandLabeled"
                / "S1Hand"
                / f"{cid}_S1Hand.tif"
            )
            ensure_contained(candidate, self.settings.paths.data_root)
            if not candidate.exists():
                raise FileNotFoundError(f"Chip S1 GeoTIFF not found: {cid}")
            return candidate, cid

        if req.scene_path:
            candidate = Path(req.scene_path)
            if not candidate.is_absolute():
                candidate = self.settings.paths.data_root / candidate
            contained = ensure_contained(candidate, self.settings.paths.data_root)
            if not contained.exists():
                raise FileNotFoundError(f"Scene file not found: {contained}")
            return contained, None

        raise ValueError("Must specify either 'chip_id' or 'scene_path'")

    def run_inference(self, req: InferenceRequest) -> InferenceRunRecord:
        if req.stride > req.tile_size:
            raise ValueError(
                f"stride ({req.stride}) cannot exceed tile_size ({req.tile_size})"
            )
        input_path, chip_id = self._resolve_input_scene(req)
        return self._execute_inference_for_path(
            input_path=input_path,
            chip_id=chip_id,
            source_filename=input_path.name,
            tile_size=req.tile_size,
            stride=req.stride,
            threshold=req.threshold,
            include_polygons=req.include_polygons,
        )

    def run_uploaded_inference(
        self,
        filename: str,
        payload: bytes,
        tile_size: int = 256,
        stride: int = 192,
        threshold: float = 0.5,
        include_polygons: bool = True,
    ) -> InferenceRunRecord:
        if stride > tile_size:
            raise ValueError(f"stride ({stride}) cannot exceed tile_size ({tile_size})")
        if not payload:
            raise ValueError("Uploaded GeoTIFF payload is empty")

        safe_name = Path(filename or "upload.tif").name
        run_id = self._new_run_id()
        run_dir = self._get_run_artifact_dir(run_id)
        upload_path = ensure_contained(run_dir / "input_s1.tif", self.artifacts_dir)
        upload_path.write_bytes(payload)

        return self._execute_inference_for_path(
            input_path=upload_path,
            chip_id=None,
            source_filename=safe_name,
            tile_size=tile_size,
            stride=stride,
            threshold=threshold,
            include_polygons=include_polygons,
            fixed_run_id=run_id,
        )

    @staticmethod
    def _new_run_id() -> str:
        ts = datetime.datetime.now(datetime.UTC).strftime("%Y%m%d_%H%M%S")
        return f"inf_{ts}_{uuid.uuid4().hex[:8]}"

    def _get_run_artifact_dir(self, run_id: str) -> Path:
        safe_id = validate_safe_identifier(run_id, label="run_id")
        run_dir = ensure_contained(self.artifacts_dir / safe_id, self.artifacts_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _execute_inference_for_path(
        self,
        input_path: Path,
        chip_id: str | None,
        source_filename: str,
        tile_size: int,
        stride: int,
        threshold: float,
        include_polygons: bool,
        fixed_run_id: str | None = None,
    ) -> InferenceRunRecord:
        predictor = self._get_predictor(threshold=threshold)
        run_id = fixed_run_id or self._new_run_id()
        run_dir = self._get_run_artifact_dir(run_id)

        prob_path = run_dir / "flood_prob.tif"
        mask_path = run_dir / "flood_mask.tif"
        overlay_path = run_dir / "flood_overlay.png"

        inf_res = predictor.predict_geotiff(
            input_path,
            prob_output_path=prob_path,
            mask_output_path=mask_path,
            tile_size=tile_size,
            stride=stride,
        )

        render_flood_overlay_png(mask_path, overlay_path)
        fc, flood_area_km2, bounds_wgs84 = vectorize_flood_mask(mask_path)

        ckpt_name = (
            f"{self.settings.checkpoint_path.parent.name}/{self.settings.checkpoint_path.name}"
            if self.settings.checkpoint_path
            else "unknown"
        )

        record = InferenceRunRecord(
            run_id=run_id,
            chip_id=chip_id,
            source_filename=source_filename,
            checkpoint_name=ckpt_name,
            status="COMPLETED",
            created_at_utc=datetime.datetime.now(datetime.UTC).isoformat(),
            height=inf_res.height,
            width=inf_res.width,
            crs=inf_res.crs,
            tile_size=tile_size,
            stride=stride,
            valid_pixel_count=inf_res.valid_pixel_count,
            water_pixel_count=inf_res.water_pixel_count,
            water_fraction=inf_res.water_fraction,
            flood_area_km2=flood_area_km2,
            bounds_wgs84=bounds_wgs84,
            prob_tif_url=f"/api/v1/runs/{run_id}/download/prob",
            mask_tif_url=f"/api/v1/runs/{run_id}/download/mask",
            overlay_png_url=f"/api/v1/runs/{run_id}/overlay.png",
            geojson_feature_collection=fc if include_polygons else None,
        )
        self.store.save_run(record.model_dump(mode="json"))
        return record

    def list_runs(self) -> list[InferenceRunRecord]:
        return [InferenceRunRecord.model_validate(it) for it in self.store.list_runs()]

    def get_run(self, run_id: str) -> InferenceRunRecord | None:
        safe_id = validate_safe_identifier(run_id, label="run_id")
        raw = self.store.get_run(safe_id)
        return InferenceRunRecord.model_validate(raw) if raw is not None else None

    def get_run_artifact_path(self, run_id: str, kind: str) -> Path:
        safe_id = validate_safe_identifier(run_id, label="run_id")
        filename_map = {
            "prob": "flood_prob.tif",
            "mask": "flood_mask.tif",
            "overlay": "flood_overlay.png",
        }
        if kind not in filename_map:
            raise ValueError(f"Unsupported artifact kind: {kind}")
        target = ensure_contained(
            self.artifacts_dir / safe_id / filename_map[kind], self.artifacts_dir
        )
        if not target.exists():
            raise FileNotFoundError(f"Artifact not found for run {safe_id}: {kind}")
        return target

    def list_incidents(self) -> list[IncidentRecord]:
        return [IncidentRecord.model_validate(it) for it in self.store.list_incidents()]

    def create_incident(self, payload: IncidentCreate) -> IncidentRecord:
        inc_id = f"inc_{uuid.uuid4().hex[:8]}"
        rec = IncidentRecord(
            **payload.model_dump(),
            incident_id=inc_id,
            created_at_utc=datetime.datetime.now(datetime.UTC).isoformat(),
        )
        self.store.save_incident(rec.model_dump(mode="json"))
        return rec

    def delete_incident(self, incident_id: str) -> bool:
        safe_id = validate_safe_identifier(incident_id, label="incident_id")
        return self.store.delete_incident(safe_id)
