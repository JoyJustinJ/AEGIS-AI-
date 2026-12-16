"""
apps/backend/main.py

FastAPI application entry point for AEGIS AI Disaster Intelligence Platform.
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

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
from apps.backend.service import AegisBackendService


def create_app(settings: BackendSettings | None = None) -> FastAPI:
    """Create and configure FastAPI application instance."""
    resolved_settings = settings or BackendSettings.from_env()
    service = AegisBackendService(resolved_settings)

    app = FastAPI(
        title="AEGIS AI Disaster Intelligence API",
        version="0.1.0",
        description=(
            "Satellite-imagery-based flood detection, geospatial vectorization, "
            "and emergency incident management service."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.service = service

    @app.get("/api/v1/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return service.get_health()

    @app.get("/api/v1/dataset/summary", response_model=DatasetOverviewResponse)
    def dataset_summary() -> DatasetOverviewResponse:
        return service.get_dataset_overview()

    @app.get("/api/v1/dataset/chips", response_model=list[ChipSummary])
    def dataset_chips(
        event: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> list[ChipSummary]:
        return service.list_chips(event=event, limit=limit)

    @app.get("/api/v1/experiments", response_model=list[ExperimentSummary])
    def list_experiments() -> list[ExperimentSummary]:
        return service.list_experiments()

    @app.post("/api/v1/infer", response_model=InferenceRunRecord)
    def infer_scene(req: InferenceRequest) -> InferenceRunRecord:
        try:
            return service.run_inference(req)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err

    @app.post("/api/v1/infer/upload", response_model=InferenceRunRecord)
    async def infer_uploaded_geotiff(
        file: Annotated[UploadFile, File()],
        tile_size: Annotated[int, Form()] = 256,
        stride: Annotated[int, Form()] = 192,
        threshold: Annotated[float, Form()] = 0.5,
        include_polygons: Annotated[bool, Form()] = True,
    ) -> InferenceRunRecord:
        payload = await file.read()
        try:
            return service.run_uploaded_inference(
                filename=file.filename or "upload.tif",
                payload=payload,
                tile_size=tile_size,
                stride=stride,
                threshold=threshold,
                include_polygons=include_polygons,
            )
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err

    @app.get("/api/v1/runs", response_model=list[InferenceRunRecord])
    def list_runs() -> list[InferenceRunRecord]:
        return service.list_runs()

    @app.get("/api/v1/runs/{run_id}", response_model=InferenceRunRecord)
    def get_run(run_id: str) -> InferenceRunRecord:
        try:
            rec = service.get_run(run_id)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        return rec

    @app.get("/api/v1/runs/{run_id}/overlay.png")
    def get_run_overlay_png(run_id: str) -> FileResponse:
        try:
            png_path = service.get_run_artifact_path(run_id, "overlay")
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        return FileResponse(png_path, media_type="image/png", filename=f"{run_id}_overlay.png")

    @app.get("/api/v1/runs/{run_id}/download/{kind}")
    def download_run_artifact(
        run_id: str,
        kind: Literal["prob", "mask"],
    ) -> FileResponse:
        try:
            artifact_path = service.get_run_artifact_path(run_id, kind)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        return FileResponse(
            artifact_path,
            media_type="image/tiff",
            filename=f"{run_id}_{kind}.tif",
        )

    @app.get("/api/v1/incidents", response_model=list[IncidentRecord])
    def list_incidents() -> list[IncidentRecord]:
        return service.list_incidents()

    @app.post("/api/v1/incidents", response_model=IncidentRecord, status_code=201)
    def create_incident(payload: IncidentCreate) -> IncidentRecord:
        return service.create_incident(payload)

    @app.delete("/api/v1/incidents/{incident_id}")
    def delete_incident(incident_id: str) -> dict[str, bool]:
        try:
            deleted = service.delete_incident(incident_id)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Incident not found: {incident_id}")
        return {"deleted": True}

    return app


app = create_app()
