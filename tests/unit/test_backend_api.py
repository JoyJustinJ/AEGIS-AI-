"""
tests/unit/test_backend_api.py

FastAPI integration tests for AEGIS AI backend routes, path-containment security,
tiled GeoTIFF inference, WGS84 polygon vectorization, PNG overlay rendering, and
spatial incident persistence.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from fastapi.testclient import TestClient
from rasterio.transform import from_bounds

from ai.datasets import DataPaths, NormalizationStats
from ai.models import UNet
from apps.backend.config import BackendSettings
from apps.backend.main import create_app


def _setup_synthetic_backend(tmp_path: Path) -> tuple[TestClient, Path]:
    data_root = tmp_path / "AEGIS-DATA"
    raw_root = data_root / "raw" / "sen1floods11"
    s1_dir = raw_root / "data" / "flood_events" / "HandLabeled" / "S1Hand"
    audit_dir = raw_root / "audit"
    ckpt_dir = data_root / "checkpoints" / "test_run"
    exp_dir = data_root / "experiments" / "test_run"
    for d in (s1_dir, audit_dir, ckpt_dir, exp_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Create synthetic S1 chip
    transform = from_bounds(-65.2, -14.2, -65.15, -14.15, 128, 128)
    s1_path = s1_dir / "Bolivia_000001_S1Hand.tif"
    arr = np.full((2, 128, 128), -15.0, dtype=np.float32)
    with rasterio.open(
        s1_path,
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=2,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=float("nan"),
    ) as dst:
        dst.write(arr)

    # Save audit summary & inventory
    (audit_dir / "verification_report.json").write_text(
        json.dumps(
            {
                "status": "PASSED",
                "checks": {
                    "split_manifests": {"unique_chips": 1},
                    "raster_census_and_profiles": {
                        "rasters_audited": 3,
                        "water_fraction_of_valid": 0.25,
                        "known_upstream_anomalies": [],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (audit_dir / "raster_inventory.csv").write_text(
        "chip_id,event,crs,bounds_west,bounds_south,bounds_east,bounds_north,"
        "nodata_pixels,nonwater_pixels,water_pixels,s1_file,lbl_file,jrc_file\n"
        "Bolivia_000001,Bolivia,EPSG:4326,-65.2,-14.2,-65.15,-14.15,0,12288,4096,"
        "Bolivia_000001_S1Hand.tif,Bolivia_000001_LabelHand.tif,Bolivia_000001_JRCWaterHand.tif\n",
        encoding="utf-8",
    )
    (audit_dir / "event_distribution.csv").write_text(
        "event,bolivia_holdout,train,valid,test,total_chips,event_leakage_classification\n"
        "Bolivia,1,0,0,0,1,Clean Geographic Holdout\n",
        encoding="utf-8",
    )
    (audit_dir / "label_distribution.csv").write_text(
        "category,pixel_count,percentage_of_total,percentage_of_valid\n"
        "Water (1),4096,25.00%,25.00%\n",
        encoding="utf-8",
    )

    # Create a tiny UNet checkpoint biased positively so inference predicts flood water
    model = UNet(in_channels=2, num_classes=1, base_channels=8)
    with torch.no_grad():
        assert model.out_conv.bias is not None
        model.out_conv.bias.fill_(5.0)

    ckpt_path = ckpt_dir / "best_model.pt"
    torch.save(
        {
            "epoch": 1,
            "score": 0.85,
            "model_state_dict": model.state_dict(),
            "config": {"arch": "unet", "base_channels": 8, "bilinear": False},
            "norm_stats": NormalizationStats(
                vv_mean=-10.0,
                vv_std=2.0,
                vh_mean=-17.0,
                vh_std=2.0,
                valid_pixel_count=1000,
                source_split="train",
            ).to_dict(),
        },
        ckpt_path,
    )

    (exp_dir / "config.yaml").write_text("run_id: test_run\narch: unet\n", encoding="utf-8")
    (exp_dir / "metrics.jsonl").write_text(
        json.dumps({"epoch": 1, "val_water_iou": 0.85}) + "\n", encoding="utf-8"
    )
    (exp_dir / "test_evaluation.json").write_text(
        json.dumps({"test": {"metrics": {"water_iou": 0.85}}}), encoding="utf-8"
    )

    paths = DataPaths.from_env(data_root)
    settings = BackendSettings(
        paths=paths,
        checkpoint_path=ckpt_path,
        database_url=None,
        cors_origins=("http://localhost:3000",),
        api_store_dir=(paths.experiments_dir / "api_store").resolve(),
    )
    app = create_app(settings)
    return TestClient(app), s1_path


def test_backend_health_dataset_and_experiments(tmp_path):
    client, _ = _setup_synthetic_backend(tmp_path)

    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"
    assert r_health.json()["checkpoint_path"] is not None

    r_ds = client.get("/api/v1/dataset/summary")
    assert r_ds.status_code == 200
    ds_body = r_ds.json()
    assert ds_body["dataset_present"] is True
    assert ds_body["total_chips"] == 1

    r_chips = client.get("/api/v1/dataset/chips?event=Bolivia")
    assert r_chips.status_code == 200
    assert len(r_chips.json()) == 1
    assert r_chips.json()[0]["chip_id"] == "Bolivia_000001"

    r_exp = client.get("/api/v1/experiments")
    assert r_exp.status_code == 200
    assert len(r_exp.json()) == 1
    assert r_exp.json()[0]["run_id"] == "test_run"


def test_backend_inference_security_vectorization_and_artifacts(tmp_path):
    client, s1_path = _setup_synthetic_backend(tmp_path)

    # Path traversal attempts rejected cleanly
    assert client.post("/api/v1/infer", json={"chip_id": "../etc/passwd"}).status_code == 400
    assert client.post("/api/v1/infer", json={"scene_path": "/etc/passwd"}).status_code == 400

    # Valid chip_id inference
    r_inf = client.post(
        "/api/v1/infer",
        json={"chip_id": "Bolivia_000001", "tile_size": 128, "stride": 96},
    )
    assert r_inf.status_code == 200
    body = r_inf.json()
    run_id = body["run_id"]
    assert body["water_pixel_count"] == 128 * 128
    assert body["flood_area_km2"] > 0.0
    assert len(body["geojson_feature_collection"]["features"]) >= 1

    # Verify runs listing, PNG overlay, and GeoTIFF artifact download
    assert any(r["run_id"] == run_id for r in client.get("/api/v1/runs").json())
    assert client.get(f"/api/v1/runs/{run_id}").status_code == 200

    r_png = client.get(body["overlay_png_url"])
    assert r_png.status_code == 200
    assert r_png.content.startswith(b"\x89PNG")

    r_mask = client.get(body["mask_tif_url"])
    assert r_mask.status_code == 200
    assert len(r_mask.content) > 100

    # Multipart GeoTIFF upload inference
    with open(s1_path, "rb") as f:
        r_up = client.post(
            "/api/v1/infer/upload",
            files={"file": ("uploaded_scene.tif", f, "image/tiff")},
            data={"tile_size": "128", "stride": "96"},
        )
    assert r_up.status_code == 200
    assert r_up.json()["source_filename"] == "uploaded_scene.tif"


def test_backend_incidents_crud(tmp_path):
    client, _ = _setup_synthetic_backend(tmp_path)

    r_create = client.post(
        "/api/v1/incidents",
        json={
            "title": "Bolivia Flood Watch",
            "event_name": "Bolivia",
            "severity": "critical",
            "status": "active",
            "estimated_area_km2": 12.4,
            "notes": "Verified on holdout scene",
        },
    )
    assert r_create.status_code == 201
    inc_id = r_create.json()["incident_id"]

    listed = client.get("/api/v1/incidents").json()
    assert len(listed) == 1
    assert listed[0]["incident_id"] == inc_id

    r_del = client.delete(f"/api/v1/incidents/{inc_id}")
    assert r_del.status_code == 200
    assert client.get("/api/v1/incidents").json() == []
