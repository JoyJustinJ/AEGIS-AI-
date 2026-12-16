"""
tests/integration/test_real_backend_smoke.py

End-to-end FastAPI backend smoke test executing live AttentionUNet inference against
the real Sen1Floods11 Bolivia holdout chip while isolating output writes to tmp_path.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ai.datasets import DataPaths
from apps.backend.config import BackendSettings
from apps.backend.main import create_app

REAL_PATHS = DataPaths.from_env()
REAL_CKPT = REAL_PATHS.checkpoints_dir / "baseline_attunet_e15_s42" / "best_model.pt"
REAL_SCENE = (
    REAL_PATHS.sen1floods11_raw_dir
    / "data"
    / "flood_events"
    / "HandLabeled"
    / "S1Hand"
    / "Bolivia_103757_S1Hand.tif"
)


@pytest.mark.skipif(
    not (REAL_CKPT.exists() and REAL_SCENE.exists()),
    reason="Real baseline checkpoint or Sen1Floods11 dataset not present",
)
def test_real_backend_bolivia_inference_and_telemetry(tmp_path: Path) -> None:
    settings = BackendSettings(
        paths=REAL_PATHS,
        checkpoint_path=REAL_CKPT,
        database_url=None,
        cors_origins=("http://localhost:3000",),
        api_store_dir=(tmp_path / "api_store").resolve(),
    )
    client = TestClient(create_app(settings))

    ds = client.get("/api/v1/dataset/summary")
    assert ds.status_code == 200
    assert ds.json()["total_chips"] == 446
    assert ds.json()["verification_status"] == "PASSED"

    exps = client.get("/api/v1/experiments")
    assert exps.status_code == 200
    assert any(e["run_id"] == "baseline_attunet_e15_s42" for e in exps.json())

    inf = client.post(
        "/api/v1/infer",
        json={"chip_id": "Bolivia_103757", "tile_size": 256, "stride": 192},
    )
    assert inf.status_code == 200
    body = inf.json()
    assert body["chip_id"] == "Bolivia_103757"
    assert body["valid_pixel_count"] == 101623
    assert body["water_pixel_count"] > 0
    assert body["flood_area_km2"] > 0.0
    assert len(body["geojson_feature_collection"]["features"]) >= 1
