"""
tests/unit/test_inference_and_cli.py

Unit and end-to-end smoke tests for windowed tiled GeoTIFF inference
(ai/inference/predictor.py) and the reproducible experiment CLI (ai/training/run_experiment.py).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_bounds

from ai.inference import (
    MASK_NODATA_VALUE,
    FloodSegmentationPredictor,
    build_blend_kernel,
    compute_tile_origins,
)
from ai.training.run_experiment import run_experiment


def _write_synthetic_s1(
    path: Path, height: int, width: int, with_nan_corner: bool = False
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    transform = from_bounds(-10.0, 20.0, -9.0, 21.0, width, height)
    arr = np.stack(
        [
            np.full((height, width), -12.0, dtype=np.float32),
            np.full((height, width), -19.0, dtype=np.float32),
        ]
    )
    if with_nan_corner:
        arr[:, :32, :32] = np.nan
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=2,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=float("nan"),
    ) as dst:
        dst.write(arr)


def _create_mini_sen1floods11_tree(data_root: Path) -> None:
    raw = data_root / "raw" / "sen1floods11"
    hand = raw / "data" / "flood_events" / "HandLabeled"
    splits_dir = raw / "splits" / "flood_handlabeled"
    for sub in ("S1Hand", "LabelHand", "JRCWaterHand"):
        (hand / sub).mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    chips = [
        ("India_101", "flood_train_data.csv"),
        ("Ghana_102", "flood_train_data.csv"),
        ("Spain_103", "flood_valid_data.csv"),
        ("Sri-Lanka_104", "flood_test_data.csv"),
        ("Bolivia_105", "flood_bolivia_data.csv"),
    ]
    csv_rows: dict[str, list[str]] = {
        "flood_train_data.csv": [],
        "flood_valid_data.csv": [],
        "flood_test_data.csv": [],
        "flood_bolivia_data.csv": [],
    }
    transform = from_bounds(0.0, 0.0, 1.0, 1.0, 512, 512)

    for cid, sp_csv in chips:
        _write_synthetic_s1(hand / "S1Hand" / f"{cid}_S1Hand.tif", 512, 512)
        lbl = np.zeros((512, 512), dtype=np.int16)
        lbl[:64, :] = -1
        lbl[384:, :] = 1
        with rasterio.open(
            hand / "LabelHand" / f"{cid}_LabelHand.tif",
            "w",
            driver="GTiff",
            height=512,
            width=512,
            count=1,
            dtype="int16",
            crs="EPSG:4326",
            transform=transform,
            nodata=None,
        ) as dst:
            dst.write(lbl, 1)

        jrc = np.zeros((512, 512), dtype=np.uint8)
        jrc[448:, :] = 1
        with rasterio.open(
            hand / "JRCWaterHand" / f"{cid}_JRCWaterHand.tif",
            "w",
            driver="GTiff",
            height=512,
            width=512,
            count=1,
            dtype="uint8",
            crs="EPSG:4326",
            transform=transform,
            nodata=None,
        ) as dst:
            dst.write(jrc, 1)

        csv_rows[sp_csv].append(f"{cid}_S1Hand.tif,{cid}_LabelHand.tif\n")

    for name, rows in csv_rows.items():
        (splits_dir / name).write_text("".join(rows), encoding="utf-8")


def test_tiling_helpers():
    assert compute_tile_origins(512, 256, 192) == [0, 192, 256]
    assert compute_tile_origins(600, 256, 192) == [0, 192, 344]
    assert compute_tile_origins(100, 256, 192) == [0]

    kernel = build_blend_kernel(64)
    assert kernel.shape == (64, 64)
    assert float(kernel.min()) > 0.0
    assert 0.99 < float(kernel.max()) <= 1.0
    assert float(build_blend_kernel(65).max()) == pytest.approx(1.0, abs=1e-6)


def test_run_experiment_cli_and_checkpoint_tiled_inference_roundtrip(tmp_path):
    data_root = tmp_path / "AEGIS-DATA"
    _create_mini_sen1floods11_tree(data_root)

    summary = run_experiment(
        [
            "--run-id",
            "smoke_unet_001",
            "--arch",
            "unet",
            "--base-channels",
            "8",
            "--epochs",
            "1",
            "--batch-size",
            "1",
            "--grad-accum-steps",
            "1",
            "--num-workers",
            "0",
            "--tile-size",
            "256",
            "--data-root",
            str(data_root),
            "--val-events",
            "Spain",
            "Sri-Lanka",
            "--test-events",
            "Bolivia",
        ]
    )

    assert summary["strategy"] == "event_isolated"
    assert summary["epochs_completed"] == 1
    assert "test" in summary["test_evaluation"]

    exp_dir = Path(summary["experiment_dir"])
    ckpt_dir = Path(summary["checkpoint_dir"])
    assert (exp_dir / "split_manifest.json").exists()
    assert (exp_dir / "test_evaluation.json").exists()
    best_ckpt = ckpt_dir / "best_model.pt"
    assert best_ckpt.exists()

    # Load independent predictor directly from checkpoint and run tiled GeoTIFF inference
    predictor = FloodSegmentationPredictor.from_checkpoint(
        best_ckpt, use_amp=torch.cuda.is_available()
    )

    test_scene = tmp_path / "scene_with_nan.tif"
    _write_synthetic_s1(test_scene, 512, 512, with_nan_corner=True)
    prob_out = tmp_path / "outputs" / "prob.tif"
    mask_out = tmp_path / "outputs" / "mask.tif"

    res = predictor.predict_geotiff(
        test_scene,
        prob_output_path=prob_out,
        mask_output_path=mask_out,
        tile_size=256,
        stride=192,
    )
    assert res.height == 512
    assert res.width == 512
    assert res.valid_pixel_count == (512 * 512 - 32 * 32)
    assert prob_out.exists()
    assert mask_out.exists()

    with rasterio.open(test_scene) as src_in, rasterio.open(prob_out) as src_p, rasterio.open(
        mask_out
    ) as src_m:
        assert src_p.crs == src_in.crs
        assert src_m.crs == src_in.crs
        assert src_p.transform == src_in.transform
        assert src_m.transform == src_in.transform

        p_arr = src_p.read(1)
        m_arr = src_m.read(1)
        # NaN corner must preserve NaN in prob map and MASK_NODATA_VALUE (255) in mask
        assert np.all(np.isnan(p_arr[:32, :32]))
        assert np.all(m_arr[:32, :32] == MASK_NODATA_VALUE)
        # Valid area probabilities must be in [0, 1] and binary mask in {0, 1}
        assert np.all(np.isfinite(p_arr[32:, 32:]))
        assert np.all((p_arr[32:, 32:] >= 0.0) & (p_arr[32:, 32:] <= 1.0))
        assert set(np.unique(m_arr[32:, 32:]).tolist()).issubset({0, 1})

    # Verify non-power-of-2 smaller scene geometry alignment
    small_scene = tmp_path / "small_scene.tif"
    _write_synthetic_s1(small_scene, 180, 210, with_nan_corner=False)
    small_mask = tmp_path / "outputs" / "small_mask.tif"
    small_res = predictor.predict_geotiff(
        small_scene, mask_output_path=small_mask, tile_size=128, stride=96
    )
    assert small_res.height == 180
    assert small_res.width == 210
    with rasterio.open(small_mask) as dst_s:
        assert dst_s.shape == (180, 210)

    # Check test_evaluation.json parses as clean JSON
    eval_data = json.loads((exp_dir / "test_evaluation.json").read_text(encoding="utf-8"))
    assert eval_data["test"]["metrics"]["valid_pixels"] > 0
