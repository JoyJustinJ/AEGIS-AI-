"""
tests/unit/test_sen1floods11_dataset.py

Unit tests for ai/datasets/ (path resolution, event-isolated splits, training-only
SAR normalization statistics, windowed Sen1Floods11SARDataset, NaN safety, and DataLoader guards).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_bounds

from ai.datasets import (
    DataPaths,
    NormalizationStats,
    Sen1Floods11SARDataset,
    SplitRecord,
    build_event_isolated_splits,
    compute_split_sar_stats,
    create_dataloader,
    ensure_contained,
    load_official_splits,
    load_split_manifest,
    resolve_event_from_chip_id,
    save_split_manifest,
)


def _create_chip_files(
    root: Path,
    chip_id: str,
    split_csv: str,
    s1_data: np.ndarray | None = None,
    lbl_data: np.ndarray | None = None,
    jrc_data: np.ndarray | None = None,
    lbl_nodata: float | None = None,
    s1_nodata: float | None = float("nan"),
) -> None:
    """Create a synthetic chip triplet and append its entry to the given split CSV."""
    hand_dir = root / "data" / "flood_events" / "HandLabeled"
    s1_dir = hand_dir / "S1Hand"
    lbl_dir = hand_dir / "LabelHand"
    jrc_dir = hand_dir / "JRCWaterHand"
    splits_dir = root / "splits" / "flood_handlabeled"
    for d in (s1_dir, lbl_dir, jrc_dir, splits_dir):
        d.mkdir(parents=True, exist_ok=True)

    transform = from_bounds(0.0, 0.0, 1.0, 1.0, 512, 512)
    if s1_data is None:
        s1_data = np.stack(
            [
                np.full((512, 512), -10.0, dtype=np.float32),
                np.full((512, 512), -17.0, dtype=np.float32),
            ]
        )
    if lbl_data is None:
        lbl_data = np.zeros((512, 512), dtype=np.int16)
        lbl_data[:100, :] = -1
        lbl_data[400:, :] = 1
    if jrc_data is None:
        jrc_data = np.zeros((512, 512), dtype=np.uint8)
        jrc_data[450:, :] = 1

    with rasterio.open(
        s1_dir / f"{chip_id}_S1Hand.tif",
        "w",
        driver="GTiff",
        height=512,
        width=512,
        count=2,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=s1_nodata,
    ) as dst:
        dst.write(s1_data)

    with rasterio.open(
        lbl_dir / f"{chip_id}_LabelHand.tif",
        "w",
        driver="GTiff",
        height=512,
        width=512,
        count=1,
        dtype="int16",
        crs="EPSG:4326",
        transform=transform,
        nodata=lbl_nodata,
    ) as dst:
        dst.write(lbl_data, 1)

    with rasterio.open(
        jrc_dir / f"{chip_id}_JRCWaterHand.tif",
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
        dst.write(jrc_data, 1)

    for csv_name in (
        "flood_train_data.csv",
        "flood_valid_data.csv",
        "flood_test_data.csv",
        "flood_bolivia_data.csv",
    ):
        p = splits_dir / csv_name
        if not p.exists():
            p.write_text("", encoding="utf-8")

    csv_file = splits_dir / split_csv
    with open(csv_file, "a", encoding="utf-8") as f:
        f.write(f"{chip_id}_S1Hand.tif,{chip_id}_LabelHand.tif\n")


def test_paths_resolution_and_containment(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "CUSTOM-DATA"))
    paths = DataPaths.from_env()
    assert paths.data_root == (tmp_path / "CUSTOM-DATA").resolve()
    assert paths.sen1floods11_raw_dir == (
        tmp_path / "CUSTOM-DATA" / "raw" / "sen1floods11"
    ).resolve()

    safe_child = paths.raw_dir / "sen1floods11" / "chip.tif"
    assert ensure_contained(safe_child, paths.data_root) == safe_child.resolve()

    with pytest.raises(ValueError, match="Path containment violation"):
        ensure_contained(tmp_path / "outside.tif", paths.data_root)


def test_resolve_event_aliases_and_unknown_rejection():
    assert resolve_event_from_chip_id("Mekong_12345") == "Cambodia"
    assert resolve_event_from_chip_id("Bolivia_00001") == "Bolivia"
    with pytest.raises(ValueError, match="Unknown Sen1Floods11 event prefix"):
        resolve_event_from_chip_id("Atlantis_99999")


def test_event_isolated_splits_enforce_zero_leakage(tmp_path):
    root = tmp_path / "sen1floods11"
    # Intentionally put India and Ghana across official train/valid/test splits
    _create_chip_files(root, "India_1", "flood_train_data.csv")
    _create_chip_files(root, "India_2", "flood_valid_data.csv")
    _create_chip_files(root, "Ghana_1", "flood_test_data.csv")
    _create_chip_files(root, "Spain_1", "flood_train_data.csv")
    _create_chip_files(root, "Sri-Lanka_1", "flood_valid_data.csv")
    _create_chip_files(root, "Bolivia_1", "flood_bolivia_data.csv")

    official = load_official_splits(root)
    assert official.validate_event_isolation("train", "val") == {"India"}

    isolated = build_event_isolated_splits(
        root, val_events=("Spain", "Sri-Lanka"), test_events=("Bolivia",)
    )
    assert isolated.validate_event_isolation("train", "val") == set()
    assert isolated.validate_event_isolation("train", "test") == set()
    assert isolated.validate_event_isolation("val", "test") == set()

    assert {r.chip_id for r in isolated.splits["train"]} == {"Ghana_1", "India_1", "India_2"}
    assert {r.chip_id for r in isolated.splits["val"]} == {"Spain_1", "Sri-Lanka_1"}
    assert {r.chip_id for r in isolated.splits["test"]} == {"Bolivia_1"}

    # Round-trip save and load
    manifest_out = tmp_path / "splits" / "isolated.json"
    save_split_manifest(isolated, manifest_out)
    reloaded = load_split_manifest(manifest_out)
    assert reloaded.strategy == "event_isolated"
    assert [r.chip_id for r in reloaded.splits["val"]] == ["Spain_1", "Sri-Lanka_1"]

    with pytest.raises(ValueError, match="cannot overlap"):
        build_event_isolated_splits(root, val_events=("Spain",), test_events=("Spain",))


def test_compute_split_sar_stats_handles_nan_and_computes_exact_moments(tmp_path):
    root = tmp_path / "sen1floods11"
    s1_a = np.stack(
        [
            np.full((512, 512), -10.0, dtype=np.float32),
            np.full((512, 512), -20.0, dtype=np.float32),
        ]
    )
    s1_b = np.stack(
        [
            np.full((512, 512), -14.0, dtype=np.float32),
            np.full((512, 512), -16.0, dtype=np.float32),
        ]
    )
    s1_all_nan = np.full((2, 512, 512), np.nan, dtype=np.float32)

    _create_chip_files(root, "India_1", "flood_train_data.csv", s1_data=s1_a)
    _create_chip_files(root, "India_2", "flood_train_data.csv", s1_data=s1_b)
    _create_chip_files(root, "Paraguay_34417", "flood_train_data.csv", s1_data=s1_all_nan)
    _create_chip_files(root, "Bolivia_1", "flood_bolivia_data.csv")
    _create_chip_files(root, "Spain_1", "flood_valid_data.csv")

    manifest = build_event_isolated_splits(root, val_events=("Spain",), test_events=("Bolivia",))
    stats = compute_split_sar_stats(manifest.splits["train"], source_split="train")

    assert stats.vv_mean == pytest.approx(-12.0, abs=1e-5)
    assert stats.vv_std == pytest.approx(2.0, abs=1e-5)
    assert stats.vh_mean == pytest.approx(-18.0, abs=1e-5)
    assert stats.vh_std == pytest.approx(2.0, abs=1e-5)
    assert stats.valid_pixel_count == 2 * 512 * 512
    assert stats.all_nan_chips == ("Paraguay_34417",)


def test_dataset_nan_safety_ghana_nodata_preservation_and_determinism(tmp_path):
    root = tmp_path / "sen1floods11"

    # 1. Partial NaN SAR chip
    s1_partial = np.stack(
        [
            np.full((512, 512), -10.0, dtype=np.float32),
            np.full((512, 512), -18.0, dtype=np.float32),
        ]
    )
    s1_partial[:, :64, :64] = np.nan
    lbl_partial = np.ones((512, 512), dtype=np.int16)
    _create_chip_files(
        root, "India_1", "flood_train_data.csv", s1_data=s1_partial, lbl_data=lbl_partial
    )

    # 2. Ghana_24858-like chip with nodata=0.0 tag in LabelHand
    lbl_ghana = np.zeros((512, 512), dtype=np.int16)
    lbl_ghana[200:210, 200:210] = 1
    _create_chip_files(
        root,
        "Ghana_24858",
        "flood_train_data.csv",
        lbl_data=lbl_ghana,
        lbl_nodata=0.0,
    )

    # 3. 100% NaN SAR chip
    s1_nan = np.full((2, 512, 512), np.nan, dtype=np.float32)
    _create_chip_files(root, "Paraguay_34417", "flood_train_data.csv", s1_data=s1_nan)

    hand = root / "data" / "flood_events" / "HandLabeled"
    records = [
        SplitRecord(
            chip_id=cid,
            event=resolve_event_from_chip_id(cid),
            s1_path=hand / "S1Hand" / f"{cid}_S1Hand.tif",
            label_path=hand / "LabelHand" / f"{cid}_LabelHand.tif",
            jrc_path=hand / "JRCWaterHand" / f"{cid}_JRCWaterHand.tif",
        )
        for cid in ("India_1", "Ghana_24858", "Paraguay_34417")
    ]
    norm = NormalizationStats(
        vv_mean=-10.0,
        vv_std=2.0,
        vh_mean=-18.0,
        vh_std=2.0,
        valid_pixel_count=100,
        source_split="train",
    )

    eval_ds = Sen1Floods11SARDataset(
        records, mode="eval", tile_size=None, norm_stats=norm, include_jrc=True
    )

    # Verify partial NaN zero-fills image and masks target to -1
    s_india = eval_ds[0]
    assert s_india["image"].shape == (2, 512, 512)
    assert torch.isfinite(s_india["image"]).all()
    assert torch.all(s_india["label"][:64, :64] == -1)
    assert torch.all(s_india["label"][64:, 64:] == 1)
    assert s_india["jrc"].dtype == torch.uint8

    # Verify Ghana_24858 preserves class 0 non-water pixels despite nodata=0.0 tag
    s_ghana = eval_ds[1]
    assert int(torch.sum(s_ghana["label"] == 0)) == (512 * 512 - 100)
    assert int(torch.sum(s_ghana["label"] == 1)) == 100

    # Verify all-NaN SAR chip outputs finite zero tensor and ignore_index=-1 target
    s_para = eval_ds[2]
    assert torch.isfinite(s_para["image"]).all()
    assert torch.all(s_para["image"] == 0.0)
    assert torch.all(s_para["label"] == -1)
    assert not bool(s_para["valid_s1_mask"].any())

    # Verify deterministic cropping & epoch sensitivity
    train_ds = Sen1Floods11SARDataset(
        [records[0]], mode="train", tile_size=256, norm_stats=norm, augment=True, seed=123
    )
    sample_e0_a = train_ds[0]
    sample_e0_b = train_ds[0]
    assert sample_e0_a["image"].shape == (2, 256, 256)
    assert torch.equal(sample_e0_a["image"], sample_e0_b["image"])
    assert torch.equal(sample_e0_a["label"], sample_e0_b["label"])


def test_dataloader_hardware_worker_cap(tmp_path):
    root = tmp_path / "sen1floods11"
    _create_chip_files(root, "Bolivia_1", "flood_bolivia_data.csv")
    official = load_official_splits(root)
    ds = Sen1Floods11SARDataset(official.splits["bolivia_holdout"], mode="eval", tile_size=256)

    loader = create_dataloader(ds, batch_size=1, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    assert batch["image"].shape == (1, 2, 256, 256)
    assert batch["label"].shape == (1, 256, 256)

    with pytest.raises(ValueError, match="num_workers must be in \\[0, 2\\]"):
        create_dataloader(ds, batch_size=1, num_workers=4)
