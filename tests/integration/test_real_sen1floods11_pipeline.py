"""
tests/integration/test_real_sen1floods11_pipeline.py

Read-only integration tests verifying ai/datasets/ against the actual local
Sen1Floods11 v1.1 dataset (when present at C:\\AEGIS-DATA\\raw\\sen1floods11).
"""

from __future__ import annotations

import pytest
import torch

from ai.datasets import (
    DataPaths,
    Sen1Floods11SARDataset,
    build_event_isolated_splits,
    compute_split_sar_stats,
    create_dataloader,
)

REAL_DATA_ROOT = DataPaths.from_env().sen1floods11_raw_dir


@pytest.mark.skipif(
    not (REAL_DATA_ROOT / "audit" / "verification_report.json").exists(),
    reason="Real Sen1Floods11 v1.1 dataset not downloaded in external storage",
)
def test_real_event_isolated_splits_stats_and_anomalous_chips():
    """Verify real 446-chip partitioning, train-only SAR stats, and anomaly handling."""
    manifest = build_event_isolated_splits(
        REAL_DATA_ROOT, val_events=("Spain", "Sri-Lanka"), test_events=("Bolivia",)
    )
    assert len(manifest.splits["train"]) == 359
    assert len(manifest.splits["val"]) == 72
    assert len(manifest.splits["test"]) == 15

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert manifest.validate_event_isolation(a, b) == set()

    # Compute training-split-only normalization stats
    stats = compute_split_sar_stats(manifest.splits["train"], source_split="train")
    assert stats.all_nan_chips == ("Paraguay_34417",)
    assert stats.valid_pixel_count > 90_000_000
    assert -20.0 < stats.vv_mean < -5.0
    assert 1.0 < stats.vv_std < 10.0

    # Verify Ghana_24858 and Paraguay_34417 load cleanly with zero NaNs
    anomalous = [
        r for r in manifest.splits["train"] if r.chip_id in ("Ghana_24858", "Paraguay_34417")
    ]
    assert len(anomalous) == 2

    eval_ds = Sen1Floods11SARDataset(anomalous, mode="eval", tile_size=None, norm_stats=stats)
    loader = create_dataloader(
        eval_ds, batch_size=2, shuffle=False, num_workers=0, pin_memory=False
    )
    batch = next(iter(loader))

    assert torch.isfinite(batch["image"]).all()
    ghana_idx = batch["chip_id"].index("Ghana_24858")
    para_idx = batch["chip_id"].index("Paraguay_34417")

    # Ghana_24858 must retain its non-water class 0 pixels (261,660 on real chip)
    assert int(torch.sum(batch["label"][ghana_idx] == 0)) > 200_000
    # Paraguay_34417 has 0 finite SAR pixels -> all ignored (-1)
    assert torch.all(batch["label"][para_idx] == -1)
