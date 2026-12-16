"""AEGIS AI — Datasets, Tile Loaders, and Spatial Partitioning."""

from ai.datasets.paths import DataPaths, ensure_contained, get_default_data_root
from ai.datasets.sen1floods11 import Sen1Floods11SARDataset, create_dataloader, seed_worker
from ai.datasets.splits import (
    OFFICIAL_SPLIT_FILES,
    PREFIX_TO_EVENT,
    DatasetSplitManifest,
    NormalizationStats,
    SplitRecord,
    build_event_isolated_splits,
    compute_split_sar_stats,
    load_official_splits,
    load_split_manifest,
    resolve_event_from_chip_id,
    save_split_manifest,
)

__all__ = [
    "DataPaths",
    "DatasetSplitManifest",
    "NormalizationStats",
    "OFFICIAL_SPLIT_FILES",
    "PREFIX_TO_EVENT",
    "Sen1Floods11SARDataset",
    "SplitRecord",
    "build_event_isolated_splits",
    "compute_split_sar_stats",
    "create_dataloader",
    "ensure_contained",
    "get_default_data_root",
    "load_official_splits",
    "load_split_manifest",
    "resolve_event_from_chip_id",
    "save_split_manifest",
    "seed_worker",
]
