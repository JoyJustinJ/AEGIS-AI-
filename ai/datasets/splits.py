"""
ai/datasets/splits.py

Event-isolated (out-of-event) and official benchmark partitioning for Sen1Floods11 v1.1.
Enforces AGENTS.md Rule 4 (spatial/temporal out-of-event holdouts) and Rule 3 (reproducibility),
and computes leakage-free training-split-only SAR normalization statistics.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

# Canonical chip prefix -> GeoJSON event mapping
PREFIX_TO_EVENT: dict[str, str] = {
    "Bolivia": "Bolivia",
    "Colombia": "Colombia",
    "Ghana": "Ghana",
    "India": "India",
    "Mekong": "Cambodia",
    "Nigeria": "Nigeria",
    "Pakistan": "Pakistan",
    "Paraguay": "Paraguay",
    "Somalia": "Somalia",
    "Spain": "Spain",
    "Sri-Lanka": "Sri-Lanka",
    "USA": "USA",
}

OFFICIAL_SPLIT_FILES: dict[str, str] = {
    "train": "flood_train_data.csv",
    "val": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
    "bolivia_holdout": "flood_bolivia_data.csv",
}


@dataclass(frozen=True)
class SplitRecord:
    """Single chip reference with verified file paths and event provenance."""

    chip_id: str
    event: str
    s1_path: Path
    label_path: Path
    jrc_path: Path

    def to_dict(self, relative_to: Path | None = None) -> dict[str, str]:
        """Serialize record to JSON-friendly dictionary."""
        if relative_to is not None:
            root = relative_to.resolve()
            return {
                "chip_id": self.chip_id,
                "event": self.event,
                "s1_path": self.s1_path.resolve().relative_to(root).as_posix(),
                "label_path": self.label_path.resolve().relative_to(root).as_posix(),
                "jrc_path": self.jrc_path.resolve().relative_to(root).as_posix(),
            }
        return {
            "chip_id": self.chip_id,
            "event": self.event,
            "s1_path": str(self.s1_path),
            "label_path": str(self.label_path),
            "jrc_path": str(self.jrc_path),
        }

    @classmethod
    def from_dict(cls, data: dict[str, str], root_dir: Path | None = None) -> SplitRecord:
        """Deserialize SplitRecord, resolving relative paths against root_dir if given."""
        base = root_dir.resolve() if root_dir is not None else None

        def _res(p_str: str) -> Path:
            p = Path(p_str)
            if base is not None and not p.is_absolute():
                return (base / p).resolve()
            return p.resolve()

        return cls(
            chip_id=data["chip_id"],
            event=data["event"],
            s1_path=_res(data["s1_path"]),
            label_path=_res(data["label_path"]),
            jrc_path=_res(data["jrc_path"]),
        )


@dataclass(frozen=True)
class NormalizationStats:
    """Training-split-only empirical SAR channel normalization statistics (VV, VH)."""

    vv_mean: float
    vv_std: float
    vh_mean: float
    vh_std: float
    valid_pixel_count: int
    source_split: str
    all_nan_chips: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Convert normalization stats to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormalizationStats:
        """Reconstruct NormalizationStats from dictionary."""
        return cls(
            vv_mean=float(data["vv_mean"]),
            vv_std=float(data["vv_std"]),
            vh_mean=float(data["vh_mean"]),
            vh_std=float(data["vh_std"]),
            valid_pixel_count=int(data["valid_pixel_count"]),
            source_split=str(data["source_split"]),
            all_nan_chips=tuple(data.get("all_nan_chips", ())),
        )


@dataclass(frozen=True)
class DatasetSplitManifest:
    """Complete dataset partition manifest with split records and training SAR stats."""

    strategy: str
    sen1floods11_root: Path
    splits: dict[str, list[SplitRecord]]
    train_sar_stats: NormalizationStats | None = None

    def validate_event_isolation(self, split_a: str, split_b: str) -> set[str]:
        """Return any flood events shared between split_a and split_b."""
        events_a = {r.event for r in self.splits.get(split_a, [])}
        events_b = {r.event for r in self.splits.get(split_b, [])}
        return events_a & events_b

    def to_dict(self) -> dict[str, Any]:
        """Serialize split manifest to JSON-ready structure using relative paths."""
        return {
            "strategy": self.strategy,
            "sen1floods11_root": str(self.sen1floods11_root),
            "splits": {
                k: [r.to_dict(relative_to=self.sen1floods11_root) for r in v]
                for k, v in self.splits.items()
            },
            "split_counts": {k: len(v) for k, v in self.splits.items()},
            "split_events": {
                k: sorted({r.event for r in v}) for k, v in self.splits.items()
            },
            "train_sar_stats": (
                self.train_sar_stats.to_dict() if self.train_sar_stats is not None else None
            ),
        }


def resolve_event_from_chip_id(chip_id: str) -> str:
    """Extract canonical event name from chip_id prefix (including Mekong -> Cambodia)."""
    prefix = chip_id.split("_")[0]
    if prefix not in PREFIX_TO_EVENT:
        raise ValueError(f"Unknown Sen1Floods11 event prefix '{prefix}' in chip_id '{chip_id}'")
    return PREFIX_TO_EVENT[prefix]


def _make_split_record(sen1floods11_root: Path, chip_id: str) -> SplitRecord:
    """Build and verify existence of S1, Label, and JRC raster paths for a chip."""
    hand_dir = sen1floods11_root / "data" / "flood_events" / "HandLabeled"
    s1_path = hand_dir / "S1Hand" / f"{chip_id}_S1Hand.tif"
    label_path = hand_dir / "LabelHand" / f"{chip_id}_LabelHand.tif"
    jrc_path = hand_dir / "JRCWaterHand" / f"{chip_id}_JRCWaterHand.tif"

    for p in (s1_path, label_path, jrc_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required chip file for '{chip_id}': {p}")

    return SplitRecord(
        chip_id=chip_id,
        event=resolve_event_from_chip_id(chip_id),
        s1_path=s1_path,
        label_path=label_path,
        jrc_path=jrc_path,
    )


def load_official_splits(sen1floods11_root: Path) -> DatasetSplitManifest:
    """
    Parse official Sen1Floods11 split CSVs (train, val, test, bolivia_holdout).
    Note: The official train/val/test CSVs contain overlapping events; use
    build_event_isolated_splits() for strict out-of-event evaluation (AGENTS.md Rule 4).
    """
    splits_dir = sen1floods11_root / "splits" / "flood_handlabeled"
    if not splits_dir.exists():
        raise FileNotFoundError(f"Official splits directory missing: {splits_dir}")

    splits: dict[str, list[SplitRecord]] = {}
    seen_chips: set[str] = set()

    for split_name, csv_name in OFFICIAL_SPLIT_FILES.items():
        csv_path = splits_dir / csv_name
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing official split CSV: {csv_path}")

        records: list[SplitRecord] = []
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.reader(f)
            for row_idx, row in enumerate(reader, 1):
                if len(row) != 2:
                    raise ValueError(f"Invalid row column count in {csv_name}:{row_idx}")
                s1_file, lbl_file = row[0].strip(), row[1].strip()
                if not s1_file.endswith("_S1Hand.tif") or not lbl_file.endswith("_LabelHand.tif"):
                    raise ValueError(f"Unexpected filenames in {csv_name}:{row_idx}: {row}")
                chip_id = s1_file[: -len("_S1Hand.tif")]
                if chip_id != lbl_file[: -len("_LabelHand.tif")]:
                    raise ValueError(f"S1/Label base mismatch in {csv_name}:{row_idx}")
                if chip_id in seen_chips:
                    raise ValueError(f"Duplicate chip_id across official splits: {chip_id}")
                seen_chips.add(chip_id)
                records.append(_make_split_record(sen1floods11_root, chip_id))

        splits[split_name] = records

    return DatasetSplitManifest(
        strategy="official",
        sen1floods11_root=sen1floods11_root.resolve(),
        splits=splits,
    )


def build_event_isolated_splits(
    sen1floods11_root: Path,
    val_events: Sequence[str] = ("Spain", "Sri-Lanka"),
    test_events: Sequence[str] = ("Bolivia",),
) -> DatasetSplitManifest:
    """
    Construct strictly event-isolated train/val/test splits across all verified chips.
    Guarantees zero flood-event overlap between train, val, and test partitions
    in compliance with AGENTS.md Rule 4.
    """
    val_set = set(val_events)
    test_set = set(test_events)
    if not val_set:
        raise ValueError("val_events cannot be empty")
    if not test_set:
        raise ValueError("test_events cannot be empty")
    overlap = val_set & test_set
    if overlap:
        raise ValueError(f"Validation and test events cannot overlap: {overlap}")

    official = load_official_splits(sen1floods11_root)
    all_records: list[SplitRecord] = []
    for rec_list in official.splits.values():
        all_records.extend(rec_list)

    available_events = {r.event for r in all_records}
    missing_val = val_set - available_events
    missing_test = test_set - available_events
    if missing_val:
        raise ValueError(f"Requested val_events not found in dataset: {missing_val}")
    if missing_test:
        raise ValueError(f"Requested test_events not found in dataset: {missing_test}")

    train_records: list[SplitRecord] = []
    val_records: list[SplitRecord] = []
    test_records: list[SplitRecord] = []

    for rec in sorted(all_records, key=lambda r: r.chip_id):
        if rec.event in test_set:
            test_records.append(rec)
        elif rec.event in val_set:
            val_records.append(rec)
        else:
            train_records.append(rec)

    if not train_records:
        raise ValueError("No training chips remain after reserving val_events and test_events")

    manifest = DatasetSplitManifest(
        strategy="event_isolated",
        sen1floods11_root=sen1floods11_root.resolve(),
        splits={
            "train": train_records,
            "val": val_records,
            "test": test_records,
        },
    )

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = manifest.validate_event_isolation(a, b)
        if shared:
            raise AssertionError(f"Event leakage detected between {a} and {b}: {shared}")

    return manifest


def compute_split_sar_stats(
    records: Sequence[SplitRecord],
    source_split: str = "train",
) -> NormalizationStats:
    """
    Compute exact float64 streaming mean and standard deviation for VV and VH bands
    strictly over finite, unmasked pixels in the supplied split (typically 'train' only).
    Prevents val/test distribution leakage and handles all-NaN SAR chips safely.
    """
    if not records:
        raise ValueError("Cannot compute SAR statistics over an empty record list")

    count = 0
    vv_mean = 0.0
    vv_m2 = 0.0
    vh_mean = 0.0
    vh_m2 = 0.0
    all_nan_chips: list[str] = []

    for rec in records:
        with rasterio.open(rec.s1_path) as src:
            vv = src.read(1)
            vh = src.read(2)
            m1 = src.read_masks(1)
            m2 = src.read_masks(2)
            valid = np.isfinite(vv) & np.isfinite(vh) & (m1 > 0) & (m2 > 0)
            if src.nodata is not None and not (
                isinstance(src.nodata, float) and math.isnan(src.nodata)
            ):
                valid &= (vv != src.nodata) & (vh != src.nodata)

        if not np.any(valid):
            all_nan_chips.append(rec.chip_id)
            continue

        vv_vals = vv[valid].astype(np.float64)
        vh_vals = vh[valid].astype(np.float64)
        n_b = int(vv_vals.size)

        vv_mb = float(np.mean(vv_vals))
        vv_m2b = float(np.sum((vv_vals - vv_mb) ** 2))

        vh_mb = float(np.mean(vh_vals))
        vh_m2b = float(np.sum((vh_vals - vh_mb) ** 2))

        if count == 0:
            count = n_b
            vv_mean = vv_mb
            vv_m2 = vv_m2b
            vh_mean = vh_mb
            vh_m2 = vh_m2b
        else:
            total_n = count + n_b
            delta_vv = vv_mb - vv_mean
            vv_mean += delta_vv * n_b / total_n
            vv_m2 += vv_m2b + (delta_vv**2) * (count * n_b / total_n)

            delta_vh = vh_mb - vh_mean
            vh_mean += delta_vh * n_b / total_n
            vh_m2 += vh_m2b + (delta_vh**2) * (count * n_b / total_n)

            count = total_n

    if count == 0:
        raise ValueError(f"No valid finite SAR pixels found in split '{source_split}'")

    vv_std = math.sqrt(vv_m2 / count)
    vh_std = math.sqrt(vh_m2 / count)

    return NormalizationStats(
        vv_mean=vv_mean,
        vv_std=vv_std,
        vh_mean=vh_mean,
        vh_std=vh_std,
        valid_pixel_count=count,
        source_split=source_split,
        all_nan_chips=tuple(all_nan_chips),
    )


def save_split_manifest(manifest: DatasetSplitManifest, output_path: Path) -> Path:
    """Atomically write DatasetSplitManifest to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(manifest.to_dict(), f, indent=2, allow_nan=False)
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return output_path


def load_split_manifest(
    manifest_path: Path, sen1floods11_root: Path | None = None
) -> DatasetSplitManifest:
    """Load DatasetSplitManifest from JSON, resolving relative chip paths against root."""
    with open(manifest_path, encoding="utf-8") as f:
        raw = json.load(f)

    root = (
        sen1floods11_root.resolve()
        if sen1floods11_root is not None
        else Path(raw["sen1floods11_root"]).resolve()
    )

    splits: dict[str, list[SplitRecord]] = {}
    for split_name, items in raw["splits"].items():
        splits[split_name] = [SplitRecord.from_dict(it, root_dir=root) for it in items]

    stats_raw = raw.get("train_sar_stats")
    stats = NormalizationStats.from_dict(stats_raw) if stats_raw is not None else None

    return DatasetSplitManifest(
        strategy=str(raw["strategy"]),
        sen1floods11_root=root,
        splits=splits,
        train_sar_stats=stats,
    )
