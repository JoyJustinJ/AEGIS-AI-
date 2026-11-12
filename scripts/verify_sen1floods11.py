"""
scripts/verify_sen1floods11.py

AEGIS AI — Comprehensive Sen1Floods11 v1.1 Dataset Audit & Profiler
Audits 100% of all 446 hand-labeled chips across S1Hand, LabelHand, and JRCWaterHand (1,338 rasters).
- Validates 12 GeoJSON metadata features (ID 1-12) and Colombia exception (val_chip=0).
- Validates event-to-chip mapping including Mekong <-> Cambodia alias.
- Performs 100% raster profile validation: shapes (512x512), band counts (S1:2, LBL:1, JRC:1),
  dtypes (float32, int16/int32, uint8), CRS, transforms, bounds, and NoData metadata consistency.
- Evaluates raster validity masks via rasterio.read_masks() and numerical NoData checks.
- Computes streaming SAR backscatter statistics over all valid, finite, masked pixels without unevidenced dB assumptions.
- Implements bounded histogram percentile tracking with exact handling of underflow/overflow/empty data and right-edge boundary closure.
- Generates 6 verification audit artifacts (plus validates 1 downloader artifact: gcs_manifest.json).
- Implements strict 6-class event leakage taxonomy preventing misclassification of contaminated holdouts.
- Tracks written artifacts dynamically and ensures any exception marks status as FAILED with unreached checks explicitly labeled.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
import os
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import rasterio

# Canonical event aliases: GeoJSON location name <-> Chip filename prefix
GEOJSON_TO_PREFIX = {
    "Bolivia": "Bolivia",
    "Colombia": "Colombia",  # 0 hand-labeled chips in splits
    "Ghana": "Ghana",
    "India": "India",
    "Cambodia": "Mekong",  # Prefix Mekong maps to Cambodia
    "Nigeria": "Nigeria",
    "Pakistan": "Pakistan",
    "Paraguay": "Paraguay",
    "Somalia": "Somalia",
    "Spain": "Spain",
    "Sri-Lanka": "Sri-Lanka",
    "USA": "USA",
}
PREFIX_TO_GEOJSON = {v: k for k, v in GEOJSON_TO_PREFIX.items()}

EXPECTED_METADATA_LOCATIONS = {
    1: "Bolivia",
    2: "Ghana",
    3: "India",
    4: "Cambodia",
    5: "Nigeria",
    6: "Pakistan",
    7: "Paraguay",
    8: "Somalia",
    9: "Spain",
    10: "Sri-Lanka",
    11: "USA",
    12: "Colombia",
}


def get_default_data_root() -> Path:
    """Return platform-aware default external data directory."""
    if platform.system() == "Linux":
        return Path("/mnt/c/AEGIS-DATA/raw/sen1floods11")
    return Path(r"C:\AEGIS-DATA\raw\sen1floods11")


def get_authorized_base_dir() -> Path:
    """Return the authorized external storage root boundary."""
    if platform.system() == "Linux":
        return Path("/mnt/c/AEGIS-DATA")
    return Path(r"C:\AEGIS-DATA")


def validate_data_root(data_root: Optional[Path] = None) -> Path:
    """
    Validate data_root using resolved, path-aware containment checks.
    Rejects relative paths, paths outside AEGIS-DATA, and symlink escapes.
    """
    env_path = os.environ.get("AEGIS_DATA_RAW")
    if data_root is None:
        data_root = Path(env_path) if env_path else get_default_data_root()

    if not data_root.is_absolute():
        raise ValueError(f"Data root must be an absolute path: {data_root}")

    auth_base = get_authorized_base_dir().resolve()
    resolved_root = data_root.resolve()

    try:
        resolved_root.relative_to(auth_base)
    except ValueError:
        raise ValueError(
            f"Security violation: Target data root {data_root} (resolved to {resolved_root}) "
            f"is outside the authorized storage boundary {auth_base}."
        )

    return data_root


def validate_contained_path(file_path: Path, data_root: Path) -> Path:
    """
    Verify that an input or output path strictly resides within the validated data_root.
    Protects against directory traversal and symlink escapes.
    """
    resolved_root = data_root.resolve()
    resolved_file = file_path.resolve()

    try:
        resolved_file.relative_to(resolved_root)
    except ValueError:
        raise ValueError(
            f"Security violation: File path {file_path} (resolved to {resolved_file}) "
            f"escapes data root {resolved_root}."
        )
    return file_path


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            hasher.update(chunk)
    return hasher.hexdigest()


def classify_event_leakage(bolivia_cnt: int, train_cnt: int, valid_cnt: int, test_cnt: int) -> str:
    """
    Classify event partition status using the strict 6-class disaster intelligence taxonomy.
    Guarantees that an event present in both Bolivia holdout and random splits is never classified as clean or isolated.
    """
    active_random = sum(1 for c in (train_cnt, valid_cnt, test_cnt) if c > 0)
    if bolivia_cnt > 0 and active_random == 0:
        return "Clean Geographic Holdout"
    if bolivia_cnt > 0 and active_random > 0:
        return "Geographic Holdout Contaminated by Random-Split Overlap"
    if bolivia_cnt == 0 and active_random == 3:
        return "Tri-Split Overlap (Present in Train, Valid, and Test)"
    if bolivia_cnt == 0 and active_random == 2:
        return "Bi-Split Partial Overlap"
    if bolivia_cnt == 0 and active_random == 1:
        return "Single Random Partition"
    return "Other Unexpected Combination"


class StreamingBandStats:
    """
    Computes exact streaming min, max, mean, and variance (Welford's algorithm)
    and histogram-based percentiles across all valid pixels without decimation.
    Bin resolution: 0.01 step spanning -60.0 to +30.0 (9,000 bins).
    
    Percentile Convention:
    - Uses nearest rank index: k = ceil(P/100 * N) - 1 (0-indexed rank).
    - If rank falls below histogram range (underflow), returns None with explicit bounded status.
    - If rank falls above histogram range (overflow), returns None with explicit bounded status.
    - Right-edge inclusive: Values exactly equal to bin_max are included in the final bin.
    - Strictly filters non-finite values (NaN, Inf) inside update().
    """

    def __init__(self, name: str, bin_min: float = -60.0, bin_max: float = 30.0, bin_step: float = 0.01):
        self.name = name
        self.bin_min = bin_min
        self.bin_max = bin_max
        self.bin_step = bin_step
        self.num_bins = int(round((bin_max - bin_min) / bin_step))
        self.hist = np.zeros(self.num_bins, dtype=np.int64)

        self.count = 0
        self.min_val = float("inf")
        self.max_val = float("-inf")
        self.mean = 0.0
        self.M2 = 0.0
        self.underflow_count = 0
        self.overflow_count = 0

    def update(self, arr: np.ndarray) -> None:
        """Update streaming statistics with valid finite values."""
        flat = arr.ravel()
        # Strictly filter non-finite values
        finite_mask = np.isfinite(flat)
        valid_flat = flat[finite_mask]

        if valid_flat.size == 0:
            return

        c_min = float(np.min(valid_flat))
        c_max = float(np.max(valid_flat))
        if c_min < self.min_val:
            self.min_val = c_min
        if c_max > self.max_val:
            self.max_val = c_max

        # Welford batch update
        n_b = valid_flat.size
        mean_b = float(np.mean(valid_flat))
        m2_b = float(np.sum((valid_flat - mean_b) ** 2))

        if self.count == 0:
            self.count = n_b
            self.mean = mean_b
            self.M2 = m2_b
        else:
            delta = mean_b - self.mean
            total_n = self.count + n_b
            self.mean += delta * n_b / total_n
            self.M2 += m2_b + (delta ** 2) * (self.count * n_b / total_n)
            self.count = total_n

        # Histogram percentile tracking (right-edge inclusive for bin_max)
        bin_indices = np.floor((valid_flat - self.bin_min) / self.bin_step).astype(np.int64)
        
        # Include values exactly equal to bin_max in the last bin
        at_max = (valid_flat == self.bin_max)
        bin_indices[at_max] = self.num_bins - 1

        under = (bin_indices < 0)
        over = (bin_indices >= self.num_bins) & (~at_max)
        in_range = (~under) & (~over)

        self.underflow_count += int(np.sum(under))
        self.overflow_count += int(np.sum(over))
        np.add.at(self.hist, bin_indices[in_range], 1)

    def finalize(self) -> Dict[str, Any]:
        """Produce finalized metrics, safely handling empty arrays and bounds."""
        if self.count == 0:
            return {
                "valid_pixel_count": 0,
                "min_value": None,
                "max_value": None,
                "mean_value": None,
                "std_value": None,
                "percentiles": {
                    "p01": None,
                    "p05": None,
                    "p50": None,
                    "p95": None,
                    "p99": None,
                },
                "percentile_status": "EMPTY_DATA",
                "histogram_bounds": {
                    "bin_min": self.bin_min,
                    "bin_max": self.bin_max,
                    "underflow_pixels": 0,
                    "overflow_pixels": 0,
                },
            }

        std_val = math.sqrt(self.M2 / (self.count - 1)) if self.count > 1 else 0.0

        def get_percentile(p: float) -> Tuple[Optional[float], str]:
            # Nearest rank convention: rank index from 0 to count - 1
            rank = int(math.ceil((p / 100.0) * self.count)) - 1
            rank = max(0, min(rank, self.count - 1))

            if rank < self.underflow_count:
                return None, f"UNDERFLOW_BOUNDED (< {self.bin_min})"

            cumsum = np.cumsum(self.hist) + self.underflow_count
            if rank >= cumsum[-1]:
                return None, f"OVERFLOW_BOUNDED (> {self.bin_max})"

            idx = np.searchsorted(cumsum, rank, side="right")
            val = self.bin_min + (idx + 0.5) * self.bin_step
            return round(val, 2), "APPROXIMATE_HISTOGRAM_BIN"

        p01_val, p01_stat = get_percentile(1.0)
        p05_val, p05_stat = get_percentile(5.0)
        p50_val, p50_stat = get_percentile(50.0)
        p95_val, p95_stat = get_percentile(95.0)
        p99_val, p99_stat = get_percentile(99.0)

        return {
            "valid_pixel_count": int(self.count),
            "min_value": round(self.min_val, 4),
            "max_value": round(self.max_val, 4),
            "mean_value": round(self.mean, 4),
            "std_value": round(std_val, 4),
            "percentiles": {
                "p01": p01_val,
                "p05": p05_val,
                "p50": p50_val,
                "p95": p95_val,
                "p99": p99_val,
            },
            "percentile_status": {
                "p01": p01_stat,
                "p05": p05_stat,
                "p50": p50_stat,
                "p95": p95_stat,
                "p99": p99_stat,
            },
            "percentile_method": (
                "Approximate deterministic streaming histogram (bin width 0.01, range -60.0 to +30.0). "
                "Nearest-rank convention. Values falling in underflow/overflow bins return None with explicit bounded status."
            ),
            "histogram_bounds": {
                "bin_min": self.bin_min,
                "bin_max": self.bin_max,
                "underflow_pixels": int(self.underflow_count),
                "overflow_pixels": int(self.overflow_count),
            },
        }


def validate_geojson_metadata(
    meta_path: Path,
    expected_total_val_chips: int = 446,
) -> Dict[str, Any]:
    """
    Validate Sen1Floods11_Metadata.geojson features, IDs, types, and chip counts.
    Strictly verifies:
    - Top level is FeatureCollection with features list
    - Exactly 12 features representing total study regions
    - Unique integer IDs 1 to 12 (strictly rejecting booleans)
    - Non-negative chip counts for val_chip and train_chip
    - Finite numerical VH_thresh (rejecting booleans and inf/nan)
    - Required property names and types:
        location: str, ID: int, val_chip: int, train_chip: int,
        VH_thresh: (float, int), s1_date: str, orbit: str
    - Expected location names match IDs 1-12
    - Colombia (ID 12) exception: val_chip == 0 (all 534 chips are weakly labeled)
    - Cambodia (ID 4) presence and val_chip >= 0
    - Total val_chip sum equals expected_total_val_chips (default 446)
    """
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {meta_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"GeoJSON root must be a JSON object, got {type(data).__name__}")
    if data.get("type") != "FeatureCollection":
        raise ValueError(f"GeoJSON top-level type must be 'FeatureCollection', got '{data.get('type')}'")
    if "features" not in data or not isinstance(data["features"], list):
        raise ValueError("GeoJSON must contain a 'features' array")

    features = data["features"]
    if len(features) != 12:
        raise ValueError(f"Expected exactly 12 features in metadata GeoJSON, got {len(features)}")

    observed_ids: Set[int] = set()
    metadata_events: Dict[str, Dict[str, Any]] = {}
    total_val_chips = 0

    required_types = {
        "location": str,
        "ID": int,
        "val_chip": int,
        "train_chip": int,
        "s1_date": str,
        "orbit": str,
    }

    for feat in features:
        props = feat.get("properties", {})
        for prop_name, exp_type in required_types.items():
            if prop_name not in props:
                raise ValueError(f"Feature missing required property: '{prop_name}'")
            val = props[prop_name]
            # Strict rejection of boolean where int is required (bool is subclass of int)
            if exp_type is int and isinstance(val, bool):
                raise TypeError(f"Property '{prop_name}' must be integer, got bool: {val}")
            if not isinstance(val, exp_type):
                raise TypeError(
                    f"Property '{prop_name}' has invalid type {type(val).__name__}, expected {exp_type.__name__}"
                )

        if "VH_thresh" not in props:
            raise ValueError("Feature missing required property 'VH_thresh'")
        vh_val = props["VH_thresh"]
        if isinstance(vh_val, bool) or not isinstance(vh_val, (float, int)):
            raise TypeError(f"Property 'VH_thresh' must be float or int, got {type(vh_val).__name__}")
        if not math.isfinite(vh_val):
            raise ValueError(f"Property 'VH_thresh' must be finite, got {vh_val}")

        loc = props["location"]
        fid = props["ID"]
        val_chip = props["val_chip"]
        train_chip = props["train_chip"]

        if val_chip < 0:
            raise ValueError(f"Negative val_chip count for {loc}: {val_chip}")
        if train_chip < 0:
            raise ValueError(f"Negative train_chip count for {loc}: {train_chip}")

        if fid in observed_ids:
            raise ValueError(f"Duplicate feature ID detected in metadata: {fid}")
        observed_ids.add(fid)

        if fid not in EXPECTED_METADATA_LOCATIONS:
            raise ValueError(f"Unexpected feature ID {fid} in metadata (expected 1-12)")

        exp_loc = EXPECTED_METADATA_LOCATIONS[fid]
        if loc != exp_loc:
            raise ValueError(f"Location mismatch for ID {fid}: expected '{exp_loc}', got '{loc}'")

        metadata_events[loc] = {
            "ID": fid,
            "val_chip": val_chip,
            "train_chip": train_chip,
            "vh_thresh": vh_val,
        }
        total_val_chips += val_chip

    if observed_ids != set(range(1, 13)):
        raise ValueError(f"Feature IDs do not match expected range 1..12: {observed_ids}")

    # Validate Colombia exception
    colombia_meta = metadata_events.get("Colombia")
    if not colombia_meta or colombia_meta.get("val_chip") != 0:
        raise ValueError(f"Expected Colombia to have val_chip == 0, got: {colombia_meta}")

    # Validate Cambodia presence
    if "Cambodia" not in metadata_events:
        raise ValueError("Missing 'Cambodia' in GeoJSON metadata events")

    # Validate total hand-labeled chips
    if total_val_chips != expected_total_val_chips:
        raise ValueError(f"Sum of val_chip in metadata must be {expected_total_val_chips}, got {total_val_chips}")

    return metadata_events


def audit_splits(
    splits_dir: Path,
    expected_split_manifests: Optional[Dict[str, int]] = None,
) -> Tuple[Set[str], Dict[str, Dict[str, int]], List[Dict[str, str]]]:
    """
    Parse and strictly validate the 4 split manifests.
    Verifies schemas: no headers, 2 comma-separated columns, matching base IDs.
    Rejects any unexpected files in splits_dir.
    Returns set of all unique chip IDs, event distribution dictionary, and parsed records.
    """
    if expected_split_manifests is None:
        split_manifests = {
            "flood_bolivia_data.csv": 15,
            "flood_train_data.csv": 252,
            "flood_valid_data.csv": 89,
            "flood_test_data.csv": 90,
        }
    else:
        split_manifests = expected_split_manifests

    expected_total_chips = sum(split_manifests.values())

    # Verify no unexpected files in splits_dir
    for f in splits_dir.iterdir():
        if f.is_dir() or f.name not in split_manifests:
            raise ValueError(f"Unexpected file in splits directory: {f.name}")

    all_chips: Set[str] = set()
    event_counts: Dict[str, Dict[str, int]] = {}
    parsed_records: List[Dict[str, str]] = []

    for manifest_name, expected_count in split_manifests.items():
        csv_path = splits_dir / manifest_name
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing split CSV: {manifest_name}")

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            rows = [r for r in reader if r]

        if len(rows) != expected_count:
            raise ValueError(f"Manifest {manifest_name}: expected {expected_count} rows, got {len(rows)}")

        for row_idx, row in enumerate(rows, 1):
            if len(row) != 2:
                raise ValueError(f"{manifest_name} line {row_idx}: expected 2 columns, got {len(row)}")

            s1_filename, lbl_filename = row[0].strip(), row[1].strip()

            if not s1_filename.endswith("_S1Hand.tif"):
                raise ValueError(f"Malformed S1 filename '{s1_filename}' in {manifest_name}:{row_idx}")
            if not lbl_filename.endswith("_LabelHand.tif"):
                raise ValueError(f"Malformed Label filename '{lbl_filename}' in {manifest_name}:{row_idx}")

            s1_base = s1_filename[:-len("_S1Hand.tif")]
            lbl_base = lbl_filename[:-len("_LabelHand.tif")]

            if s1_base != lbl_base:
                raise ValueError(
                    f"Row mismatch in {manifest_name}:{row_idx} - S1 '{s1_base}' != Label '{lbl_base}'"
                )

            chip_id = s1_base
            if chip_id in all_chips:
                raise ValueError(f"Duplicate chip ID detected across split manifests: {chip_id}")
            all_chips.add(chip_id)

            prefix = chip_id.split("_")[0]
            if prefix not in PREFIX_TO_GEOJSON:
                raise ValueError(f"Unknown event prefix '{prefix}' in chip '{chip_id}'")
            geojson_event = PREFIX_TO_GEOJSON[prefix]

            if geojson_event not in event_counts:
                event_counts[geojson_event] = {m: 0 for m in split_manifests}
            event_counts[geojson_event][manifest_name] += 1

            parsed_records.append({
                "chip_id": chip_id,
                "split": manifest_name,
                "prefix": prefix,
                "event": geojson_event,
                "s1_file": s1_filename,
                "lbl_file": lbl_filename,
            })

    if len(all_chips) != expected_total_chips:
        raise ValueError(f"Expected {expected_total_chips} unique chips across splits, got {len(all_chips)}")

    return all_chips, event_counts, parsed_records


def run_full_raster_audit(
    data_root: Optional[Path] = None,
    expected_split_manifests: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Execute complete census on rasters and generate verification audit artifacts."""
    validated_root = validate_data_root(data_root)
    audit_dir = validated_root / "audit"
    validate_contained_path(audit_dir, validated_root)
    audit_dir.mkdir(parents=True, exist_ok=True)

    expected_chips_count = 446 if expected_split_manifests is None else sum(expected_split_manifests.values())

    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    check_results: Dict[str, Any] = {
        "metadata_validation": "UNREACHED",
        "split_manifests": "UNREACHED",
        "file_structure_and_counts": "UNREACHED",
        "raster_census_and_profiles": "UNREACHED",
        "artifacts_generation": "UNREACHED",
    }
    audit_errors: List[str] = []
    written_artifacts: List[str] = []
    overall_status = "FAILED"

    try:
        s1_dir = validated_root / "data" / "flood_events" / "HandLabeled" / "S1Hand"
        lbl_dir = validated_root / "data" / "flood_events" / "HandLabeled" / "LabelHand"
        jrc_dir = validated_root / "data" / "flood_events" / "HandLabeled" / "JRCWaterHand"
        splits_dir = validated_root / "splits" / "flood_handlabeled"
        meta_file = validated_root / "Sen1Floods11_Metadata.geojson"

        # Validate input directory paths are strictly contained
        for d in (s1_dir, lbl_dir, jrc_dir, splits_dir):
            validate_contained_path(d, validated_root)
            if not d.exists():
                raise FileNotFoundError(f"Required dataset directory missing: {d}")
        validate_contained_path(meta_file, validated_root)
        if not meta_file.exists():
            raise FileNotFoundError(f"Metadata file missing: {meta_file}")

        # Check for downloader manifest presence
        gcs_manifest_file = audit_dir / "gcs_manifest.json"
        validate_contained_path(gcs_manifest_file, validated_root)
        if not gcs_manifest_file.exists():
            raise FileNotFoundError(f"Downloader manifest missing: {gcs_manifest_file}")

        # 1. Validate GeoJSON Metadata
        metadata_events = validate_geojson_metadata(meta_file, expected_total_val_chips=expected_chips_count)
        check_results["metadata_validation"] = {
            "status": "PASSED",
            "total_metadata_events": len(metadata_events),
            "colombia_val_chips": metadata_events["Colombia"]["val_chip"],
        }

        # 2. Audit Split Manifests
        split_chips, event_counts, split_records = audit_splits(splits_dir, expected_split_manifests=expected_split_manifests)
        check_results["split_manifests"] = {
            "status": "PASSED",
            "unique_chips": len(split_chips),
            "manifest_counts": {k: sum(event_counts[e][k] for e in event_counts) for k in [
                "flood_bolivia_data.csv", "flood_train_data.csv", "flood_valid_data.csv", "flood_test_data.csv"
            ]},
        }

        # Validate that split chip counts match GeoJSON val_chip metadata
        for ev, counts in event_counts.items():
            tot_split_chips = sum(counts.values())
            exp_meta_chips = metadata_events[ev]["val_chip"]
            if tot_split_chips != exp_meta_chips:
                raise ValueError(
                    f"Mismatch between split manifests ({tot_split_chips}) and "
                    f"GeoJSON val_chip ({exp_meta_chips}) for event '{ev}'"
                )

        # 3. Inspect File Counts & Validate No Unexpected Files on Disk
        s1_files = []
        for f in s1_dir.iterdir():
            if f.is_dir() or not f.name.endswith("_S1Hand.tif"):
                raise ValueError(f"Unexpected file in S1Hand directory: {f.name}")
            s1_files.append(f)

        lbl_files = []
        for f in lbl_dir.iterdir():
            if f.is_dir() or not f.name.endswith("_LabelHand.tif"):
                raise ValueError(f"Unexpected file in LabelHand directory: {f.name}")
            lbl_files.append(f)

        jrc_files = []
        for f in jrc_dir.iterdir():
            if f.is_dir() or not f.name.endswith("_JRCWaterHand.tif"):
                raise ValueError(f"Unexpected file in JRCWaterHand directory: {f.name}")
            jrc_files.append(f)

        if len(s1_files) != expected_chips_count or len(lbl_files) != expected_chips_count or len(jrc_files) != expected_chips_count:
            raise ValueError(
                f"File count mismatch: expected {expected_chips_count}, got S1={len(s1_files)}, "
                f"Label={len(lbl_files)}, JRC={len(jrc_files)}"
            )

        disk_s1_chips = {f.name[:-len("_S1Hand.tif")] for f in s1_files}
        disk_lbl_chips = {f.name[:-len("_LabelHand.tif")] for f in lbl_files}
        disk_jrc_chips = {f.name[:-len("_JRCWaterHand.tif")] for f in jrc_files}

        if not (disk_s1_chips == disk_lbl_chips == disk_jrc_chips == split_chips):
            raise ValueError("1-to-1 chip ID alignment mismatch between files on disk and split manifests.")

        check_results["file_structure_and_counts"] = {
            "status": "PASSED",
            "matched_chips": len(disk_s1_chips),
        }

        # 4. 100% Census on Rasters & Profile Verification
        inventory_rows = []
        sha256_entries = []

        total_nodata_pixels = 0
        total_nonwater_pixels = 0
        total_water_pixels = 0
        jrc_unique_values: Set[int] = set()

        vv_stats = StreamingBandStats("VV")
        vh_stats = StreamingBandStats("VH")

        observed_s1_nodata = None
        observed_lbl_nodata = None
        observed_jrc_nodata = None

        print("Executing 100% census across all 446 chips (1,338 GeoTIFFs)...")

        for chip_id in sorted(list(disk_s1_chips)):
            s1_path = s1_dir / f"{chip_id}_S1Hand.tif"
            lbl_path = lbl_dir / f"{chip_id}_LabelHand.tif"
            jrc_path = jrc_dir / f"{chip_id}_JRCWaterHand.tif"

            validate_contained_path(s1_path, validated_root)
            validate_contained_path(lbl_path, validated_root)
            validate_contained_path(jrc_path, validated_root)

            sha256_entries.append((compute_sha256(s1_path), s1_path.relative_to(validated_root).as_posix()))
            sha256_entries.append((compute_sha256(lbl_path), lbl_path.relative_to(validated_root).as_posix()))
            sha256_entries.append((compute_sha256(jrc_path), jrc_path.relative_to(validated_root).as_posix()))

            with rasterio.open(s1_path) as src_s1, rasterio.open(lbl_path) as src_lbl, rasterio.open(jrc_path) as src_jrc:
                # Shape & Dimension
                if src_s1.shape != (512, 512) or src_lbl.shape != (512, 512) or src_jrc.shape != (512, 512):
                    raise ValueError(f"Shape error in chip {chip_id}: S1={src_s1.shape}, LBL={src_lbl.shape}, JRC={src_jrc.shape}")

                # Band counts & dtypes
                if src_s1.count != 2 or src_s1.dtypes != ("float32", "float32"):
                    raise ValueError(f"S1 band/dtype error in {s1_path.name}: count={src_s1.count}, dtypes={src_s1.dtypes}")
                if src_lbl.count != 1 or src_lbl.dtypes[0] not in ("int16", "int32"):
                    raise ValueError(f"Label band/dtype error in {lbl_path.name}: count={src_lbl.count}, dtypes={src_lbl.dtypes}")
                if src_jrc.count != 1 or src_jrc.dtypes[0] != "uint8":
                    raise ValueError(f"JRC band/dtype error in {jrc_path.name}: count={src_jrc.count}, dtypes={src_jrc.dtypes}")

                # CRS, transforms, bounds alignment
                if src_s1.crs is None or src_lbl.crs is None or src_jrc.crs is None:
                    raise ValueError(f"Missing CRS in chip {chip_id}")
                if not (src_s1.crs == src_lbl.crs == src_jrc.crs):
                    raise ValueError(f"CRS mismatch in chip {chip_id}: S1={src_s1.crs}, LBL={src_lbl.crs}, JRC={src_jrc.crs}")
                if not (src_s1.transform == src_lbl.transform == src_jrc.transform):
                    raise ValueError(f"Affine transform mismatch in chip {chip_id}")
                if not (src_s1.bounds == src_lbl.bounds == src_jrc.bounds):
                    raise ValueError(f"Bounding box mismatch in chip {chip_id}")

                # Consistency check for NoData metadata across all triplets
                if observed_s1_nodata is None:
                    observed_s1_nodata = src_s1.nodata
                elif src_s1.nodata != observed_s1_nodata:
                    raise ValueError(
                        f"Inconsistent S1 NoData metadata in {s1_path.name}: expected {observed_s1_nodata}, got {src_s1.nodata}"
                    )

                if observed_lbl_nodata is None:
                    observed_lbl_nodata = src_lbl.nodata
                elif src_lbl.nodata != observed_lbl_nodata:
                    raise ValueError(
                        f"Inconsistent Label NoData metadata in {lbl_path.name}: expected {observed_lbl_nodata}, got {src_lbl.nodata}"
                    )

                if observed_jrc_nodata is None:
                    observed_jrc_nodata = src_jrc.nodata
                elif src_jrc.nodata != observed_jrc_nodata:
                    raise ValueError(
                        f"Inconsistent JRC NoData metadata in {jrc_path.name}: expected {observed_jrc_nodata}, got {src_jrc.nodata}"
                    )

                s1_vv = src_s1.read(1)
                s1_vh = src_s1.read(2)
                lbl_data = src_lbl.read(1)
                jrc_data = src_jrc.read(1)

                # Read raster masks (0 indicates invalid/masked pixel, >0 indicates valid pixel)
                s1_mask_b1 = src_s1.read_masks(1)
                s1_mask_b2 = src_s1.read_masks(2)
                lbl_mask = src_lbl.read_masks(1)
                jrc_mask = src_jrc.read_masks(1)

                # Label semantics: must be strictly {-1, 0, 1}
                lbl_uniques = set(np.unique(lbl_data).tolist())
                if not lbl_uniques.issubset({-1, 0, 1}):
                    raise ValueError(f"Illegal values in {lbl_path.name}: {lbl_uniques}")

                # Rigorous label pixel accounting respecting rasterio masks:
                # Valid non-water: lbl_mask > 0 AND lbl_data == 0
                # Valid water: lbl_mask > 0 AND lbl_data == 1
                # NoData: lbl_mask == 0 OR lbl_data == -1
                is_valid_nonwater = (lbl_mask > 0) & (lbl_data == 0)
                is_valid_water = (lbl_mask > 0) & (lbl_data == 1)
                is_nodata = (lbl_mask == 0) | (lbl_data == -1)

                c_nonwater = int(np.sum(is_valid_nonwater))
                c_water = int(np.sum(is_valid_water))
                c_nodata = int(np.sum(is_nodata))

                if (c_nonwater + c_water + c_nodata) != 512 * 512:
                    raise ValueError(
                        f"Label pixel accounting mismatch for chip {chip_id}: "
                        f"water={c_water}, nonwater={c_nonwater}, nodata={c_nodata}, total={c_nonwater+c_water+c_nodata}"
                    )

                total_nodata_pixels += c_nodata
                total_nonwater_pixels += c_nonwater
                total_water_pixels += c_water

                # Inspect JRC observed values
                jrc_unique_values.update(np.unique(jrc_data).tolist())

                # Comprehensive SAR validity mask:
                # 1. Finite values (np.isfinite)
                # 2. S1 rasterio read_masks (> 0 indicates valid data)
                # 3. S1 metadata NoData (src_s1.nodata)
                # 4. Label ground-truth valid data (lbl_mask > 0 and lbl_data != -1)
                valid_mask = (
                    np.isfinite(s1_vv) & np.isfinite(s1_vh)
                    & (s1_mask_b1 > 0) & (s1_mask_b2 > 0)
                    & (lbl_mask > 0) & (lbl_data != -1)
                )
                if src_s1.nodata is not None:
                    valid_mask &= (s1_vv != src_s1.nodata) & (s1_vh != src_s1.nodata)

                # Update streaming stats over valid finite pixels
                if np.any(valid_mask):
                    vv_stats.update(s1_vv[valid_mask])
                    vh_stats.update(s1_vh[valid_mask])

                prefix = chip_id.split("_")[0]
                geojson_event = PREFIX_TO_GEOJSON.get(prefix, prefix)

                inventory_rows.append({
                    "chip_id": chip_id,
                    "event": geojson_event,
                    "crs": str(src_s1.crs),
                    "bounds_west": src_s1.bounds.left,
                    "bounds_south": src_s1.bounds.bottom,
                    "bounds_east": src_s1.bounds.right,
                    "bounds_north": src_s1.bounds.top,
                    "nodata_pixels": c_nodata,
                    "nonwater_pixels": c_nonwater,
                    "water_pixels": c_water,
                    "s1_file": s1_path.name,
                    "lbl_file": lbl_path.name,
                    "jrc_file": jrc_path.name,
                })

        for split_file in sorted(list(splits_dir.glob("*.csv"))):
            validate_contained_path(split_file, validated_root)
            sha256_entries.append((compute_sha256(split_file), split_file.relative_to(validated_root).as_posix()))
        sha256_entries.append((compute_sha256(meta_file), meta_file.relative_to(validated_root).as_posix()))

        total_pixels = expected_chips_count * 512 * 512
        valid_pixels = total_nonwater_pixels + total_water_pixels

        check_results["raster_census_and_profiles"] = {
            "status": "PASSED",
            "rasters_audited": expected_chips_count * 3,
            "total_pixels": total_pixels,
            "valid_pixels": valid_pixels,
            "water_fraction_of_valid": total_water_pixels / valid_pixels if valid_pixels > 0 else 0.0,
            "jrc_unique_values_observed": sorted(list(jrc_unique_values)),
            "s1_nodata_metadata": observed_s1_nodata,
            "label_nodata_metadata": observed_lbl_nodata,
            "jrc_nodata_metadata": observed_jrc_nodata,
        }

        # 5. Generate Verification Artifacts
        # Verification Artifact 1: checksums.sha256
        sha256_path = audit_dir / "checksums.sha256"
        validate_contained_path(sha256_path, validated_root)
        with open(sha256_path, "w", encoding="utf-8") as f:
            for digest, rel_p in sorted(sha256_entries):
                f.write(f"{digest}  {rel_p}\n")
        written_artifacts.append("audit/checksums.sha256")

        # Verification Artifact 2: raster_inventory.csv
        inventory_path = audit_dir / "raster_inventory.csv"
        validate_contained_path(inventory_path, validated_root)
        with open(inventory_path, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "chip_id", "event", "crs", "bounds_west", "bounds_south", "bounds_east", "bounds_north",
                "nodata_pixels", "nonwater_pixels", "water_pixels", "s1_file", "lbl_file", "jrc_file"
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(inventory_rows)
        written_artifacts.append("audit/raster_inventory.csv")

        # Verification Artifact 3: event_distribution.csv
        event_dist_path = audit_dir / "event_distribution.csv"
        validate_contained_path(event_dist_path, validated_root)
        with open(event_dist_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "event", "bolivia_holdout", "train", "valid", "test", "total_chips",
                "event_leakage_classification"
            ])
            for ev, counts in sorted(event_counts.items()):
                b_cnt = counts.get("flood_bolivia_data.csv", 0)
                tr_cnt = counts.get("flood_train_data.csv", 0)
                va_cnt = counts.get("flood_valid_data.csv", 0)
                te_cnt = counts.get("flood_test_data.csv", 0)
                tot = b_cnt + tr_cnt + va_cnt + te_cnt
                leakage_class = classify_event_leakage(b_cnt, tr_cnt, va_cnt, te_cnt)
                writer.writerow([ev, b_cnt, tr_cnt, va_cnt, te_cnt, tot, leakage_class])
        written_artifacts.append("audit/event_distribution.csv")

        # Verification Artifact 4: label_distribution.csv
        label_dist_path = audit_dir / "label_distribution.csv"
        validate_contained_path(label_dist_path, validated_root)
        with open(label_dist_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["category", "pixel_count", "percentage_of_total", "percentage_of_valid"])
            writer.writerow(["NoData (-1)", total_nodata_pixels, f"{total_nodata_pixels/total_pixels*100:.2f}%", "N/A"])
            writer.writerow([
                "Non-water (0)", total_nonwater_pixels,
                f"{total_nonwater_pixels/total_pixels*100:.2f}%",
                f"{total_nonwater_pixels/valid_pixels*100:.2f}%" if valid_pixels > 0 else "0.00%"
            ])
            writer.writerow([
                "Water (1)", total_water_pixels,
                f"{total_water_pixels/total_pixels*100:.2f}%",
                f"{total_water_pixels/valid_pixels*100:.2f}%" if valid_pixels > 0 else "0.00%"
            ])
            writer.writerow(["Total Pixels", total_pixels, "100.00%", "N/A"])
        written_artifacts.append("audit/label_distribution.csv")

        # Verification Artifact 5: sar_band_statistics.json
        sar_stats_data = {
            "band_1_VV": vv_stats.finalize(),
            "band_2_VH": vh_stats.finalize(),
            "value_representation_documentation": {
                "observed_dtype": "float32",
                "observed_nodata_metadata": str(observed_s1_nodata),
                "notes": "Statistics calculated over 100% of finite, non-NoData, non-masked pixels. Values represent raw backscatter intensity values as encoded in Sen1Floods11 v1.1 Float32 GeoTIFFs.",
            },
        }
        sar_stats_path = audit_dir / "sar_band_statistics.json"
        validate_contained_path(sar_stats_path, validated_root)
        with open(sar_stats_path, "w", encoding="utf-8") as f:
            json.dump(sar_stats_data, f, indent=2)
        written_artifacts.append("audit/sar_band_statistics.json")

        check_results["artifacts_generation"] = {
            "status": "PASSED",
            "written_artifacts": list(written_artifacts),
        }

        overall_status = "PASSED"

    except Exception as exc:
        overall_status = "FAILED"
        audit_errors.append(str(exc))

    # Verification Artifact 6: verification_report.json
    report_data = {
        "status": overall_status,
        "timestamp_utc": timestamp,
        "data_root": str(validated_root),
        "checks": check_results,
        "errors": audit_errors,
        "audit_artifacts_inventory": {
            "acquisition_artifacts": [
                "audit/gcs_manifest.json"
            ],
            "verification_artifacts": written_artifacts + ["audit/verification_report.json"],
        },
    }

    try:
        report_path = audit_dir / "verification_report.json"
        validate_contained_path(report_path, validated_root)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)
    except Exception as write_err:
        report_data["status"] = "FAILED"
        report_data["errors"].append(f"Fatal error writing verification report artifact: {write_err}")

    return report_data


if __name__ == "__main__":
    res = run_full_raster_audit()
    print(f"Audit completed with status: {res['status']}")
