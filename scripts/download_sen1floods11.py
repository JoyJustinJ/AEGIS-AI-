"""
scripts/download_sen1floods11.py

AEGIS AI — Sen1Floods11 v1.1 Controlled Acquisition Pipeline
Implements:
- Strict path component and object name validation
- Secure, resolved path containment checks rejecting symlink/traversal escapes
- Exact manifest validation: approved prefixes, canonical split names, counts, sizes, checksums
- Provenance tracking: retains name, size, md5Hash, crc32c, mediaLink, generation, and contentType
- URL-encoded pagination query parameters
- Resumable HTTP Range downloads with rigorous anchored Content-Range parsing
- Generation matching header enforcement (x-goog-if-generation-match)
- Safe response closure in try/finally blocks
- Bounded retries with exponential backoff and jitter
- Castagnoli CRC32C and MD5 cryptographic integrity verification
- Atomic promotion from temporary .part files
- Lean gcs_manifest.json artifact generation
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import random
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

GCS_BUCKET = "sen1floods11"
GCS_API_BASE = f"https://storage.googleapis.com/storage/v1/b/{GCS_BUCKET}/o"

TARGET_PREFIXES = [
    "v1.1/data/flood_events/HandLabeled/S1Hand/",
    "v1.1/data/flood_events/HandLabeled/LabelHand/",
    "v1.1/data/flood_events/HandLabeled/JRCWaterHand/",
    "v1.1/splits/flood_handlabeled/",
]
TARGET_EXACT_FILES = [
    "v1.1/Sen1Floods11_Metadata.geojson",
]

EXPECTED_SPLIT_FILENAMES = {
    "v1.1/splits/flood_handlabeled/flood_bolivia_data.csv",
    "v1.1/splits/flood_handlabeled/flood_train_data.csv",
    "v1.1/splits/flood_handlabeled/flood_valid_data.csv",
    "v1.1/splits/flood_handlabeled/flood_test_data.csv",
}

# Expected component counts and byte sizes (verified from GCS bucket inventory)
EXPECTED_COMPONENTS = {
    "S1Hand": {
        "prefix": "v1.1/data/flood_events/HandLabeled/S1Hand/",
        "count": 446,
        "size": 729495935,
    },
    "LabelHand": {
        "prefix": "v1.1/data/flood_events/HandLabeled/LabelHand/",
        "count": 446,
        "size": 2553880,
    },
    "JRCWaterHand": {
        "prefix": "v1.1/data/flood_events/HandLabeled/JRCWaterHand/",
        "count": 446,
        "size": 515103,
    },
    "splits": {"prefix": "v1.1/splits/flood_handlabeled/", "count": 4, "size": 24070},
    "metadata": {"prefix": "v1.1/Sen1Floods11_Metadata.geojson", "count": 1, "size": 14092},
}

CHUNK_SIZE = 1024 * 1024  # 1 MiB chunk
MAX_RETRIES = 5
BASE_BACKOFF = float(os.environ.get("AEGIS_BACKOFF", "1.0"))

# Precompute Castagnoli CRC32C lookup table (polynomial 0x1EDC6F41, reversed 0x82F63B78)
CRC32C_POLY = 0x82F63B78
CRC32C_TABLE = []
for i in range(256):
    crc = i
    for _ in range(8):
        crc = (crc >> 1) ^ CRC32C_POLY if (crc & 1) else (crc >> 1)
    CRC32C_TABLE.append(crc)


def get_default_target_root() -> Path:
    """Return the platform-aware default external data directory."""
    if platform.system() == "Linux":
        return Path("/mnt/c/AEGIS-DATA/raw/sen1floods11")
    return Path(r"C:\AEGIS-DATA\raw\sen1floods11")


def get_authorized_base_dir() -> Path:
    """Return the authorized external storage root boundary."""
    if platform.system() == "Linux":
        return Path("/mnt/c/AEGIS-DATA")
    return Path(r"C:\AEGIS-DATA")


def validate_object_name(name: str, check_approved_prefix: bool = True) -> None:
    """
    Validate a GCS object name against directory traversal, absolute paths,
    control characters, backslashes, empty components, and non-approved prefixes.
    """
    if not isinstance(name, str):
        raise TypeError(f"Object name must be a string, got {type(name).__name__}")

    if not name or name.strip() == "":
        raise ValueError("Object name cannot be empty")

    # Reject null bytes and control characters (ASCII < 32 or DEL 127)
    for ch in name:
        code = ord(ch)
        if code < 32 or code == 127:
            raise ValueError(
                f"Unsafe object name contains control character (ASCII {code}): {repr(name)}"
            )

    # Reject backslashes
    if "\\" in name:
        raise ValueError(f"Unsafe object name contains backslash: {repr(name)}")

    # Reject leading or trailing slashes
    if name.startswith("/"):
        raise ValueError(f"Unsafe object name starts with leading slash: {repr(name)}")
    if name.endswith("/"):
        raise ValueError(f"Unsafe object name ends with trailing slash: {repr(name)}")

    # Split into path components and strictly validate each component
    components = name.split("/")
    for comp in components:
        if comp == "":
            raise ValueError(f"Unsafe object name contains empty path component: {repr(name)}")
        if comp == "." or comp == "..":
            raise ValueError(
                f"Unsafe object name: path traversal component '{comp}' in {repr(name)}"
            )

    # Reject Windows drive letters / colon syntax (e.g. C:, D:)
    if ":" in name:
        raise ValueError(f"Unsafe object name contains colon: {repr(name)}")

    # Enforce approved component prefixes
    if check_approved_prefix:
        is_approved = any(name.startswith(p) for p in TARGET_PREFIXES) or (
            name in TARGET_EXACT_FILES
        )
        if not is_approved:
            raise ValueError(f"Object name does not match any approved prefix: {repr(name)}")


def validate_target_root(target_root: Path | None = None) -> Path:
    """
    Validate target_root using resolved, path-aware containment checks.
    Rejects relative paths, paths outside AEGIS-DATA, and symlink escapes.
    """
    env_path = os.environ.get("AEGIS_DATA_RAW")
    if target_root is None:
        target_root = Path(env_path) if env_path else get_default_target_root()

    if not target_root.is_absolute():
        raise ValueError(f"Target root must be an absolute path, got: {target_root}")

    auth_base = get_authorized_base_dir().resolve()
    resolved_target = target_root.resolve()

    try:
        resolved_target.relative_to(auth_base)
    except ValueError as err:
        raise ValueError(
            f"Security violation: Target path {target_root} (resolved to {resolved_target}) "
            f"is outside the authorized storage boundary {auth_base}."
        ) from err

    return target_root


def validate_destination_path(dest_file: Path, target_root: Path) -> Path:
    """
    Ensure every constructed file destination is strictly contained within target_root.
    Protects against directory traversal and symlink escapes.
    """
    resolved_root = target_root.resolve()
    resolved_dest = dest_file.resolve()

    try:
        resolved_dest.relative_to(resolved_root)
    except ValueError as err:
        raise ValueError(
            f"Security violation: Destination file {dest_file} (resolved to {resolved_dest}) "
            f"escapes target root {resolved_root}."
        ) from err

    return dest_file


def compute_crc32c_b64(file_path: Path) -> str:
    """Compute Castagnoli CRC32C of a file, returning big-endian 4-byte base64 string."""
    crc = 0xFFFFFFFF
    with open(file_path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            for b in chunk:
                crc = CRC32C_TABLE[(crc ^ b) & 0xFF] ^ (crc >> 8)
    crc ^= 0xFFFFFFFF
    return base64.b64encode(struct.pack(">I", crc)).decode("ascii")


def compute_md5_b64(file_path: Path) -> str:
    """Compute MD5 of a file, returning base64 encoded string."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            hasher.update(chunk)
    return base64.b64encode(hasher.digest()).decode("ascii")


def verify_file_integrity(
    file_path: Path,
    expected_size: int,
    expected_md5: str | None = None,
    expected_crc32c: str | None = None,
) -> bool:
    """
    Verify complete integrity of a local file against GCS metadata.
    1. Checks exact byte size
    2. Checks Castagnoli CRC32C if provided
    3. Checks MD5 hash if provided
    """
    if not file_path.exists():
        return False

    actual_size = file_path.stat().st_size
    if actual_size != expected_size:
        return False

    if expected_crc32c:
        actual_crc32c = compute_crc32c_b64(file_path)
        if actual_crc32c != expected_crc32c:
            return False

    if expected_md5:
        actual_md5 = compute_md5_b64(file_path)
        if actual_md5 != expected_md5:
            return False

    return True


def _parse_gcs_api_item(item: dict[str, Any]) -> dict[str, Any]:
    """
    Normalize a raw GCS Storage JSON API v1 object resource at the HTTP boundary.
    GCS encodes int64 'size' as a decimal JSON string; convert digit-only strings to int
    while leaving non-string / malformed values to strict manifest validation.
    """
    if not isinstance(item, dict):
        raise TypeError(f"GCS API item must be a dictionary, got {type(item).__name__}")
    normalized = dict(item)
    raw_size = normalized.get("size")
    if isinstance(raw_size, str):
        stripped = raw_size.strip()
        if not stripped.isdigit():
            raise ValueError(
                f"Malformed GCS API string size '{raw_size}' for {normalized.get('name')}"
            )
        normalized["size"] = int(stripped)
    return normalized


def fetch_remote_manifest(opener: Any | None = None) -> list[dict[str, Any]]:
    """
    Query GCS Storage JSON API for all objects under TARGET_PREFIXES and TARGET_EXACT_FILES.
    Handles pagination with URL-encoded query parameters.
    Normalizes GCS int64 string-encoded 'size' fields at the API ingestion boundary.
    Rejects unsafe object names, path traversals, and duplicate objects.
    Validates manifest component counts, sizes, hashes, and canonical split filenames.
    Retains generation and contentType for comprehensive provenance tracking.
    """
    raw_items: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    url_open_fn = opener.open if opener else urllib.request.urlopen

    for prefix in TARGET_PREFIXES:
        page_token = None
        while True:
            params = {"prefix": prefix}
            if page_token:
                params["pageToken"] = page_token
            query_str = urllib.parse.urlencode(params)
            url = f"{GCS_API_BASE}?{query_str}"

            with url_open_fn(url, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            for item in data.get("items", []):
                if not item["name"].endswith("/"):
                    name = item["name"]
                    if name in seen_names:
                        raise ValueError(f"Duplicate object detected in GCS query: {name}")
                    seen_names.add(name)
                    raw_items.append(_parse_gcs_api_item(item))

            page_token = data.get("nextPageToken")
            if not page_token:
                break

    for exact_file in TARGET_EXACT_FILES:
        url = f"{GCS_API_BASE}/{urllib.parse.quote(exact_file, safe='')}"
        with url_open_fn(url, timeout=30) as resp:
            item = json.loads(resp.read().decode("utf-8"))
            name = item["name"]
            if name in seen_names:
                raise ValueError(f"Duplicate object detected in GCS query: {name}")
            seen_names.add(name)
            raw_items.append(_parse_gcs_api_item(item))

    return validate_manifest_components(raw_items)


def validate_manifest_item(item: dict[str, Any]) -> dict[str, Any]:
    """
    Strictly validate a manifest or download item:
    - Verifies item is a dict with required fields:
      name, size, mediaLink, md5Hash, crc32c, generation
    - Validates object name against approved prefixes and exact files
    - Enforces size is a genuine non-negative int (rejecting bool, float, str)
    - Validates mediaLink is a non-empty string
    - Validates md5Hash using strict base64 decoding and 16-byte length check
    - Validates crc32c using strict base64 decoding and 4-byte length check
    - Validates generation is present, non-boolean, and integer/numeric string
    """
    if not isinstance(item, dict):
        raise TypeError(f"Manifest entry must be a dictionary, got {type(item).__name__}")

    name = item.get("name")
    if not name:
        raise ValueError("Manifest item missing required 'name' field")

    validate_object_name(name, check_approved_prefix=True)

    if "size" not in item:
        raise ValueError(f"Manifest item missing required 'size': {name}")
    raw_size = item["size"]
    if type(raw_size) is not int:
        raise TypeError(
            f"Manifest item 'size' must be a genuine non-negative integer, "
            f"got {type(raw_size).__name__}: {name}"
        )
    if raw_size < 0:
        raise ValueError(f"Manifest item 'size' cannot be negative: {raw_size} in {name}")

    if "mediaLink" not in item or not isinstance(item["mediaLink"], str) or not item["mediaLink"]:
        raise ValueError(f"Manifest item missing required 'mediaLink': {name}")
    media_link = item["mediaLink"]

    if "md5Hash" not in item or not isinstance(item["md5Hash"], str) or not item["md5Hash"]:
        raise ValueError(f"Manifest item missing required 'md5Hash': {name}")
    try:
        decoded_md5 = base64.b64decode(item["md5Hash"], validate=True)
    except Exception as err:
        raise ValueError(f"Malformed md5Hash base64 for {name}: {err}") from err
    if len(decoded_md5) != 16:
        raise ValueError(
            f"Invalid md5Hash decoded digest length ({len(decoded_md5)} != 16) for {name}"
        )

    if "crc32c" not in item or not isinstance(item["crc32c"], str) or not item["crc32c"]:
        raise ValueError(f"Manifest item missing required 'crc32c': {name}")
    try:
        decoded_crc = base64.b64decode(item["crc32c"], validate=True)
    except Exception as err:
        raise ValueError(f"Malformed crc32c base64 for {name}: {err}") from err
    if len(decoded_crc) != 4:
        raise ValueError(
            f"Invalid crc32c decoded digest length ({len(decoded_crc)} != 4) for {name}"
        )

    if "generation" not in item or item["generation"] is None:
        raise ValueError(f"Manifest item missing required 'generation': {name}")
    raw_gen = item["generation"]
    if type(raw_gen) is not int and type(raw_gen) is not str:
        raise TypeError(
            f"Manifest generation must be int or str, got {type(raw_gen).__name__}: {name}"
        )
    gen_str = str(raw_gen).strip()
    if not gen_str.isdigit():
        raise ValueError(f"Malformed generation value '{raw_gen}' for {name}")

    return {
        "name": name,
        "size": raw_size,
        "md5Hash": item["md5Hash"],
        "crc32c": item["crc32c"],
        "mediaLink": media_link,
        "generation": gen_str,
        "contentType": item.get("contentType"),
    }


def validate_manifest_components(raw_manifest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Strictly validate item metadata, object names, types, sizes, hashes, generations,
    counts and aggregate byte sizes by component. Returns normalized lean manifest.
    """
    if not isinstance(raw_manifest, list):
        raise TypeError(f"Manifest must be a list, got {type(raw_manifest).__name__}")

    component_stats = {
        "S1Hand": {"count": 0, "size": 0},
        "LabelHand": {"count": 0, "size": 0},
        "JRCWaterHand": {"count": 0, "size": 0},
        "splits": {"count": 0, "size": 0},
        "metadata": {"count": 0, "size": 0},
    }

    seen_names: set[str] = set()
    observed_split_names: set[str] = set()

    lean_manifest: list[dict[str, Any]] = []

    for raw_item in raw_manifest:
        item = validate_manifest_item(raw_item)
        name = item["name"]
        size = item["size"]

        if name in seen_names:
            raise ValueError(f"Duplicate item in manifest: {name}")
        seen_names.add(name)

        # Tally components and track splits
        if name.startswith("v1.1/data/flood_events/HandLabeled/S1Hand/"):
            component_stats["S1Hand"]["count"] += 1
            component_stats["S1Hand"]["size"] += size
        elif name.startswith("v1.1/data/flood_events/HandLabeled/LabelHand/"):
            component_stats["LabelHand"]["count"] += 1
            component_stats["LabelHand"]["size"] += size
        elif name.startswith("v1.1/data/flood_events/HandLabeled/JRCWaterHand/"):
            component_stats["JRCWaterHand"]["count"] += 1
            component_stats["JRCWaterHand"]["size"] += size
        elif name.startswith("v1.1/splits/flood_handlabeled/"):
            component_stats["splits"]["count"] += 1
            component_stats["splits"]["size"] += size
            observed_split_names.add(name)
        elif name == "v1.1/Sen1Floods11_Metadata.geojson":
            component_stats["metadata"]["count"] += 1
            component_stats["metadata"]["size"] += size

        lean_manifest.append(item)

    # Validate canonical split filenames
    if observed_split_names != EXPECTED_SPLIT_FILENAMES:
        raise ValueError(
            f"Split files in manifest do not match canonical set: "
            f"expected {EXPECTED_SPLIT_FILENAMES}, got {observed_split_names}"
        )

    for comp, exp in EXPECTED_COMPONENTS.items():
        actual = component_stats[comp]
        if actual["count"] != exp["count"] or actual["size"] != exp["size"]:
            raise ValueError(
                f"Manifest component mismatch for '{comp}': expected count={exp['count']}, "
                f"size={exp['size']}; got count={actual['count']}, size={actual['size']}"
            )

    return lean_manifest


def download_single_object(
    item: dict[str, Any],
    target_root: Path,
    opener: Any | None = None,
    base_backoff: float | None = None,
) -> dict[str, Any]:
    """
    Download a single GCS object with robust HTTP Range handling, status code validation,
    bounded retries, path containment checks, and atomic promotion.
    Returns per-object acquisition audit dict.
    """
    validated_item = validate_manifest_item(item)
    name = validated_item["name"]
    expected_size = validated_item["size"]
    expected_md5 = validated_item["md5Hash"]
    expected_crc32c = validated_item["crc32c"]
    generation = validated_item["generation"]
    media_url = validated_item["mediaLink"]

    rel_path = Path(name)
    if rel_path.parts[0] == "v1.1":
        clean_rel_path = Path(*rel_path.parts[1:])
    else:
        clean_rel_path = rel_path

    dest_file = target_root / clean_rel_path
    validate_destination_path(dest_file, target_root)

    part_file = dest_file.with_suffix(dest_file.suffix + ".part")
    dest_file.parent.mkdir(parents=True, exist_ok=True)

    # 1. Skip if destination file already exists and passes full cryptographic verification
    if verify_file_integrity(dest_file, expected_size, expected_md5, expected_crc32c):
        return {
            "name": name,
            "status": "ALREADY_VERIFIED",
            "size": expected_size,
            "path": dest_file.relative_to(target_root).as_posix(),
        }

    url_open_fn = opener.open if opener else urllib.request.urlopen
    effective_backoff = base_backoff if base_backoff is not None else BASE_BACKOFF

    for attempt in range(1, MAX_RETRIES + 1):
        resp = None
        try:
            start_offset = 0
            if part_file.exists():
                curr_size = part_file.stat().st_size
                if 0 < curr_size < expected_size:
                    start_offset = curr_size
                elif curr_size >= expected_size:
                    part_file.unlink()

            req = urllib.request.Request(media_url)
            if generation:
                req.add_header("x-goog-if-generation-match", str(generation))

            if start_offset > 0:
                req.add_header("Range", f"bytes={start_offset}-")

            resp = url_open_fn(req, timeout=60)
            status_code = getattr(resp, "status", getattr(resp, "code", 200))

            if start_offset > 0:
                if status_code == 200:
                    mode = "wb"
                    expected_incoming_bytes = expected_size
                elif status_code == 206:
                    content_range = resp.headers.get("Content-Range", "").strip()
                    # Anchored regex matching exact syntax bytes START-END/TOTAL
                    match = re.match(r"^bytes\s+(\d+)-(\d+)/(\d+)$", content_range)
                    if not match:
                        part_file.unlink(missing_ok=True)
                        raise ValueError(f"Malformed Content-Range header: {content_range}")

                    range_start = int(match.group(1))
                    range_end = int(match.group(2))
                    range_total = int(match.group(3))

                    if range_start != start_offset:
                        part_file.unlink(missing_ok=True)
                        raise ValueError(
                            f"Content-Range start mismatch: "
                            f"requested {start_offset}, got {range_start}"
                        )
                    if range_total != expected_size:
                        part_file.unlink(missing_ok=True)
                        raise ValueError(
                            f"Content-Range total mismatch: "
                            f"expected {expected_size}, got {range_total}"
                        )
                    if range_end != (expected_size - 1):
                        part_file.unlink(missing_ok=True)
                        raise ValueError(
                            f"Content-Range end mismatch: "
                            f"expected {expected_size - 1}, got {range_end}"
                        )

                    mode = "ab"
                    expected_incoming_bytes = expected_size - start_offset
                else:
                    raise OSError(f"Unexpected HTTP status {status_code} for range request")
            else:
                if status_code != 200:
                    raise OSError(f"Unexpected HTTP status {status_code} for initial request")
                mode = "wb"
                expected_incoming_bytes = expected_size

            bytes_received = 0
            with open(part_file, mode) as f:
                while chunk := resp.read(CHUNK_SIZE):
                    f.write(chunk)
                    bytes_received += len(chunk)

            if bytes_received != expected_incoming_bytes:
                if part_file.stat().st_size > expected_size:
                    part_file.unlink()
                raise OSError(
                    f"Byte count mismatch: expected {expected_incoming_bytes} bytes, "
                    f"received {bytes_received}"
                )

            if part_file.stat().st_size != expected_size:
                raise OSError(
                    f"Final part size mismatch: expected {expected_size}, "
                    f"got {part_file.stat().st_size}"
                )

            if not verify_file_integrity(part_file, expected_size, expected_md5, expected_crc32c):
                part_file.unlink()
                raise OSError(f"Integrity check failed for {part_file.name}. Corrupt file purged.")

            os.replace(part_file, dest_file)
            return {
                "name": name,
                "status": "DOWNLOADED_AND_VERIFIED",
                "size": expected_size,
                "path": dest_file.relative_to(target_root).as_posix(),
                "attempts": attempt,
            }

        except Exception as e:
            if attempt == MAX_RETRIES:
                raise OSError(f"Failed to acquire {name} after {MAX_RETRIES} attempts: {e}") from e
            if effective_backoff > 0:
                sleep_time = effective_backoff * (2 ** (attempt - 1)) + random.uniform(0.01, 0.05)
                time.sleep(sleep_time)
        finally:
            if resp is not None and hasattr(resp, "close"):
                resp.close()

    raise OSError(f"Exhausted retries for {name}")


def run_acquisition(target_root: Path | None = None) -> None:
    """Execute complete controlled acquisition and write gcs_manifest.json."""
    validated_root = validate_target_root(target_root)
    validated_root.mkdir(parents=True, exist_ok=True)
    audit_dir = validated_root / "audit"
    validate_destination_path(audit_dir, validated_root)
    audit_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching remote manifest from gs://{GCS_BUCKET}...")
    manifest = fetch_remote_manifest()
    if len(manifest) != 1343:
        raise ValueError(f"Expected 1,343 items in manifest, found {len(manifest)}")

    manifest_path = audit_dir / "gcs_manifest.json"
    validate_destination_path(manifest_path, validated_root)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Persisted lean manifest to {manifest_path} ({len(manifest)} items)")

    print("Starting acquisition of 1,343 approved Sen1Floods11 v1.1 objects...")
    total_bytes = sum(item["size"] for item in manifest)
    print(f"Total payload size: {total_bytes:,} bytes (~{total_bytes / (1024 * 1024):.2f} MiB)")

    completed_bytes = 0
    acquisition_log = []
    for idx, item in enumerate(manifest, 1):
        name = item["name"]
        size = item["size"]
        print(f"[{idx}/1343] ({size:,} B) {name} ...", end="", flush=True)
        res = download_single_object(item, validated_root)
        acquisition_log.append(res)
        completed_bytes += size
        pct = (completed_bytes / total_bytes) * 100
        print(f" OK [{pct:.1f}%]")

    # Write acquisition log
    acq_log_path = audit_dir / "acquisition_log.json"
    with open(acq_log_path, "w", encoding="utf-8") as f:
        json.dump(acquisition_log, f, indent=2)

    print("\nAcquisition complete! All 1,343 items acquired and cryptographically verified.")


if __name__ == "__main__":
    run_acquisition()
