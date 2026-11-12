"""
scripts/download_sen1floods11.py

AEGIS AI — Sen1Floods11 v1.1 Controlled Acquisition Pipeline
Implements:
- Secure, resolved path containment checks rejecting symlink/traversal escapes
- Validation of every individual destination file path
- Component-wise object count and size validation (S1Hand, LabelHand, JRCWaterHand, splits, metadata)
- Provenance tracking: retains name, size, md5Hash, crc32c, mediaLink, generation, and contentType
- URL-encoded pagination query parameters
- Resumable HTTP Range downloads with rigorous anchored Content-Range parsing
- Rejection and reset upon receiving HTTP 200 on range requests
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
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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

# Expected component counts and byte sizes (verified from GCS bucket inventory)
EXPECTED_COMPONENTS = {
    "S1Hand": {"prefix": "v1.1/data/flood_events/HandLabeled/S1Hand/", "count": 446, "size": 729495935},
    "LabelHand": {"prefix": "v1.1/data/flood_events/HandLabeled/LabelHand/", "count": 446, "size": 2553880},
    "JRCWaterHand": {"prefix": "v1.1/data/flood_events/HandLabeled/JRCWaterHand/", "count": 446, "size": 515103},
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


def validate_target_root(target_root: Optional[Path] = None) -> Path:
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
    except ValueError:
        raise ValueError(
            f"Security violation: Target path {target_root} (resolved to {resolved_target}) "
            f"is outside the authorized storage boundary {auth_base}."
        )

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
    except ValueError:
        raise ValueError(
            f"Security violation: Destination file {dest_file} (resolved to {resolved_dest}) "
            f"escapes target root {resolved_root}."
        )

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
    expected_md5: Optional[str] = None,
    expected_crc32c: Optional[str] = None,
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


def fetch_remote_manifest(opener: Optional[Any] = None) -> List[Dict[str, Any]]:
    """
    Query GCS Storage JSON API for all objects under TARGET_PREFIXES and TARGET_EXACT_FILES.
    Handles pagination with URL-encoded query parameters.
    Rejects unsafe object names, path traversals, and duplicate objects.
    Validates manifest component counts and sizes.
    Retains generation and contentType for comprehensive provenance tracking.
    """
    raw_items: List[Dict[str, Any]] = []
    seen_names: Set[str] = set()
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
                    raw_items.append(item)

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
            raw_items.append(item)

    lean_manifest: List[Dict[str, Any]] = []
    for item in raw_items:
        name = item.get("name")
        if not name:
            raise ValueError("GCS manifest item missing required 'name' field")

        # Reject path traversals, leading slashes, and backslashes
        if ".." in name or name.startswith("/") or "\\" in name:
            raise ValueError(f"Unsafe GCS object name detected: {name}")

        is_approved = any(name.startswith(p) for p in TARGET_PREFIXES) or (name in TARGET_EXACT_FILES)
        if not is_approved:
            raise ValueError(f"Unauthorized object encountered in GCS query: {name}")

        if "size" not in item:
            raise ValueError(f"Manifest item missing 'size': {name}")
        if "mediaLink" not in item:
            raise ValueError(f"Manifest item missing 'mediaLink': {name}")

        lean_manifest.append({
            "name": name,
            "size": int(item["size"]),
            "md5Hash": item.get("md5Hash"),
            "crc32c": item.get("crc32c"),
            "mediaLink": item["mediaLink"],
            "generation": str(item["generation"]) if item.get("generation") is not None else None,
            "contentType": item.get("contentType"),
        })

    validate_manifest_components(lean_manifest)

    return lean_manifest


def validate_manifest_components(manifest: List[Dict[str, Any]]) -> None:
    """Validate item counts and aggregate byte sizes by component."""
    component_stats = {
        "S1Hand": {"count": 0, "size": 0},
        "LabelHand": {"count": 0, "size": 0},
        "JRCWaterHand": {"count": 0, "size": 0},
        "splits": {"count": 0, "size": 0},
        "metadata": {"count": 0, "size": 0},
    }

    seen_names: Set[str] = set()
    for item in manifest:
        name = item["name"]
        if name in seen_names:
            raise ValueError(f"Duplicate item in manifest validation: {name}")
        seen_names.add(name)

        if ".." in name or name.startswith("/") or "\\" in name:
            raise ValueError(f"Unsafe object name in manifest validation: {name}")

        size = item["size"]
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
        elif name == "v1.1/Sen1Floods11_Metadata.geojson":
            component_stats["metadata"]["count"] += 1
            component_stats["metadata"]["size"] += size
        else:
            raise ValueError(f"Unexpected item in manifest: {name}")

    for comp, exp in EXPECTED_COMPONENTS.items():
        actual = component_stats[comp]
        if actual["count"] != exp["count"] or actual["size"] != exp["size"]:
            raise ValueError(
                f"Manifest component mismatch for '{comp}': expected count={exp['count']}, "
                f"size={exp['size']}; got count={actual['count']}, size={actual['size']}"
            )


def download_single_object(
    item: Dict[str, Any],
    target_root: Path,
    opener: Optional[Any] = None,
    base_backoff: Optional[float] = None,
) -> None:
    """
    Download a single GCS object with robust HTTP Range handling, status code validation,
    bounded retries, path containment checks, and atomic promotion.
    """
    name = item["name"]
    expected_size = int(item["size"])
    expected_md5 = item.get("md5Hash")
    expected_crc32c = item.get("crc32c")
    generation = item.get("generation")
    media_url = item["mediaLink"]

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
        return

    url_open_fn = opener.open if opener else urllib.request.urlopen
    effective_backoff = base_backoff if base_backoff is not None else BASE_BACKOFF

    for attempt in range(1, MAX_RETRIES + 1):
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
                        resp.close()
                        part_file.unlink(missing_ok=True)
                        raise ValueError(f"Malformed Content-Range header: {content_range}")

                    range_start = int(match.group(1))
                    range_end = int(match.group(2))
                    range_total = int(match.group(3))

                    if range_start != start_offset:
                        resp.close()
                        part_file.unlink(missing_ok=True)
                        raise ValueError(f"Content-Range start mismatch: requested {start_offset}, got {range_start}")
                    if range_total != expected_size:
                        resp.close()
                        part_file.unlink(missing_ok=True)
                        raise ValueError(f"Content-Range total mismatch: expected {expected_size}, got {range_total}")
                    if range_end != (expected_size - 1):
                        resp.close()
                        part_file.unlink(missing_ok=True)
                        raise ValueError(f"Content-Range end mismatch: expected {expected_size - 1}, got {range_end}")

                    mode = "ab"
                    expected_incoming_bytes = expected_size - start_offset
                else:
                    resp.close()
                    raise IOError(f"Unexpected HTTP status {status_code} for range request")
            else:
                if status_code != 200:
                    resp.close()
                    raise IOError(f"Unexpected HTTP status {status_code} for initial request")
                mode = "wb"
                expected_incoming_bytes = expected_size

            bytes_received = 0
            with open(part_file, mode) as f:
                while chunk := resp.read(CHUNK_SIZE):
                    f.write(chunk)
                    bytes_received += len(chunk)
            resp.close()

            if bytes_received != expected_incoming_bytes:
                if part_file.stat().st_size > expected_size:
                    part_file.unlink()
                raise IOError(
                    f"Byte count mismatch: expected {expected_incoming_bytes} bytes, received {bytes_received}"
                )

            if part_file.stat().st_size != expected_size:
                raise IOError(
                    f"Final part size mismatch: expected {expected_size}, got {part_file.stat().st_size}"
                )

            if not verify_file_integrity(part_file, expected_size, expected_md5, expected_crc32c):
                part_file.unlink()
                raise IOError(f"Integrity check failed for {part_file.name}. Corrupt file purged.")

            os.replace(part_file, dest_file)
            return

        except Exception as e:
            if attempt == MAX_RETRIES:
                raise IOError(f"Failed to acquire {name} after {MAX_RETRIES} attempts: {e}")
            if effective_backoff > 0:
                sleep_time = effective_backoff * (2 ** (attempt - 1)) + random.uniform(0.01, 0.05)
                time.sleep(sleep_time)


def run_acquisition(target_root: Optional[Path] = None) -> None:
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

    print(f"Starting acquisition of 1,343 approved Sen1Floods11 v1.1 objects...")
    total_bytes = sum(item["size"] for item in manifest)
    print(f"Total payload size: {total_bytes:,} bytes (~{total_bytes / (1024*1024):.2f} MiB)")

    completed_bytes = 0
    for idx, item in enumerate(manifest, 1):
        name = item["name"]
        size = item["size"]
        print(f"[{idx}/1343] ({size:,} B) {name} ...", end="", flush=True)
        download_single_object(item, validated_root)
        completed_bytes += size
        pct = (completed_bytes / total_bytes) * 100
        print(f" OK [{pct:.1f}%]")

    print(f"\nAcquisition complete! All 1,343 items acquired and cryptographically verified.")


if __name__ == "__main__":
    run_acquisition()
