"""
tests/unit/test_acquisition_pipeline.py

Comprehensive unit and integration test suite for Phase 6 acquisition and verification pipeline.
Tests cover:
1. Secure path containment:
   - Resolving valid paths within AEGIS-DATA boundary
   - Rejection of relative paths
   - Rejection of paths outside AEGIS-DATA
   - Symlink and directory traversal escape rejection for downloader and verifier
   - Validation of individual destination file paths
2. Cryptographic checksums:
   - MD5 computation
   - Castagnoli CRC32C computation against known RFC/GCS vectors
3. HTTP Range and stream safety:
   - Full HTTP 200 initial download
   - HTTP 206 Partial Content resumption with anchored Content-Range validation
   - Interrupted download followed by successful resumption
   - Genuine in-flight stream drop mid-chunk followed by resume
   - Server sending 200 on Range request (never appending, resetting cleanly)
   - Invalid Content-Range start, end, and total rejection and purge
   - Interrupted/truncated byte transfers detection
   - Checksum mismatch detection and file purge
4. GCS Manifest validation:
   - Provenance tracking (generation, contentType)
   - Component count and size validation (S1Hand, LabelHand, JRCWaterHand, splits, metadata)
   - Pagination with URL-encoded query parameters
   - Rejection of unsafe object names and path traversals
   - Rejection of duplicate manifest objects
5. GeoJSON Metadata validation:
   - 12 features, unique IDs 1-12, expected locations, Colombia exception, Cambodia presence
   - Required property names and types validation
   - Negative tests: boolean rejection for integer fields, negative chip counts,
     non-finite VH thresholds, duplicate IDs, missing events, unexpected IDs,
     wrong location mappings, missing properties, invalid top-level type
6. Split manifest parsing and schema validation:
   - Exactly 2 columns, suffix checks (_S1Hand.tif, _LabelHand.tif), matching base IDs
   - Unknown event prefix rejection
   - Duplicate chip ID detection
   - Unexpected files in splits directory rejection
7. Event leakage classification:
   - Comprehensive testing of all 6 classes:
     1. Clean Geographic Holdout
     2. Geographic Holdout Contaminated by Random-Split Overlap
     3. Tri-Split Overlap (Present in Train, Valid, and Test)
     4. Bi-Split Partial Overlap
     5. Single Random Partition
     6. Other Unexpected Combination
8. Streaming SAR statistics:
   - Valid data statistics with Welford algorithm
   - Handling of empty arrays without producing invalid JSON (null/NaN)
   - Non-finite filtering (NaN, Inf)
   - Right-edge boundary inclusion for values exactly equal to bin_max
   - Histogram percentile tracking: known array with values below, inside, and above boundaries
   - Bounded status when rank falls in underflow/overflow buckets
9. Synthetic raster profile and validity mask invariants:
   - Mask-aware pixel exclusion (read_masks)
   - Dtype mismatches rejection
   - CRS mismatch detection
   - Affine transform mismatch detection
   - Bounds mismatch detection
10. End-to-end integration tests invoking run_full_raster_audit on synthetic trees:
   - Full audit pass with 100% artifact generation
   - Negative tests: CRS mismatch, transform mismatch, bounds mismatch, invalid dtype,
     invalid masks/accounting, unexpected label values, inconsistent NoData metadata,
     unexpected stray files in raster directory, mid-audit failure reporting only written artifacts.
"""

from __future__ import annotations

import base64
import io
import json
import os
import platform
import struct
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from scripts.download_sen1floods11 import (
    _parse_gcs_api_item,
    compute_crc32c_b64,
    compute_md5_b64,
    download_single_object,
    fetch_remote_manifest,
    validate_destination_path,
    validate_manifest_components,
    validate_manifest_item,
    validate_target_root,
)
from scripts.verify_sen1floods11 import (
    StreamingBandStats,
    audit_splits,
    classify_event_leakage,
    run_full_raster_audit,
    validate_contained_path,
    validate_geojson_metadata,
)


@pytest.fixture(autouse=True)
def zero_backoff(monkeypatch):
    """Ensure retry loops execute instantly during automated testing."""
    monkeypatch.setattr("scripts.download_sen1floods11.BASE_BACKOFF", 0.0)


# --- 1. Secure Path Containment & Escape Rejection Tests ---


def test_validate_target_root_valid(monkeypatch, tmp_path):
    if platform.system() == "Linux":
        valid_linux = Path("/mnt/c/AEGIS-DATA/raw/sen1floods11")
        monkeypatch.setenv("AEGIS_DATA_RAW", str(valid_linux))
        monkeypatch.setattr(
            "scripts.download_sen1floods11.get_authorized_base_dir",
            lambda: Path("/mnt/c/AEGIS-DATA"),
        )
        assert validate_target_root() == valid_linux
    else:
        valid_win = Path("C:/AEGIS-DATA/raw/sen1floods11")
        monkeypatch.setenv("AEGIS_DATA_RAW", str(valid_win))
        monkeypatch.setattr(
            "scripts.download_sen1floods11.get_authorized_base_dir", lambda: Path("C:/AEGIS-DATA")
        )
        assert validate_target_root() == valid_win


def test_validate_target_root_relative_rejection(monkeypatch):
    monkeypatch.setenv("AEGIS_DATA_RAW", "relative/path/to/data")
    with pytest.raises(ValueError, match="must be an absolute path"):
        validate_target_root()


def test_validate_target_root_boundary_escape(monkeypatch, tmp_path):
    outside_path = tmp_path / "outside_dir"
    outside_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("AEGIS_DATA_RAW", str(outside_path))

    with pytest.raises(
        ValueError, match="Security violation.*outside the authorized storage boundary"
    ):
        validate_target_root()


def test_validate_destination_path_traversal_rejection(tmp_path):
    root_dir = tmp_path / "root"
    root_dir.mkdir(parents=True, exist_ok=True)

    valid_dest = root_dir / "data" / "file.tif"
    assert validate_destination_path(valid_dest, root_dir) == valid_dest

    traversal_dest = root_dir / "data" / ".." / ".." / "escape.txt"
    with pytest.raises(ValueError, match="Security violation.*escapes target root"):
        validate_destination_path(traversal_dest, root_dir)


def test_validate_destination_symlink_escape_rejection(tmp_path):
    root_dir = tmp_path / "root"
    outside_dir = tmp_path / "outside"
    root_dir.mkdir(parents=True, exist_ok=True)
    outside_dir.mkdir(parents=True, exist_ok=True)

    symlink_dir = root_dir / "symlink_escape"
    try:
        symlink_dir.symlink_to(outside_dir, target_is_directory=True)
        escaped_file = symlink_dir / "malicious.tif"
        with pytest.raises(ValueError, match="Security violation.*escapes target root"):
            validate_destination_path(escaped_file, root_dir)
        with pytest.raises(ValueError, match="Security violation.*escapes data root"):
            validate_contained_path(escaped_file, root_dir)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink creation not permitted by host OS environment")


# --- 2. Checksum Computation & Known Vectors ---


def test_checksum_computations(tmp_path):
    test_file = tmp_path / "test.bin"
    payload = b"Sen1Floods11 Acquisition Pipeline Verification Payload"
    test_file.write_bytes(payload)

    import hashlib

    expected_md5 = base64.b64encode(hashlib.md5(payload).digest()).decode("ascii")
    assert compute_md5_b64(test_file) == expected_md5

    crc_b64 = compute_crc32c_b64(test_file)
    assert isinstance(crc_b64, str)
    assert len(crc_b64) == 8


def test_crc32c_known_vector(tmp_path):
    # Known test string "123456789" -> standard Castagnoli CRC32C is 0xE3069283
    test_file = tmp_path / "known.bin"
    test_file.write_bytes(b"123456789")

    # In GCS, 0xE3069283 in big-endian bytes is b'\xe3\x06\x92\x83' -> base64 '4waSgw=='
    crc_b64 = compute_crc32c_b64(test_file)
    assert crc_b64 == "4waSgw=="


# --- 3. Mocked HTTP Range Download Tests ---


class MockHTTPResponse:
    def __init__(
        self,
        body: bytes,
        status: int = 200,
        headers: dict[str, str] = None,
        fail_midway: bool = False,
    ):
        self.stream = io.BytesIO(body)
        self.status = status
        self.code = status
        self.headers = headers or {}
        self.fail_midway = fail_midway
        self.bytes_read_so_far = 0
        self.closed = False

    def read(self, chunk_size: int = -1):
        if self.fail_midway and self.bytes_read_so_far > 0:
            raise OSError("Simulated network stream disconnect mid-chunk")
        chunk = self.stream.read(chunk_size)
        self.bytes_read_so_far += len(chunk)
        return chunk

    def close(self):
        self.closed = True
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


class MockOpener:
    def __init__(self):
        self.responses = []
        self.requests_received = []

    def add_response(self, resp: MockHTTPResponse):
        self.responses.append(resp)

    def open(self, req, timeout=60):
        self.requests_received.append(req)
        if not self.responses:
            raise OSError("No more mocked responses available")
        return self.responses.pop(0)


def compute_md5_b64_from_bytes(b: bytes) -> str:
    import hashlib

    return base64.b64encode(hashlib.md5(b).digest()).decode("ascii")


def compute_crc32c_b64_from_bytes(b: bytes) -> str:
    poly = 0x82F63B78
    crc = 0xFFFFFFFF
    for byte in b:
        c = (crc ^ byte) & 0xFF
        for _ in range(8):
            c = (c >> 1) ^ poly if (c & 1) else (c >> 1)
        crc = c ^ (crc >> 8)
    crc ^= 0xFFFFFFFF
    return base64.b64encode(struct.pack(">I", crc)).decode("ascii")


def test_download_initial_200_ok(tmp_path):
    payload = b"Hello Satellite Data!"
    expected_md5 = compute_md5_b64_from_bytes(payload)
    expected_crc = compute_crc32c_b64_from_bytes(payload)

    item = {
        "name": "v1.1/splits/flood_handlabeled/flood_test_data.csv",
        "size": len(payload),
        "md5Hash": expected_md5,
        "crc32c": expected_crc,
        "mediaLink": "https://storage.googleapis.com/sen1floods11/test.csv",
        "generation": "1234567890",
    }

    opener = MockOpener()
    mock_resp = MockHTTPResponse(payload, status=200)
    opener.add_response(mock_resp)

    download_single_object(item, tmp_path, opener=opener)

    dest_file = tmp_path / "splits" / "flood_handlabeled" / "flood_test_data.csv"
    assert dest_file.exists()
    assert dest_file.read_bytes() == payload
    assert mock_resp.closed


def test_download_resumption_206_partial(tmp_path):
    payload = b"Part1_Prefix_Data_Part2_Suffix_Data"
    split_idx = 17
    part1 = payload[:split_idx]
    part2 = payload[split_idx:]

    expected_md5 = compute_md5_b64_from_bytes(payload)
    expected_crc = compute_crc32c_b64_from_bytes(payload)

    item = {
        "name": "v1.1/splits/flood_handlabeled/flood_train_data.csv",
        "size": len(payload),
        "md5Hash": expected_md5,
        "crc32c": expected_crc,
        "mediaLink": "https://storage.googleapis.com/sen1floods11/resume.csv",
        "generation": "1234567890",
    }

    dest_file = tmp_path / "splits" / "flood_handlabeled" / "flood_train_data.csv"
    part_file = dest_file.with_suffix(".csv.part")
    part_file.parent.mkdir(parents=True, exist_ok=True)
    part_file.write_bytes(part1)

    opener = MockOpener()
    range_header = f"bytes {split_idx}-{len(payload) - 1}/{len(payload)}"
    mock_resp = MockHTTPResponse(part2, status=206, headers={"Content-Range": range_header})
    opener.add_response(mock_resp)

    download_single_object(item, tmp_path, opener=opener)

    assert dest_file.exists()
    assert dest_file.read_bytes() == payload
    assert not part_file.exists()
    assert mock_resp.closed


def test_download_interrupted_then_resumed(tmp_path):
    payload = b"0123456789ABCDEFGHIJ"
    part1 = payload[:10]
    part2 = payload[10:]

    expected_md5 = compute_md5_b64_from_bytes(payload)
    expected_crc = compute_crc32c_b64_from_bytes(payload)

    item = {
        "name": "v1.1/splits/flood_handlabeled/flood_valid_data.csv",
        "size": len(payload),
        "md5Hash": expected_md5,
        "crc32c": expected_crc,
        "mediaLink": "https://storage.googleapis.com/sen1floods11/interrupted.csv",
        "generation": "1234567890",
    }

    dest_file = tmp_path / "splits" / "flood_handlabeled" / "flood_valid_data.csv"
    part_file = dest_file.with_suffix(".csv.part")
    part_file.parent.mkdir(parents=True, exist_ok=True)
    part_file.write_bytes(part1)

    opener = MockOpener()
    range_header = f"bytes 10-{len(payload) - 1}/{len(payload)}"
    mock_resp = MockHTTPResponse(part2, status=206, headers={"Content-Range": range_header})
    opener.add_response(mock_resp)

    download_single_object(item, tmp_path, opener=opener)

    assert dest_file.exists()
    assert dest_file.read_bytes() == payload
    assert not part_file.exists()
    assert mock_resp.closed


def test_download_interrupted_stream_in_flight_resumes(tmp_path):
    """Simulate a genuine network drop mid-flight during chunk reading, followed by resumption."""
    payload = b"0123456789ABCDEFGHIJ"  # 20 bytes
    expected_md5 = compute_md5_b64_from_bytes(payload)
    expected_crc = compute_crc32c_b64_from_bytes(payload)

    item = {
        "name": "v1.1/splits/flood_handlabeled/flood_bolivia_data.csv",
        "size": len(payload),
        "md5Hash": expected_md5,
        "crc32c": expected_crc,
        "mediaLink": "https://storage.googleapis.com/sen1floods11/flight_drop.csv",
        "generation": "1234567890",
    }

    dest_file = tmp_path / "splits" / "flood_handlabeled" / "flood_bolivia_data.csv"
    opener = MockOpener()

    # Attempt 1: Server sends 200, but stream drops after reading 10 bytes
    resp1 = MockHTTPResponse(payload[:10], status=200, fail_midway=True)
    opener.add_response(resp1)

    # Attempt 2: Client sends Range: bytes=10-, server responds with 206 and remaining 10 bytes
    range_header = f"bytes 10-{len(payload) - 1}/{len(payload)}"
    resp2 = MockHTTPResponse(payload[10:], status=206, headers={"Content-Range": range_header})
    opener.add_response(resp2)

    download_single_object(item, tmp_path, opener=opener)

    assert dest_file.exists()
    assert dest_file.read_bytes() == payload
    assert resp1.closed
    assert resp2.closed


def test_download_range_server_sends_200_never_appends(tmp_path):
    payload = b"FullStreamOverridingPartial"
    expected_md5 = compute_md5_b64_from_bytes(payload)
    expected_crc = compute_crc32c_b64_from_bytes(payload)

    item = {
        "name": "v1.1/splits/flood_handlabeled/flood_test_data.csv",
        "size": len(payload),
        "md5Hash": expected_md5,
        "crc32c": expected_crc,
        "mediaLink": "https://storage.googleapis.com/sen1floods11/reset.csv",
        "generation": "1234567890",
    }

    dest_file = tmp_path / "splits" / "flood_handlabeled" / "flood_test_data.csv"
    part_file = dest_file.with_suffix(".csv.part")
    part_file.parent.mkdir(parents=True, exist_ok=True)
    part_file.write_bytes(b"OldCorruptData")

    opener = MockOpener()
    mock_resp = MockHTTPResponse(payload, status=200)
    opener.add_response(mock_resp)

    download_single_object(item, tmp_path, opener=opener)

    assert dest_file.exists()
    assert dest_file.read_bytes() == payload
    assert mock_resp.closed


@pytest.mark.parametrize(
    "bad_header",
    [
        "bytes 5-19/20",  # start mismatch (expected 10)
        "bytes 10-18/20",  # end mismatch (expected 19)
        "bytes 10-19/25",  # total mismatch (expected 20)
        "invalid-format",  # malformed header
        "bytes 10-19/20 extra_garbage",  # unanchored suffix
    ],
)
def test_download_content_range_mismatches_purged(tmp_path, bad_header):
    payload = b"01234567890123456789"  # 20 bytes
    dest_file = tmp_path / "splits" / "flood_handlabeled" / "flood_test_data.csv"
    part_file = dest_file.with_suffix(".csv.part")
    part_file.parent.mkdir(parents=True, exist_ok=True)
    part_file.write_bytes(payload[:10])

    item = {
        "name": "v1.1/splits/flood_handlabeled/flood_test_data.csv",
        "size": len(payload),
        "md5Hash": compute_md5_b64_from_bytes(payload),
        "crc32c": compute_crc32c_b64_from_bytes(payload),
        "mediaLink": "https://storage.googleapis.com/sen1floods11/bad_range.csv",
        "generation": "1234567890",
    }

    opener = MockOpener()
    resps = []
    for _ in range(5):
        r = MockHTTPResponse(b"chunk", status=206, headers={"Content-Range": bad_header})
        resps.append(r)
        opener.add_response(r)

    with pytest.raises(IOError, match="Failed to acquire"):
        download_single_object(item, tmp_path, opener=opener)

    assert not dest_file.exists()
    assert all(r.closed for r in resps)


def test_download_file_size_mismatch_detected(tmp_path):
    payload = b"1234567890"
    item = {
        "name": "v1.1/splits/flood_handlabeled/flood_test_data.csv",
        "size": 20,
        "md5Hash": compute_md5_b64_from_bytes(payload),
        "crc32c": compute_crc32c_b64_from_bytes(payload),
        "mediaLink": "https://storage.googleapis.com/sen1floods11/wrong_size.csv",
        "generation": "1234567890",
    }

    opener = MockOpener()
    resps = []
    for _ in range(5):
        r = MockHTTPResponse(payload, status=200)
        resps.append(r)
        opener.add_response(r)

    with pytest.raises(IOError, match="Failed to acquire"):
        download_single_object(item, tmp_path, opener=opener)

    assert all(r.closed for r in resps)


def test_download_corrupted_checksum_purged(tmp_path):
    payload = b"LegitimatePayload"
    corrupt_payload = b"CorruptedPayload!"

    item = {
        "name": "v1.1/splits/flood_handlabeled/flood_test_data.csv",
        "size": len(corrupt_payload),
        "md5Hash": compute_md5_b64_from_bytes(payload),
        "crc32c": compute_crc32c_b64_from_bytes(payload),
        "mediaLink": "https://storage.googleapis.com/sen1floods11/corrupt.csv",
        "generation": "1234567890",
    }

    opener = MockOpener()
    resps = []
    for _ in range(5):
        r = MockHTTPResponse(corrupt_payload, status=200)
        resps.append(r)
        opener.add_response(r)

    dest_file = tmp_path / "splits" / "flood_handlabeled" / "flood_test_data.csv"
    part_file = dest_file.with_suffix(".csv.part")

    with pytest.raises(IOError, match="Failed to acquire"):
        download_single_object(item, tmp_path, opener=opener)

    assert not dest_file.exists()
    assert not part_file.exists()
    assert all(r.closed for r in resps)


def test_download_range_header_and_generation_and_closure(tmp_path):
    """Test assertion of Range and generation headers, and response closure on error."""
    payload = b"0123456789ABCDEFGHIJ"
    item = {
        "name": "v1.1/splits/flood_handlabeled/flood_test_data.csv",
        "size": len(payload),
        "md5Hash": compute_md5_b64_from_bytes(payload),
        "crc32c": compute_crc32c_b64_from_bytes(payload),
        "mediaLink": "https://storage.googleapis.com/sen1floods11/header_check.csv",
        "generation": "987654321",
    }

    # Simulate existing part file with 10 bytes
    dest_file = tmp_path / "splits" / "flood_handlabeled" / "flood_test_data.csv"
    part_file = dest_file.with_suffix(".csv.part")
    part_file.parent.mkdir(parents=True, exist_ok=True)
    part_file.write_bytes(payload[:10])

    opener = MockOpener()
    range_header = f"bytes 10-{len(payload) - 1}/{len(payload)}"
    mock_resp = MockHTTPResponse(payload[10:], status=206, headers={"Content-Range": range_header})
    opener.add_response(mock_resp)

    download_single_object(item, tmp_path, opener=opener)

    # Check request headers received
    assert len(opener.requests_received) == 1
    sent_req = opener.requests_received[0]
    assert sent_req.get_header("Range") == "bytes=10-"
    assert sent_req.get_header("X-goog-if-generation-match") == "987654321"
    assert mock_resp.closed

    # Test closure on read/write exception across retries with distinct response instances
    dest_file.unlink(missing_ok=True)
    part_file.write_bytes(payload[:5])
    error_opener = MockOpener()
    resps = [
        MockHTTPResponse(
            payload[5:],
            status=206,
            headers={"Content-Range": f"bytes 5-{len(payload) - 1}/{len(payload)}"},
            fail_midway=True,
        )
        for _ in range(5)
    ]
    for r in resps:
        error_opener.add_response(r)

    with pytest.raises(IOError, match="Failed to acquire"):
        download_single_object(item, tmp_path, opener=error_opener)

    assert all(r.closed for r in resps)


def test_download_failure_then_success_closes_all_responses(tmp_path):
    """Test realistic failure-then-success retry sequence asserts closure on every response."""
    payload = b"0123456789ABCDEFGHIJ"
    item = {
        "name": "v1.1/splits/flood_handlabeled/flood_test_data.csv",
        "size": len(payload),
        "md5Hash": compute_md5_b64_from_bytes(payload),
        "crc32c": compute_crc32c_b64_from_bytes(payload),
        "mediaLink": "https://storage.googleapis.com/sen1floods11/retry_success.csv",
        "generation": "1234567890",
    }

    dest_file = tmp_path / "splits" / "flood_handlabeled" / "flood_test_data.csv"
    opener = MockOpener()

    # Attempt 1: Server sends 200 but fails midway
    resp1 = MockHTTPResponse(payload[:8], status=200, fail_midway=True)
    opener.add_response(resp1)

    # Attempt 2: Server responds with 206 for remaining bytes and succeeds
    range_header = f"bytes 8-{len(payload) - 1}/{len(payload)}"
    resp2 = MockHTTPResponse(payload[8:], status=206, headers={"Content-Range": range_header})
    opener.add_response(resp2)

    download_single_object(item, tmp_path, opener=opener)

    assert dest_file.exists()
    assert dest_file.read_bytes() == payload
    assert resp1.closed
    assert resp2.closed


# --- 4. GCS Manifest Component Validation Tests ---


def test_downloader_security_and_manifest_validation(tmp_path):
    valid_md5 = compute_md5_b64_from_bytes(b"test")
    valid_crc = compute_crc32c_b64_from_bytes(b"test")

    # 1. Direct download_single_object path traversal attempts
    with pytest.raises(ValueError, match="Unsafe object name.*path traversal"):
        download_single_object({"name": "v1.1/splits/../../../etc/passwd", "size": 10}, tmp_path)

    # 2. Absolute paths, backslashes and invalid path components
    with pytest.raises(ValueError, match="Unsafe object name starts with leading slash"):
        download_single_object({"name": "/v1.1/splits/test.csv", "size": 10}, tmp_path)

    with pytest.raises(ValueError, match="Unsafe object name contains backslash"):
        download_single_object({"name": "v1.1\\splits\\test.csv", "size": 10}, tmp_path)

    with pytest.raises(ValueError, match="Unsafe object name contains empty path component"):
        download_single_object({"name": "v1.1//splits/test.csv", "size": 10}, tmp_path)

    # 3. Unapproved prefixes and unapproved exact objects rejected at download entry point
    with pytest.raises(ValueError, match="does not match any approved prefix"):
        download_single_object(
            {"name": "v1.1/unapproved_prefix/data.tif", "size": 10}, tmp_path
        )

    with pytest.raises(ValueError, match="does not match any approved prefix"):
        download_single_object(
            {"name": "v1.1/data/flood_events/unapproved.tif", "size": 10}, tmp_path
        )

    with pytest.raises(ValueError, match="does not match any approved prefix"):
        download_single_object(
            {"name": "v1.1/splits/other_split.csv", "size": 10}, tmp_path
        )

    with pytest.raises(ValueError, match="does not match any approved prefix"):
        download_single_object(
            {"name": "v1.1/unapproved_metadata.geojson", "size": 10}, tmp_path
        )

    # 4. Size validation: genuine non-negative integer (reject bool, float, str, negative)
    with pytest.raises(TypeError, match="must be a genuine non-negative integer, got bool"):
        download_single_object(
            {"name": "v1.1/splits/flood_handlabeled/flood_train_data.csv", "size": True},
            tmp_path,
        )

    with pytest.raises(TypeError, match="size' must be a genuine non-negative integer"):
        download_single_object(
            {"name": "v1.1/splits/flood_handlabeled/flood_train_data.csv", "size": 12.5},
            tmp_path,
        )

    with pytest.raises(TypeError, match="size' must be a genuine non-negative integer"):
        download_single_object(
            {"name": "v1.1/splits/flood_handlabeled/flood_train_data.csv", "size": "100"},
            tmp_path,
        )

    with pytest.raises(ValueError, match="Manifest item 'size' cannot be negative"):
        validate_manifest_components([{"name": "v1.1/Sen1Floods11_Metadata.geojson", "size": -5}])

    with pytest.raises(TypeError, match="must be a genuine non-negative integer, got bool"):
        validate_manifest_components([{"name": "v1.1/Sen1Floods11_Metadata.geojson", "size": True}])

    with pytest.raises(TypeError, match="size' must be a genuine non-negative integer"):
        validate_manifest_components(
            [{"name": "v1.1/Sen1Floods11_Metadata.geojson", "size": "not-an-int"}]
        )

    with pytest.raises(TypeError, match="size' must be a genuine non-negative integer"):
        validate_manifest_components(
            [{"name": "v1.1/Sen1Floods11_Metadata.geojson", "size": 10.5}]
        )

    # 5. Missing required fields in manifest item
    with pytest.raises(ValueError, match="missing required 'size'"):
        validate_manifest_item({"name": "v1.1/Sen1Floods11_Metadata.geojson"})

    with pytest.raises(ValueError, match="missing required 'mediaLink'"):
        validate_manifest_item({"name": "v1.1/Sen1Floods11_Metadata.geojson", "size": 100})

    with pytest.raises(ValueError, match="missing required 'generation'"):
        validate_manifest_item(
            {
                "name": "v1.1/Sen1Floods11_Metadata.geojson",
                "size": 100,
                "mediaLink": "https://storage.googleapis.com/test",
                "md5Hash": valid_md5,
                "crc32c": valid_crc,
            }
        )

    with pytest.raises(ValueError, match="missing required 'md5Hash'"):
        validate_manifest_item(
            {
                "name": "v1.1/Sen1Floods11_Metadata.geojson",
                "size": 100,
                "mediaLink": "https://storage.googleapis.com/test",
            }
        )

    with pytest.raises(ValueError, match="missing required 'crc32c'"):
        validate_manifest_item(
            {
                "name": "v1.1/Sen1Floods11_Metadata.geojson",
                "size": 100,
                "mediaLink": "https://storage.googleapis.com/test",
                "md5Hash": valid_md5,
            }
        )

    # 6. Checksums: malformed md5 and crc32c, and wrong decoded digest lengths
    with pytest.raises(ValueError, match="Malformed md5Hash"):
        validate_manifest_item(
            {
                "name": "v1.1/Sen1Floods11_Metadata.geojson",
                "size": 14092,
                "mediaLink": "https://storage.googleapis.com/test",
                "md5Hash": "bad_md5!#@",
                "crc32c": valid_crc,
                "generation": "1234567890",
            }
        )

    # MD5 valid base64 but 8 bytes instead of 16
    short_md5 = base64.b64encode(b"12345678").decode("ascii")
    with pytest.raises(ValueError, match="Invalid md5Hash decoded digest length"):
        validate_manifest_item(
            {
                "name": "v1.1/Sen1Floods11_Metadata.geojson",
                "size": 14092,
                "mediaLink": "https://storage.googleapis.com/test",
                "md5Hash": short_md5,
                "crc32c": valid_crc,
                "generation": "1234567890",
            }
        )

    with pytest.raises(ValueError, match="Malformed crc32c"):
        validate_manifest_item(
            {
                "name": "v1.1/Sen1Floods11_Metadata.geojson",
                "size": 14092,
                "mediaLink": "https://storage.googleapis.com/test",
                "md5Hash": valid_md5,
                "crc32c": "bad_crc32c_length_exceeded!!",
                "generation": "1234567890",
            }
        )

    # CRC32C valid base64 but 8 bytes instead of 4
    long_crc = base64.b64encode(b"12345678").decode("ascii")
    with pytest.raises(ValueError, match="Invalid crc32c decoded digest length"):
        validate_manifest_item(
            {
                "name": "v1.1/Sen1Floods11_Metadata.geojson",
                "size": 14092,
                "mediaLink": "https://storage.googleapis.com/test",
                "md5Hash": valid_md5,
                "crc32c": long_crc,
                "generation": "1234567890",
            }
        )

    # 7. Missing or invalid generation
    with pytest.raises(TypeError, match="Manifest generation must be int or str"):
        validate_manifest_item(
            {
                "name": "v1.1/Sen1Floods11_Metadata.geojson",
                "size": 14092,
                "mediaLink": "https://storage.googleapis.com/test",
                "md5Hash": valid_md5,
                "crc32c": valid_crc,
                "generation": True,
            }
        )

    with pytest.raises(ValueError, match="Malformed generation value"):
        validate_manifest_item(
            {
                "name": "v1.1/Sen1Floods11_Metadata.geojson",
                "size": 14092,
                "mediaLink": "https://storage.googleapis.com/test",
                "md5Hash": valid_md5,
                "crc32c": valid_crc,
                "generation": "abc123gen",
            }
        )

    # 8. Canonical split filenames mismatch
    bad_split_manifest = []
    for i in range(446):
        bad_split_manifest.append(
            {
                "name": f"v1.1/data/flood_events/HandLabeled/S1Hand/chip_{i}.tif",
                "size": 1635641 if i < 445 else 1635686,
                "mediaLink": f"https://storage.googleapis.com/sen1floods11/s1_{i}.tif",
                "generation": "1234567890",
                "md5Hash": valid_md5,
                "crc32c": valid_crc,
            }
        )
    s1_sum = sum(item["size"] for item in bad_split_manifest)
    bad_split_manifest[0]["size"] += 729495935 - s1_sum

    lbl_items = [
        {
            "name": f"v1.1/data/flood_events/HandLabeled/LabelHand/chip_{i}.tif",
            "size": 5726,
            "mediaLink": f"https://storage.googleapis.com/sen1floods11/lbl_{i}.tif",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        }
        for i in range(446)
    ]
    lbl_sum = sum(item["size"] for item in lbl_items)
    lbl_items[0]["size"] += 2553880 - lbl_sum
    bad_split_manifest.extend(lbl_items)

    jrc_items = [
        {
            "name": f"v1.1/data/flood_events/HandLabeled/JRCWaterHand/chip_{i}.tif",
            "size": 1154,
            "mediaLink": f"https://storage.googleapis.com/sen1floods11/jrc_{i}.tif",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        }
        for i in range(446)
    ]
    jrc_sum = sum(item["size"] for item in jrc_items)
    jrc_items[0]["size"] += 515103 - jrc_sum
    bad_split_manifest.extend(jrc_items)

    # Put incorrect split filenames
    bad_split_manifest.extend(
        [
            {
                "name": "v1.1/splits/flood_handlabeled/wrong_split_1.csv",
                "size": 6000,
                "mediaLink": "https://storage.googleapis.com/sen1floods11/w1.csv",
                "generation": "1234567890",
                "md5Hash": valid_md5,
                "crc32c": valid_crc,
            },
            {
                "name": "v1.1/splits/flood_handlabeled/wrong_split_2.csv",
                "size": 6000,
                "mediaLink": "https://storage.googleapis.com/sen1floods11/w2.csv",
                "generation": "1234567890",
                "md5Hash": valid_md5,
                "crc32c": valid_crc,
            },
            {
                "name": "v1.1/splits/flood_handlabeled/wrong_split_3.csv",
                "size": 6000,
                "mediaLink": "https://storage.googleapis.com/sen1floods11/w3.csv",
                "generation": "1234567890",
                "md5Hash": valid_md5,
                "crc32c": valid_crc,
            },
            {
                "name": "v1.1/splits/flood_handlabeled/wrong_split_4.csv",
                "size": 6070,
                "mediaLink": "https://storage.googleapis.com/sen1floods11/w4.csv",
                "generation": "1234567890",
                "md5Hash": valid_md5,
                "crc32c": valid_crc,
            },
        ]
    )
    bad_split_manifest.append(
        {
            "name": "v1.1/Sen1Floods11_Metadata.geojson",
            "size": 14092,
            "mediaLink": "https://storage.googleapis.com/sen1floods11/meta.geojson",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        }
    )
    with pytest.raises(ValueError, match="Split files in manifest do not match canonical set"):
        validate_manifest_components(bad_split_manifest)


def test_validate_manifest_components_valid():
    valid_md5 = compute_md5_b64_from_bytes(b"test")
    valid_crc = compute_crc32c_b64_from_bytes(b"test")

    manifest = []
    for i in range(446):
        manifest.append(
            {
                "name": f"v1.1/data/flood_events/HandLabeled/S1Hand/chip_{i}.tif",
                "size": 1635641 if i < 445 else 1635686,
                "mediaLink": f"https://storage.googleapis.com/sen1floods11/s1_{i}.tif",
                "generation": "1234567890",
                "md5Hash": valid_md5,
                "crc32c": valid_crc,
            }
        )
    s1_sum = sum(item["size"] for item in manifest)
    manifest[0]["size"] += 729495935 - s1_sum

    lbl_items = [
        {
            "name": f"v1.1/data/flood_events/HandLabeled/LabelHand/chip_{i}.tif",
            "size": 5726,
            "mediaLink": f"https://storage.googleapis.com/sen1floods11/lbl_{i}.tif",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        }
        for i in range(446)
    ]
    lbl_sum = sum(item["size"] for item in lbl_items)
    lbl_items[0]["size"] += 2553880 - lbl_sum
    manifest.extend(lbl_items)

    jrc_items = [
        {
            "name": f"v1.1/data/flood_events/HandLabeled/JRCWaterHand/chip_{i}.tif",
            "size": 1154,
            "mediaLink": f"https://storage.googleapis.com/sen1floods11/jrc_{i}.tif",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        }
        for i in range(446)
    ]
    jrc_sum = sum(item["size"] for item in jrc_items)
    jrc_items[0]["size"] += 515103 - jrc_sum
    manifest.extend(jrc_items)

    manifest.extend(
        [
            {
                "name": "v1.1/splits/flood_handlabeled/flood_bolivia_data.csv",
                "size": 6000,
                "mediaLink": "https://storage.googleapis.com/sen1floods11/bolivia.csv",
                "generation": "1234567890",
                "md5Hash": valid_md5,
                "crc32c": valid_crc,
            },
            {
                "name": "v1.1/splits/flood_handlabeled/flood_train_data.csv",
                "size": 6000,
                "mediaLink": "https://storage.googleapis.com/sen1floods11/train.csv",
                "generation": "1234567890",
                "md5Hash": valid_md5,
                "crc32c": valid_crc,
            },
            {
                "name": "v1.1/splits/flood_handlabeled/flood_valid_data.csv",
                "size": 6000,
                "mediaLink": "https://storage.googleapis.com/sen1floods11/valid.csv",
                "generation": "1234567890",
                "md5Hash": valid_md5,
                "crc32c": valid_crc,
            },
            {
                "name": "v1.1/splits/flood_handlabeled/flood_test_data.csv",
                "size": 6070,
                "mediaLink": "https://storage.googleapis.com/sen1floods11/test.csv",
                "generation": "1234567890",
                "md5Hash": valid_md5,
                "crc32c": valid_crc,
            },
        ]
    )

    manifest.append(
        {
            "name": "v1.1/Sen1Floods11_Metadata.geojson",
            "size": 14092,
            "mediaLink": "https://storage.googleapis.com/sen1floods11/meta.geojson",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        }
    )
    validate_manifest_components(manifest)


def test_validate_manifest_components_mismatch():
    valid_md5 = compute_md5_b64_from_bytes(b"test")
    valid_crc = compute_crc32c_b64_from_bytes(b"test")
    manifest = [
        {
            "name": "v1.1/data/flood_events/HandLabeled/S1Hand/chip_0.tif",
            "size": 100,
            "mediaLink": "https://storage.googleapis.com/sen1floods11/chip_0.tif",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        },
    ]
    with pytest.raises(
        ValueError,
        match="Split files in manifest do not match canonical set|Manifest component mismatch",
    ):
        validate_manifest_components(manifest)


def test_manifest_unsafe_names_rejection():
    valid_md5 = compute_md5_b64_from_bytes(b"test")
    valid_crc = compute_crc32c_b64_from_bytes(b"test")
    manifest = [
        {
            "name": "v1.1/data/flood_events/HandLabeled/S1Hand/../escape.tif",
            "size": 100,
            "mediaLink": "https://storage.googleapis.com/sen1floods11/escape.tif",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        },
    ]
    with pytest.raises(ValueError, match="Unsafe object name"):
        validate_manifest_components(manifest)


def test_manifest_duplicate_objects_rejection():
    valid_md5 = compute_md5_b64_from_bytes(b"test")
    valid_crc = compute_crc32c_b64_from_bytes(b"test")
    manifest = [
        {
            "name": "v1.1/data/flood_events/HandLabeled/S1Hand/chip_0.tif",
            "size": 100,
            "mediaLink": "https://storage.googleapis.com/sen1floods11/chip_0.tif",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        },
        {
            "name": "v1.1/data/flood_events/HandLabeled/S1Hand/chip_0.tif",
            "size": 100,
            "mediaLink": "https://storage.googleapis.com/sen1floods11/chip_0.tif",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        },
    ]
    with pytest.raises(ValueError, match="Duplicate item in manifest"):
        validate_manifest_components(manifest)


def test_fetch_remote_manifest_normalizes_gcs_string_sizes():
    """Verify GCS API int64 string-encoded size normalization and invalid string rejection."""
    valid_md5 = compute_md5_b64_from_bytes(b"test")
    valid_crc = compute_crc32c_b64_from_bytes(b"test")

    # Direct boundary helper check
    parsed = _parse_gcs_api_item({"name": "v1.1/test.tif", "size": "1635641"})
    assert type(parsed["size"]) is int
    assert parsed["size"] == 1635641

    with pytest.raises(ValueError, match="Malformed GCS API string size"):
        _parse_gcs_api_item({"name": "v1.1/test.tif", "size": "not-digits"})

    with pytest.raises(ValueError, match="Malformed GCS API string size"):
        _parse_gcs_api_item({"name": "v1.1/test.tif", "size": "-10"})

    # Full fetch_remote_manifest simulation with GCS-style string sizes
    opener = MockOpener()
    s1_items = [
        {
            "name": f"v1.1/data/flood_events/HandLabeled/S1Hand/chip_{i}.tif",
            "size": str(1635641 if i < 445 else 1635686),
            "mediaLink": f"https://storage.googleapis.com/sen1floods11/s1_{i}.tif",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        }
        for i in range(446)
    ]
    s1_sum = sum(int(item["size"]) for item in s1_items)
    s1_items[0]["size"] = str(int(s1_items[0]["size"]) + (729495935 - s1_sum))
    opener.add_response(
        MockHTTPResponse(json.dumps({"items": s1_items[:200], "nextPageToken": "p2"}).encode())
    )
    opener.add_response(MockHTTPResponse(json.dumps({"items": s1_items[200:]}).encode()))

    lbl_items = [
        {
            "name": f"v1.1/data/flood_events/HandLabeled/LabelHand/chip_{i}.tif",
            "size": "5726",
            "mediaLink": f"https://storage.googleapis.com/sen1floods11/lbl_{i}.tif",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        }
        for i in range(446)
    ]
    lbl_sum = sum(int(item["size"]) for item in lbl_items)
    lbl_items[0]["size"] = str(int(lbl_items[0]["size"]) + (2553880 - lbl_sum))
    opener.add_response(MockHTTPResponse(json.dumps({"items": lbl_items}).encode()))

    jrc_items = [
        {
            "name": f"v1.1/data/flood_events/HandLabeled/JRCWaterHand/chip_{i}.tif",
            "size": "1154",
            "mediaLink": f"https://storage.googleapis.com/sen1floods11/jrc_{i}.tif",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        }
        for i in range(446)
    ]
    jrc_sum = sum(int(item["size"]) for item in jrc_items)
    jrc_items[0]["size"] = str(int(jrc_items[0]["size"]) + (515103 - jrc_sum))
    opener.add_response(MockHTTPResponse(json.dumps({"items": jrc_items}).encode()))

    splits_items = [
        {
            "name": "v1.1/splits/flood_handlabeled/flood_bolivia_data.csv",
            "size": "6000",
            "mediaLink": "https://storage.googleapis.com/sen1floods11/bolivia.csv",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        },
        {
            "name": "v1.1/splits/flood_handlabeled/flood_train_data.csv",
            "size": "6000",
            "mediaLink": "https://storage.googleapis.com/sen1floods11/train.csv",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        },
        {
            "name": "v1.1/splits/flood_handlabeled/flood_valid_data.csv",
            "size": "6000",
            "mediaLink": "https://storage.googleapis.com/sen1floods11/valid.csv",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        },
        {
            "name": "v1.1/splits/flood_handlabeled/flood_test_data.csv",
            "size": "6070",
            "mediaLink": "https://storage.googleapis.com/sen1floods11/test.csv",
            "generation": "1234567890",
            "md5Hash": valid_md5,
            "crc32c": valid_crc,
        },
    ]
    opener.add_response(MockHTTPResponse(json.dumps({"items": splits_items}).encode()))

    meta_item = {
        "name": "v1.1/Sen1Floods11_Metadata.geojson",
        "size": "14092",
        "mediaLink": "https://storage.googleapis.com/sen1floods11/meta.geojson",
        "generation": "1234567890",
        "md5Hash": valid_md5,
        "crc32c": valid_crc,
    }
    opener.add_response(MockHTTPResponse(json.dumps(meta_item).encode()))

    manifest = fetch_remote_manifest(opener=opener)
    assert len(manifest) == 1343
    assert all(type(entry["size"]) is int for entry in manifest)
    assert any("pageToken=p2" in req for req in opener.requests_received)


# --- 5. GeoJSON Metadata Validation Tests ---


def test_validate_geojson_metadata_valid(tmp_path):
    features = []
    events = [
        ("Bolivia", 1, 15),
        ("Ghana", 2, 53),
        ("India", 3, 68),
        ("Cambodia", 4, 30),
        ("Nigeria", 5, 18),
        ("Pakistan", 6, 28),
        ("Paraguay", 7, 67),
        ("Somalia", 8, 26),
        ("Spain", 9, 30),
        ("Sri-Lanka", 10, 42),
        ("USA", 11, 69),
        ("Colombia", 12, 0),
    ]
    for loc, fid, val_c in events:
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "location": loc,
                    "ID": fid,
                    "val_chip": val_c,
                    "train_chip": 100,
                    "VH_thresh": -20.0,
                    "s1_date": "2018/01/01",
                    "orbit": "ASCENDING",
                },
            }
        )

    geojson_file = tmp_path / "Sen1Floods11_Metadata.geojson"
    geojson_file.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8"
    )

    meta_dict = validate_geojson_metadata(geojson_file)
    assert len(meta_dict) == 12
    assert meta_dict["Colombia"]["val_chip"] == 0
    assert meta_dict["Cambodia"]["ID"] == 4


def test_validate_geojson_metadata_not_feature_collection(tmp_path):
    geojson_file = tmp_path / "bad_root.geojson"
    geojson_file.write_text(
        json.dumps({"type": "GeometryCollection", "features": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="GeoJSON top-level type must be 'FeatureCollection'"):
        validate_geojson_metadata(geojson_file)


def test_validate_geojson_metadata_missing_property(tmp_path):
    features = [
        {
            "type": "Feature",
            "properties": {
                "location": "Bolivia",
                "ID": 1,
                "val_chip": 15,
            },  # missing required properties
        }
    ]
    geojson_file = tmp_path / "missing_prop.geojson"
    geojson_file.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Expected exactly 12 features"):
        validate_geojson_metadata(geojson_file)


def test_validate_geojson_metadata_boolean_rejected(tmp_path):
    # In Python, bool is a subclass of int. Ensure boolean ID is strictly rejected.
    features = []
    events = [
        ("Bolivia", True, 15),  # Boolean where int expected
        ("Ghana", 2, 53),
        ("India", 3, 68),
        ("Cambodia", 4, 30),
        ("Nigeria", 5, 18),
        ("Pakistan", 6, 28),
        ("Paraguay", 7, 67),
        ("Somalia", 8, 26),
        ("Spain", 9, 30),
        ("Sri-Lanka", 10, 42),
        ("USA", 11, 69),
        ("Colombia", 12, 0),
    ]
    for loc, fid, val_c in events:
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "location": loc,
                    "ID": fid,
                    "val_chip": val_c,
                    "train_chip": 100,
                    "VH_thresh": -20.0,
                    "s1_date": "2018/01/01",
                    "orbit": "ASCENDING",
                },
            }
        )
    geojson_file = tmp_path / "bool_id.geojson"
    geojson_file.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8"
    )

    with pytest.raises(TypeError, match="Property 'ID' must be integer, got bool"):
        validate_geojson_metadata(geojson_file)


def test_validate_geojson_metadata_negative_chip_count_rejected(tmp_path):
    features = []
    events = [
        ("Bolivia", 1, -5),  # Negative val_chip
        ("Ghana", 2, 53),
        ("India", 3, 68),
        ("Cambodia", 4, 30),
        ("Nigeria", 5, 18),
        ("Pakistan", 6, 28),
        ("Paraguay", 7, 67),
        ("Somalia", 8, 26),
        ("Spain", 9, 30),
        ("Sri-Lanka", 10, 42),
        ("USA", 11, 69),
        ("Colombia", 12, 0),
    ]
    for loc, fid, val_c in events:
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "location": loc,
                    "ID": fid,
                    "val_chip": val_c,
                    "train_chip": 100,
                    "VH_thresh": -20.0,
                    "s1_date": "2018/01/01",
                    "orbit": "ASCENDING",
                },
            }
        )
    geojson_file = tmp_path / "neg_chip.geojson"
    geojson_file.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Negative val_chip count"):
        validate_geojson_metadata(geojson_file)


def test_validate_geojson_metadata_non_finite_vh_thresh_rejected(tmp_path):
    features = []
    events = [
        ("Bolivia", 1, 15),
        ("Ghana", 2, 53),
        ("India", 3, 68),
        ("Cambodia", 4, 30),
        ("Nigeria", 5, 18),
        ("Pakistan", 6, 28),
        ("Paraguay", 7, 67),
        ("Somalia", 8, 26),
        ("Spain", 9, 30),
        ("Sri-Lanka", 10, 42),
        ("USA", 11, 69),
        ("Colombia", 12, 0),
    ]
    for loc, fid, val_c in events:
        vh_val = float("inf") if loc == "Bolivia" else -20.0
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "location": loc,
                    "ID": fid,
                    "val_chip": val_c,
                    "train_chip": 100,
                    "VH_thresh": vh_val,
                    "s1_date": "2018/01/01",
                    "orbit": "ASCENDING",
                },
            }
        )
    geojson_file = tmp_path / "inf_vh.geojson"
    # Using JSON NaN/Inf string serialization
    data_str = json.dumps({"type": "FeatureCollection", "features": features}).replace(
        "Infinity", "1e9999"
    )
    geojson_file.write_text(data_str, encoding="utf-8")

    with pytest.raises(ValueError, match="Property 'VH_thresh' must be finite"):
        validate_geojson_metadata(geojson_file)


def test_validate_geojson_metadata_duplicate_ids(tmp_path):
    features = []
    for i in range(12):
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "location": "Bolivia" if i == 0 else "Ghana",
                    "ID": 1,
                    "val_chip": 10,
                    "train_chip": 10,
                    "VH_thresh": -20.0,
                    "s1_date": "2018/01/01",
                    "orbit": "ASC",
                },
            }
        )
    geojson_file = tmp_path / "dup_id.geojson"
    geojson_file.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Duplicate feature ID detected"):
        validate_geojson_metadata(geojson_file)


def test_validate_geojson_metadata_location_mismatch(tmp_path):
    features = []
    for i in range(1, 13):
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "location": "WrongLocation",
                    "ID": i,
                    "val_chip": 10,
                    "train_chip": 10,
                    "VH_thresh": -20.0,
                    "s1_date": "2018/01/01",
                    "orbit": "ASC",
                },
            }
        )
    geojson_file = tmp_path / "wrong_loc.geojson"
    geojson_file.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Location mismatch for ID"):
        validate_geojson_metadata(geojson_file)


# --- 6. Split Manifest & Event Leakage Classification Tests ---


def test_audit_splits_parsing_and_unknown_prefix_rejection(tmp_path):
    splits_dir = tmp_path / "splits" / "flood_handlabeled"
    splits_dir.mkdir(parents=True, exist_ok=True)

    def write_csv(name, count, prefix):
        lines = []
        for i in range(count):
            lines.append(f"{prefix}_{i:06d}_S1Hand.tif,{prefix}_{i:06d}_LabelHand.tif\n")
        (splits_dir / name).write_text("".join(lines), encoding="utf-8")

    write_csv("flood_bolivia_data.csv", 15, "Bolivia")
    write_csv("flood_train_data.csv", 252, "Ghana")
    write_csv("flood_valid_data.csv", 89, "India")
    write_csv("flood_test_data.csv", 90, "Mekong")

    all_chips, event_counts, records = audit_splits(splits_dir)
    assert len(all_chips) == 446
    assert event_counts["Bolivia"]["flood_bolivia_data.csv"] == 15
    assert event_counts["Cambodia"]["flood_test_data.csv"] == 90

    # Negative test: Unknown event prefix
    write_csv("flood_test_data.csv", 90, "UnknownRegion")
    with pytest.raises(ValueError, match="Unknown event prefix 'UnknownRegion'"):
        audit_splits(splits_dir)


def test_audit_splits_unexpected_file_rejected(tmp_path):
    splits_dir = tmp_path / "splits" / "flood_handlabeled"
    splits_dir.mkdir(parents=True, exist_ok=True)

    (splits_dir / "flood_bolivia_data.csv").write_text("", encoding="utf-8")
    (splits_dir / "extra_stray.csv").write_text("stray", encoding="utf-8")

    with pytest.raises(ValueError, match="Unexpected file in splits directory: extra_stray.csv"):
        audit_splits(splits_dir)


def test_audit_splits_mismatched_base_ids_rejected(tmp_path):
    splits_dir = tmp_path / "splits" / "flood_handlabeled"
    splits_dir.mkdir(parents=True, exist_ok=True)

    bad_csv = splits_dir / "flood_bolivia_data.csv"
    bad_csv.write_text("Bolivia_000001_S1Hand.tif,Bolivia_000002_LabelHand.tif\n", encoding="utf-8")

    with pytest.raises(
        ValueError, match="Row mismatch.*S1 'Bolivia_000001' != Label 'Bolivia_000002'"
    ):
        audit_splits(splits_dir, expected_split_manifests={"flood_bolivia_data.csv": 1})


def test_classify_event_leakage_all_six_categories():
    """Verify all 6 classes of disaster intelligence event leakage taxonomy."""
    # 1. Clean Geographic Holdout
    assert classify_event_leakage(15, 0, 0, 0) == "Clean Geographic Holdout"

    # 2. Geographic Holdout Contaminated by Random-Split Overlap (Critical invariant!)
    assert (
        classify_event_leakage(15, 10, 0, 0)
        == "Geographic Holdout Contaminated by Random-Split Overlap"
    )
    assert (
        classify_event_leakage(5, 5, 5, 5)
        == "Geographic Holdout Contaminated by Random-Split Overlap"
    )

    # 3. Tri-Split Overlap (Present in Train, Valid, and Test)
    assert (
        classify_event_leakage(0, 31, 11, 11)
        == "Tri-Split Overlap (Present in Train, Valid, and Test)"
    )

    # 4. Bi-Split Partial Overlap
    assert classify_event_leakage(0, 20, 10, 0) == "Bi-Split Partial Overlap"
    assert classify_event_leakage(0, 0, 15, 15) == "Bi-Split Partial Overlap"

    # 5. Single Random Partition
    assert classify_event_leakage(0, 50, 0, 0) == "Single Random Partition"
    assert classify_event_leakage(0, 0, 30, 0) == "Single Random Partition"
    assert classify_event_leakage(0, 0, 0, 25) == "Single Random Partition"

    # 6. Other Unexpected Combination
    assert classify_event_leakage(0, 0, 0, 0) == "Other Unexpected Combination"


# --- 7. Streaming SAR Statistics & Edge Cases ---


def test_streaming_sar_stats_valid():
    stats = StreamingBandStats("VV")
    np.random.seed(42)
    data = np.random.normal(loc=-15.0, scale=3.0, size=(100, 100)).astype(np.float32)
    stats.update(data)

    res = stats.finalize()
    assert res["valid_pixel_count"] == 10000
    assert -15.5 < res["mean_value"] < -14.5
    assert 2.8 < res["std_value"] < 3.2
    assert res["percentiles"]["p50"] < res["percentiles"]["p95"]
    assert res["percentile_status"]["p50"] == "APPROXIMATE_HISTOGRAM_BIN"


def test_streaming_sar_stats_non_finite_filtered():
    stats = StreamingBandStats("VV")
    # Feed array with NaN and Inf
    data = np.array([-15.0, np.nan, np.inf, -np.inf, -10.0], dtype=np.float32)
    stats.update(data)

    res = stats.finalize()
    assert res["valid_pixel_count"] == 2  # Only -15.0 and -10.0
    assert res["min_value"] == -15.0
    assert res["max_value"] == -10.0
    assert res["mean_value"] == -12.5


def test_streaming_sar_stats_empty_data():
    stats = StreamingBandStats("VV")
    stats.update(np.array([], dtype=np.float32))

    res = stats.finalize()
    assert res["valid_pixel_count"] == 0
    assert res["min_value"] is None
    assert res["mean_value"] is None
    assert res["percentile_status"] == "EMPTY_DATA"


def test_streaming_sar_stats_right_edge_inclusive():
    # Bin max is 10.0
    stats = StreamingBandStats("VV", bin_min=-10.0, bin_max=10.0, bin_step=1.0)
    data = np.array([10.0], dtype=np.float32)
    stats.update(data)

    res = stats.finalize()
    assert res["valid_pixel_count"] == 1
    assert res["histogram_bounds"]["overflow_pixels"] == 0  # 10.0 included in top bin, not overflow


def test_streaming_sar_stats_known_array_boundaries():
    stats = StreamingBandStats("VV", bin_min=-10.0, bin_max=10.0, bin_step=1.0)
    data = np.array([-15.0, -15.0, -5.0, 0.0, 5.0, 15.0, 15.0], dtype=np.float32)
    stats.update(data)

    res = stats.finalize()
    assert res["valid_pixel_count"] == 7
    assert res["histogram_bounds"]["underflow_pixels"] == 2
    assert res["histogram_bounds"]["overflow_pixels"] == 2

    assert res["percentiles"]["p01"] is None
    assert "UNDERFLOW_BOUNDED" in res["percentile_status"]["p01"]

    assert res["percentiles"]["p50"] is not None
    assert res["percentile_status"]["p50"] == "APPROXIMATE_HISTOGRAM_BIN"

    assert res["percentiles"]["p99"] is None
    assert "OVERFLOW_BOUNDED" in res["percentile_status"]["p99"]


# --- 8. Synthetic Raster Profile & Validity Mask Tests ---


def test_raster_mask_aware_pixel_exclusion(tmp_path):
    s1_path = tmp_path / "masked_s1.tif"
    profile = {
        "driver": "GTiff",
        "height": 10,
        "width": 10,
        "count": 2,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": from_bounds(0, 0, 1, 1, 10, 10),
        "nodata": -9999.0,
    }
    with rasterio.open(s1_path, "w", **profile) as dst:
        data = np.full((2, 10, 10), -15.0, dtype=np.float32)
        dst.write(data)
        # Create mask: left half 255 (valid), right half 0 (invalid)
        mask = np.zeros((10, 10), dtype=np.uint8)
        mask[:, :5] = 255
        dst.write_mask(mask)

    with rasterio.open(s1_path) as src:
        b1 = src.read(1)
        m1 = src.read_masks(1)
        valid_pixels = b1[m1 > 0]
        assert len(valid_pixels) == 50


def test_raster_crs_mismatch_detected(tmp_path, monkeypatch):
    """Verify production verifier rejects CRS mismatch."""
    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )
    chips = [("Bolivia_000001", "flood_bolivia_data.csv")]
    split_manifests = create_synthetic_dataset_tree(
        target_root, chips, s1_crs="EPSG:4326", lbl_crs="EPSG:3857"
    )
    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)
    assert res["status"] == "FAILED"
    assert any("CRS mismatch in chip Bolivia_000001" in err for err in res["errors"])


def test_raster_transform_mismatch_detected(tmp_path, monkeypatch):
    """Verify production verifier rejects transform mismatch."""
    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )
    chips = [("Bolivia_000001", "flood_bolivia_data.csv")]
    bad_t = from_bounds(10, 10, 11, 11, 512, 512)
    split_manifests = create_synthetic_dataset_tree(target_root, chips, lbl_transform=bad_t)
    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)
    assert res["status"] == "FAILED"
    assert any("Affine transform mismatch in chip Bolivia_000001" in err for err in res["errors"])


def test_raster_bounds_mismatch_detected(tmp_path, monkeypatch):
    """Verify production verifier rejects bounds mismatch."""
    from rasterio.coords import BoundingBox

    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )
    chips = [("Bolivia_000001", "flood_bolivia_data.csv")]
    split_manifests = create_synthetic_dataset_tree(target_root, chips)
    orig_bounds = rasterio.io.DatasetReader.bounds
    monkeypatch.setattr(
        rasterio.io.DatasetReader,
        "bounds",
        property(
            lambda self: (
                BoundingBox(99.0, 99.0, 100.0, 100.0)
                if "LabelHand" in self.name
                else orig_bounds.__get__(self)
            )
        ),
    )
    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)
    assert res["status"] == "FAILED"
    assert any("Bounding box mismatch in chip Bolivia_000001" in err for err in res["errors"])


# --- 9. Synthetic Dataset Integration Tests directly invoking run_full_raster_audit ---


def create_synthetic_dataset_tree(
    root: Path,
    chips: list[tuple[str, str]],  # (chip_id, split_name)
    s1_crs="EPSG:4326",
    lbl_crs="EPSG:4326",
    jrc_crs="EPSG:4326",
    s1_transform=None,
    lbl_transform=None,
    jrc_transform=None,
    jrc_dtype="uint8",
    s1_nodata=-9999.0,
    lbl_nodata=-1,
    jrc_nodata=255,
    label_values=(-1, 0, 1),
    mask_right_half=False,
    include_extra_s1_file=False,
    chip_nodata_override: dict[str, float] | None = None,
) -> dict[str, int]:
    """Helper creating a full synthetic directory hierarchy conforming to Sen1Floods11 specs."""
    s1_dir = root / "data" / "flood_events" / "HandLabeled" / "S1Hand"
    lbl_dir = root / "data" / "flood_events" / "HandLabeled" / "LabelHand"
    jrc_dir = root / "data" / "flood_events" / "HandLabeled" / "JRCWaterHand"
    splits_dir = root / "splits" / "flood_handlabeled"
    audit_dir = root / "audit"

    for d in (s1_dir, lbl_dir, jrc_dir, splits_dir, audit_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Write gcs_manifest.json
    manifest = []
    for cid, _ in chips:
        manifest.extend(
            [
                {
                    "name": f"v1.1/data/flood_events/HandLabeled/S1Hand/{cid}_S1Hand.tif",
                    "size": 512 * 512 * 2 * 4,  # will update after files are written
                },
                {
                    "name": f"v1.1/data/flood_events/HandLabeled/LabelHand/{cid}_LabelHand.tif",
                    "size": 512 * 512 * 1 * 2,
                },
                {
                    "name": (
                        f"v1.1/data/flood_events/HandLabeled/JRCWaterHand/"
                        f"{cid}_JRCWaterHand.tif"
                    ),
                    "size": 512 * 512 * 1 * 1,
                },
            ]
        )
    for sp_name in (
        "flood_bolivia_data.csv",
        "flood_train_data.csv",
        "flood_valid_data.csv",
        "flood_test_data.csv",
    ):
        manifest.append(
            {"name": f"v1.1/splits/flood_handlabeled/{sp_name}", "size": 0}
        )
    manifest.append(
        {"name": "v1.1/Sen1Floods11_Metadata.geojson", "size": 0}
    )
    (audit_dir / "gcs_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # 2. Group chips by split and write split CSVs
    split_manifests = {
        "flood_bolivia_data.csv": 0,
        "flood_train_data.csv": 0,
        "flood_valid_data.csv": 0,
        "flood_test_data.csv": 0,
    }
    split_rows: dict[str, list[str]] = {k: [] for k in split_manifests}
    event_val_counts = {
        "Bolivia": 0,
        "Ghana": 0,
        "India": 0,
        "Cambodia": 0,
        "Nigeria": 0,
        "Pakistan": 0,
        "Paraguay": 0,
        "Somalia": 0,
        "Spain": 0,
        "Sri-Lanka": 0,
        "USA": 0,
        "Colombia": 0,
    }

    for cid, sp in chips:
        split_manifests[sp] += 1
        split_rows[sp].append(f"{cid}_S1Hand.tif,{cid}_LabelHand.tif\n")
        prefix = cid.split("_")[0]
        ev_name = "Cambodia" if prefix == "Mekong" else prefix
        event_val_counts[ev_name] += 1

    for sp_name, rows in split_rows.items():
        (splits_dir / sp_name).write_text("".join(rows), encoding="utf-8")

    # 3. Write Sen1Floods11_Metadata.geojson
    features = []
    events_order = [
        ("Bolivia", 1),
        ("Ghana", 2),
        ("India", 3),
        ("Cambodia", 4),
        ("Nigeria", 5),
        ("Pakistan", 6),
        ("Paraguay", 7),
        ("Somalia", 8),
        ("Spain", 9),
        ("Sri-Lanka", 10),
        ("USA", 11),
        ("Colombia", 12),
    ]
    for loc, fid in events_order:
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "location": loc,
                    "ID": fid,
                    "val_chip": event_val_counts[loc],
                    "train_chip": 100,
                    "VH_thresh": -20.0,
                    "s1_date": "2018/01/01",
                    "orbit": "ASCENDING",
                },
            }
        )
    meta_path = root / "Sen1Floods11_Metadata.geojson"
    meta_path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8"
    )

    # 4. Write Rasters
    base_trans = from_bounds(0, 0, 1, 1, 512, 512)
    s1_t = s1_transform or base_trans
    lbl_t = lbl_transform or base_trans
    jrc_t = jrc_transform or base_trans

    profile_s1 = {
        "driver": "GTiff",
        "height": 512,
        "width": 512,
        "count": 2,
        "dtype": "float32",
        "crs": s1_crs,
        "transform": s1_t,
        "nodata": s1_nodata,
    }
    profile_lbl = {
        "driver": "GTiff",
        "height": 512,
        "width": 512,
        "count": 1,
        "dtype": "int16",
        "crs": lbl_crs,
        "transform": lbl_t,
        "nodata": lbl_nodata,
    }
    profile_jrc = {
        "driver": "GTiff",
        "height": 512,
        "width": 512,
        "count": 1,
        "dtype": jrc_dtype,
        "crs": jrc_crs,
        "transform": jrc_t,
        "nodata": jrc_nodata,
    }

    for _idx, (cid, _) in enumerate(chips):
        p_s1 = profile_s1.copy()
        if chip_nodata_override and cid in chip_nodata_override:
            p_s1["nodata"] = chip_nodata_override[cid]

        # S1 file
        with rasterio.open(s1_dir / f"{cid}_S1Hand.tif", "w", **p_s1) as dst:
            s1_arr = np.full((2, 512, 512), -15.0, dtype=np.float32)
            dst.write(s1_arr)

        # Label file
        with rasterio.open(lbl_dir / f"{cid}_LabelHand.tif", "w", **profile_lbl) as dst:
            lbl_arr = np.zeros((1, 512, 512), dtype=np.int16)
            # Fill with designated label values
            lbl_arr[0, :200, :] = label_values[0]  # e.g. -1
            lbl_arr[0, 200:400, :] = label_values[1]  # e.g. 0
            lbl_arr[0, 400:, :] = label_values[2]  # e.g. 1
            dst.write(lbl_arr)
            if mask_right_half:
                mask = np.zeros((512, 512), dtype=np.uint8)
                mask[:, :256] = 255
                dst.write_mask(mask)

        # JRC file
        with rasterio.open(jrc_dir / f"{cid}_JRCWaterHand.tif", "w", **profile_jrc) as dst:
            jrc_arr = np.zeros((1, 512, 512), dtype=jrc_dtype)
            dst.write(jrc_arr)

    # Update manifest with exact actual file sizes and checksums
    updated_manifest = []
    for item in manifest:
        clean_rel = Path(item["name"]).relative_to("v1.1")
        fpath = root / clean_rel
        actual_size = fpath.stat().st_size
        actual_md5 = compute_md5_b64(fpath)
        actual_crc = compute_crc32c_b64(fpath)
        c_type = "image/tiff"
        if item["name"].endswith(".csv"):
            c_type = "text/csv"
        elif item["name"].endswith(".geojson"):
            c_type = "application/geo+json"
        updated_manifest.append(
            {
                "name": item["name"],
                "size": actual_size,
                "md5Hash": actual_md5,
                "crc32c": actual_crc,
                "mediaLink": f"https://storage.googleapis.com/sen1floods11/{clean_rel.as_posix()}",
                "generation": "1234567890",
                "contentType": c_type,
            }
        )
    (audit_dir / "gcs_manifest.json").write_text(json.dumps(updated_manifest), encoding="utf-8")

    if include_extra_s1_file:
        (s1_dir / "stray_file.txt").write_text("extra stray", encoding="utf-8")

    return split_manifests


def test_integration_full_audit_passes(tmp_path, monkeypatch):
    """Integration test proving run_full_raster_audit passes 100% on valid data."""
    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    chips = [
        ("Bolivia_000001", "flood_bolivia_data.csv"),
        ("Ghana_000001", "flood_train_data.csv"),
        ("India_000001", "flood_valid_data.csv"),
        ("Mekong_000001", "flood_test_data.csv"),
    ]
    split_manifests = create_synthetic_dataset_tree(target_root, chips)

    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)

    assert res["status"] == "PASSED"
    assert len(res["errors"]) == 0
    assert res["checks"]["metadata_validation"]["status"] == "PASSED"
    assert res["checks"]["split_manifests"]["status"] == "PASSED"
    assert res["checks"]["file_structure_and_counts"]["status"] == "PASSED"
    assert res["checks"]["raster_census_and_profiles"]["status"] == "PASSED"
    assert res["checks"]["artifacts_generation"]["status"] == "PASSED"

    # Verify all 6 verification artifacts exist on disk
    audit_dir = target_root / "audit"
    expected_artifacts = [
        "checksums.sha256",
        "raster_inventory.csv",
        "event_distribution.csv",
        "label_distribution.csv",
        "sar_band_statistics.json",
        "verification_report.json",
    ]
    for art in expected_artifacts:
        assert (audit_dir / art).exists()


def test_integration_crs_mismatch_fails(tmp_path, monkeypatch):
    """Negative integration test: CRS mismatch between S1 and Label triggers FAILED status."""
    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    chips = [("Bolivia_000001", "flood_bolivia_data.csv")]
    split_manifests = create_synthetic_dataset_tree(
        target_root, chips, s1_crs="EPSG:4326", lbl_crs="EPSG:3857"
    )

    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)

    assert res["status"] == "FAILED"
    assert any("CRS mismatch in chip Bolivia_000001" in err for err in res["errors"])


def test_integration_transform_mismatch_fails(tmp_path, monkeypatch):
    """Negative integration test: Affine transform mismatch triggers FAILED status."""
    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    chips = [("Bolivia_000001", "flood_bolivia_data.csv")]
    bad_t = from_bounds(5, 5, 6, 6, 512, 512)
    split_manifests = create_synthetic_dataset_tree(target_root, chips, jrc_transform=bad_t)

    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)

    assert res["status"] == "FAILED"
    assert any("Affine transform mismatch in chip Bolivia_000001" in err for err in res["errors"])


def test_integration_bounds_mismatch_fails(tmp_path, monkeypatch):
    """Negative integration test: Bounding box mismatch triggers FAILED status."""
    from rasterio.coords import BoundingBox

    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    chips = [("Bolivia_000001", "flood_bolivia_data.csv")]
    split_manifests = create_synthetic_dataset_tree(target_root, chips)

    # Monkeypatch bounds on Label reader to simulate bounds metadata mismatch
    orig_bounds = rasterio.io.DatasetReader.bounds
    monkeypatch.setattr(
        rasterio.io.DatasetReader,
        "bounds",
        property(
            lambda self: (
                BoundingBox(99.0, 99.0, 100.0, 100.0)
                if "LabelHand" in self.name
                else orig_bounds.__get__(self)
            )
        ),
    )

    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)

    assert res["status"] == "FAILED"
    assert any("Bounding box mismatch in chip Bolivia_000001" in err for err in res["errors"])


def test_integration_jrc_dtype_mismatch_fails(tmp_path, monkeypatch):
    """Negative integration test: JRC dtype int32 instead of uint8 triggers FAILED status."""
    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    chips = [("Bolivia_000001", "flood_bolivia_data.csv")]
    split_manifests = create_synthetic_dataset_tree(target_root, chips, jrc_dtype="int32")

    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)

    assert res["status"] == "FAILED"
    assert any("JRC band/dtype error" in err for err in res["errors"])


def test_integration_label_mask_accounting(tmp_path, monkeypatch):
    """Integration test verifying read_masks() excludes masked pixels from valid water/nonwater."""
    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    chips = [("Bolivia_000001", "flood_bolivia_data.csv")]
    split_manifests = create_synthetic_dataset_tree(target_root, chips, mask_right_half=True)

    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)

    assert res["status"] == "PASSED"
    census = res["checks"]["raster_census_and_profiles"]
    total_pixels = 512 * 512
    # In create_synthetic_dataset_tree with mask_right_half=True:
    # rows 0..199 are NoData (-1) across all cols.
    # rows 200..511 (312 rows) have non-negative labels (0 or 1).
    # Mask is 255 for cols 0..255 (256 cols) and 0 for cols 256..511.
    # Valid pixels = 312 rows * 256 cols = 79,872 pixels.
    assert census["valid_pixels"] == (312 * 256)
    assert census["total_pixels"] == total_pixels
    nodata_pixels = total_pixels - census["valid_pixels"]
    assert nodata_pixels == (total_pixels - 79872)


def test_integration_unexpected_label_value_fails(tmp_path, monkeypatch):
    """Negative integration test: Label containing illegal value 2 triggers FAILED status."""
    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    chips = [("Bolivia_000001", "flood_bolivia_data.csv")]
    split_manifests = create_synthetic_dataset_tree(target_root, chips, label_values=(-1, 0, 2))

    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)

    assert res["status"] == "FAILED"
    assert any("Illegal values in Bolivia_000001_LabelHand.tif" in err for err in res["errors"])


def test_integration_inconsistent_nodata_fails(tmp_path, monkeypatch):
    """Negative integration test: Inconsistent S1 NoData metadata triggers FAILED status."""
    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    chips = [
        ("Bolivia_000001", "flood_bolivia_data.csv"),
        ("Bolivia_000002", "flood_bolivia_data.csv"),
    ]
    # Override Bolivia_000002 to have nodata=0.0 while Bolivia_000001 has nodata=-9999.0
    split_manifests = create_synthetic_dataset_tree(
        target_root, chips, chip_nodata_override={"Bolivia_000002": 0.0}
    )

    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)

    assert res["status"] == "FAILED"
    assert any("Inconsistent S1 NoData metadata" in err for err in res["errors"])


def test_integration_unexpected_file_in_raster_dir_fails(tmp_path, monkeypatch):
    """Negative integration test: Stray extra file in S1Hand directory triggers FAILED status."""
    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    chips = [("Bolivia_000001", "flood_bolivia_data.csv")]
    split_manifests = create_synthetic_dataset_tree(target_root, chips, include_extra_s1_file=True)

    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)

    assert res["status"] == "FAILED"
    assert any(
        "Unexpected file in S1Hand directory: stray_file.txt" in err for err in res["errors"]
    )


def test_integration_mid_audit_failure_reports_only_written_artifacts(tmp_path, monkeypatch):
    """Test failure marks unreached checks UNREACHED and lists only written artifacts."""
    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    chips = [("Bolivia_000001", "flood_bolivia_data.csv")]
    # Induce failure at raster census phase (CRS mismatch)
    split_manifests = create_synthetic_dataset_tree(
        target_root, chips, s1_crs="EPSG:4326", lbl_crs="EPSG:3857"
    )

    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)

    assert res["status"] == "FAILED"
    # Raster census failed, so artifacts_generation was UNREACHED
    assert res["checks"]["raster_census_and_profiles"] == "UNREACHED"
    assert res["checks"]["artifacts_generation"] == "UNREACHED"

    # Verification report must still be written
    report_file = target_root / "audit" / "verification_report.json"
    assert report_file.exists()
    report_json = json.loads(report_file.read_text(encoding="utf-8"))
    assert report_json["status"] == "FAILED"
    # Only verification_report.json itself was written, no prior artifacts
    assert report_json["audit_artifacts_inventory"]["verification_artifacts"] == [
        "audit/verification_report.json"
    ]


# --- 11. Additional Verifier Edge Cases ---


def test_verifier_manifest_reconciliation_failures(tmp_path, monkeypatch):
    """Verify manifest reconciliation catches size/hash mismatches, missing/unexpected items."""
    from scripts.verify_sen1floods11 import reconcile_gcs_manifest

    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    chips = [("Bolivia_000001", "flood_bolivia_data.csv")]
    split_manifests = create_synthetic_dataset_tree(target_root, chips)
    manifest_path = target_root / "audit" / "gcs_manifest.json"
    manifest_items = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Size mismatch
    bad_size_items = [dict(it) for it in manifest_items]
    bad_size_items[0]["size"] = bad_size_items[0]["size"] + 999
    manifest_path.write_text(json.dumps(bad_size_items), encoding="utf-8")
    with pytest.raises(ValueError, match="Local file size mismatch"):
        reconcile_gcs_manifest(manifest_path, target_root, expected_split_manifests=split_manifests)

    # 2. MD5 mismatch (valid 16-byte base64)
    bad_md5_items = [dict(it) for it in manifest_items]
    bad_md5_items[0]["md5Hash"] = compute_md5_b64_from_bytes(b"corrupted_md5!!")
    manifest_path.write_text(json.dumps(bad_md5_items), encoding="utf-8")
    with pytest.raises(ValueError, match="MD5 mismatch"):
        reconcile_gcs_manifest(manifest_path, target_root, expected_split_manifests=split_manifests)

    # 3. CRC32C mismatch (valid 4-byte base64)
    bad_crc_items = [dict(it) for it in manifest_items]
    bad_crc_items[0]["crc32c"] = compute_crc32c_b64_from_bytes(b"corrupted_crc!!")
    manifest_path.write_text(json.dumps(bad_crc_items), encoding="utf-8")
    with pytest.raises(ValueError, match="CRC32C mismatch"):
        reconcile_gcs_manifest(manifest_path, target_root, expected_split_manifests=split_manifests)

    # 4. Missing manifest item on disk (delete an existing expected file)
    manifest_path.write_text(json.dumps(manifest_items), encoding="utf-8")
    target_s1 = (
        target_root
        / "data"
        / "flood_events"
        / "HandLabeled"
        / "S1Hand"
        / "Bolivia_000001_S1Hand.tif"
    )
    orig_s1_bytes = target_s1.read_bytes()
    target_s1.unlink()
    with pytest.raises(FileNotFoundError, match="Manifest object missing locally"):
        reconcile_gcs_manifest(manifest_path, target_root, expected_split_manifests=split_manifests)
    # Recreate target_s1 to restore state for subsequent assertions
    target_s1.write_bytes(orig_s1_bytes)

    # 5. Duplicate manifest entry
    dup_items = [dict(it) for it in manifest_items] + [dict(manifest_items[0])]
    manifest_path.write_text(json.dumps(dup_items), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate object name in acquisition manifest"):
        reconcile_gcs_manifest(manifest_path, target_root, expected_split_manifests=split_manifests)

    # 6. Omitted manifest entry (manifest missing an expected object)
    omitted_items = [dict(it) for it in manifest_items if "S1Hand" not in it["name"]]
    manifest_path.write_text(json.dumps(omitted_items), encoding="utf-8")
    with pytest.raises(ValueError, match="expected objects omitted"):
        reconcile_gcs_manifest(manifest_path, target_root, expected_split_manifests=split_manifests)

    # 7. Unexpected manifest entry (manifest contains extra stray object)
    stray_path = (
        target_root
        / "data"
        / "flood_events"
        / "HandLabeled"
        / "S1Hand"
        / "extra_stray_S1Hand.tif"
    )
    stray_payload = b"stray_bytes"
    stray_path.write_bytes(stray_payload)
    unexpected_items = [dict(it) for it in manifest_items]
    unexpected_items.append(
        {
            "name": "v1.1/data/flood_events/HandLabeled/S1Hand/extra_stray_S1Hand.tif",
            "size": len(stray_payload),
            "mediaLink": "https://storage.googleapis.com/test",
            "generation": "1234567890",
            "md5Hash": compute_md5_b64_from_bytes(stray_payload),
            "crc32c": compute_crc32c_b64_from_bytes(stray_payload),
        }
    )
    manifest_path.write_text(json.dumps(unexpected_items), encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected objects"):
        reconcile_gcs_manifest(manifest_path, target_root, expected_split_manifests=split_manifests)
    stray_path.unlink()


def test_streaming_sar_stats_extreme_large_finite_values():
    """Verify pre-classification prevents integer overflow on extreme large finite floats."""
    stats = StreamingBandStats("VV")
    extreme_vals = np.array([-1e30, -1e10, 1e10, 1e30], dtype=np.float32)
    stats.update(extreme_vals)
    res = stats.finalize()
    assert res["valid_pixel_count"] == 4
    assert res["histogram_bounds"]["underflow_pixels"] == 2
    assert res["histogram_bounds"]["overflow_pixels"] == 2


def test_nodata_none_baseline_and_nan_behavior():
    """Verify compare_nodata_values correctly distinguishes None, handles NaN."""
    from scripts.verify_sen1floods11 import compare_nodata_values

    assert compare_nodata_values(None, None) is True
    assert compare_nodata_values(None, -9999.0) is False
    assert compare_nodata_values(-9999.0, None) is False
    assert compare_nodata_values(-9999.0, -9999.0) is True
    assert compare_nodata_values(float("nan"), float("nan")) is True
    assert compare_nodata_values(float("nan"), 0.0) is False
    assert compare_nodata_values(0.0, float("nan")) is False
    assert compare_nodata_values(np.float32("nan"), np.float32("nan")) is True
    assert compare_nodata_values(np.float64("nan"), np.float64("nan")) is True
    assert compare_nodata_values(np.float32("nan"), float("nan")) is True
    assert compare_nodata_values(float("nan"), np.float32("nan")) is True
    assert compare_nodata_values(np.float32("nan"), 0.0) is False
    assert compare_nodata_values(0.0, np.float32("nan")) is False
    assert compare_nodata_values(np.float32(1.0), 1.0) is True
    assert compare_nodata_values(np.int16(-1), -1) is True
    assert compare_nodata_values(np.int16(-1), np.float32(-1.0)) is True
    assert compare_nodata_values(np.float64(-9999.0), -9999.0) is True


def test_integration_verification_report_write_failure_cleans_up(tmp_path, monkeypatch):
    """Test simulating verification_report.json write/atomic promotion failure."""
    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    chips = [
        ("Bolivia_000001", "flood_bolivia_data.csv"),
        ("Ghana_000001", "flood_train_data.csv"),
        ("India_000001", "flood_valid_data.csv"),
        ("Mekong_000001", "flood_test_data.csv"),
    ]
    split_manifests = create_synthetic_dataset_tree(target_root, chips)

    # Intercept os.replace when promoting verification_report.json.tmp to simulate failure
    orig_replace = os.replace

    def mock_replace(src, dst):
        if "verification_report.json" in str(dst):
            raise OSError("Simulated disk write failure during verification report atomic replace")
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", mock_replace)

    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)

    assert res["status"] == "FAILED"
    assert any("Fatal error writing verification report artifact" in err for err in res["errors"])
    assert (
        "audit/verification_report.json"
        not in res["audit_artifacts_inventory"]["verification_artifacts"]
    )

    audit_dir = target_root / "audit"
    # verification_report.json must not exist
    assert not (audit_dir / "verification_report.json").exists()
    # verification_report.json.tmp must have been cleaned up
    assert not (audit_dir / "verification_report.json.tmp").exists()


def test_transforms_and_bounds_tolerance_helpers():
    """Verify ULP-level float64 rounding is accepted while larger shifts are rejected."""
    from affine import Affine
    from rasterio.coords import BoundingBox

    from scripts.verify_sen1floods11 import bounds_close, transforms_close

    t1 = Affine(8.983152841195215e-05, 0.0, -65.26512067407877, 0.0, -8.983152841195215e-05, -14.2)
    t_ulp = Affine(
        8.983152841195857e-05, 0.0, -65.26512067407877, 0.0, -8.983152841195857e-05, -14.2
    )
    t_shift = Affine(
        8.983152841195215e-05, 0.0, -65.264, 0.0, -8.983152841195215e-05, -14.2
    )

    assert transforms_close(t1, t_ulp) is True
    assert transforms_close(t1, t_shift) is False

    b1 = BoundingBox(-65.26512067407877, -14.258060189545045, -65.21912693153185, -14.212)
    b_ulp = BoundingBox(-65.26512067407877, -14.258060189545049, -65.21912693153185, -14.212)
    b_shift = BoundingBox(-65.26512067407877, -14.257, -65.21912693153185, -14.212)

    assert bounds_close(b1, b_ulp) is True
    assert bounds_close(b1, b_shift) is False


def test_integration_ulp_transform_and_nan_nodata_strict_json(tmp_path, monkeypatch):
    """Integration test: 1e-14 ULP transform delta and NaN S1 NoData pass strict JSON audit."""
    from affine import Affine

    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    t_s1 = Affine(8.983152841195215e-05, 0.0, -65.26512067407877, 0.0, -8.983152841195215e-05, 1.0)
    t_lbl = Affine(8.983152841195857e-05, 0.0, -65.26512067407877, 0.0, -8.983152841195857e-05, 1.0)

    chips = [("Bolivia_000001", "flood_bolivia_data.csv")]
    split_manifests = create_synthetic_dataset_tree(
        target_root,
        chips,
        s1_transform=t_s1,
        lbl_transform=t_lbl,
        jrc_transform=t_lbl,
        s1_nodata=float("nan"),
        lbl_nodata=None,
    )

    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)
    assert res["status"] == "PASSED"
    assert res["checks"]["raster_census_and_profiles"]["s1_nodata_metadata"] == "NaN"

    # Parse report strictly rejecting bare NaN tokens
    report_text = (target_root / "audit" / "verification_report.json").read_text(encoding="utf-8")

    def reject_nan_const(val):
        raise ValueError(f"Non-standard JSON constant found: {val}")

    parsed_report = json.loads(report_text, parse_constant=reject_nan_const)
    assert parsed_report["checks"]["raster_census_and_profiles"]["s1_nodata_metadata"] == "NaN"


def test_integration_known_ghana_label_nodata_exception(tmp_path, monkeypatch):
    """Integration test: Ghana_24858_LabelHand nodata=0.0 anomaly is logged safely."""
    target_root = tmp_path / "AEGIS-DATA" / "raw" / "sen1floods11"
    monkeypatch.setattr(
        "scripts.verify_sen1floods11.get_authorized_base_dir", lambda: tmp_path / "AEGIS-DATA"
    )

    chips = [
        ("Bolivia_000001", "flood_bolivia_data.csv"),
        ("Ghana_24858", "flood_train_data.csv"),
    ]
    split_manifests = create_synthetic_dataset_tree(
        target_root,
        chips,
        lbl_nodata=None,
        label_values=(0, 0, 1),
    )

    # Set nodata=0.0 on Ghana_24858_LabelHand.tif and refresh manifest entry
    ghana_lbl = (
        target_root
        / "data"
        / "flood_events"
        / "HandLabeled"
        / "LabelHand"
        / "Ghana_24858_LabelHand.tif"
    )
    with rasterio.open(ghana_lbl) as src:
        profile = src.profile.copy()
        data = src.read(1)
    profile["nodata"] = 0.0
    with rasterio.open(ghana_lbl, "w", **profile) as dst:
        dst.write(data, 1)

    manifest_path = target_root / "audit" / "gcs_manifest.json"
    manifest_items = json.loads(manifest_path.read_text(encoding="utf-8"))
    for it in manifest_items:
        if it["name"].endswith("Ghana_24858_LabelHand.tif"):
            it["size"] = ghana_lbl.stat().st_size
            it["md5Hash"] = compute_md5_b64(ghana_lbl)
            it["crc32c"] = compute_crc32c_b64(ghana_lbl)
    manifest_path.write_text(json.dumps(manifest_items), encoding="utf-8")

    res = run_full_raster_audit(target_root, expected_split_manifests=split_manifests)
    assert res["status"] == "PASSED"
    anomalies = res["checks"]["raster_census_and_profiles"]["known_upstream_anomalies"]
    assert len(anomalies) == 1
    assert anomalies[0]["chip_id"] == "Ghana_24858"
    assert anomalies[0]["observed_nodata"] == 0.0
    # All pixels across both chips are valid non-water (0) or water (1), 0 NoData pixels
    assert res["checks"]["raster_census_and_profiles"]["valid_pixels"] == 2 * 512 * 512
