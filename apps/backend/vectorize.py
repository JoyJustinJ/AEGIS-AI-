"""
apps/backend/vectorize.py

Geospatial polygonization, exact WGS84 geodesic flood-area calculation,
and fast RGBA PNG overlay rendering for predicted flood GeoTIFF masks.
"""

from __future__ import annotations

import os
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pyproj
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform_bounds
from shapely.geometry import mapping, shape
from shapely.ops import transform as shapely_transform


def _write_rgba_png(png_path: Path, rgba: np.ndarray) -> Path:
    """Write an (H, W, 4) uint8 RGBA array to a PNG file using stdlib zlib."""
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 4) uint8 RGBA array, got {rgba.shape} {rgba.dtype}")

    height, width, _ = rgba.shape
    raw_rows = b"".join(b"\x00" + rgba[y].tobytes() for y in range(height))
    compressed = zlib.compress(raw_rows, level=6)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )

    png_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = png_path.with_suffix(".tmp")
    try:
        with open(tmp_path, "wb") as f:
            f.write(png_bytes)
        os.replace(tmp_path, png_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return png_path


def vectorize_flood_mask(
    mask_tif_path: Path,
    max_features: int = 500,
) -> tuple[dict[str, Any], float, list[float]]:
    """
    Polygonize water (value == 1) regions from a binary flood GeoTIFF, reproject
    to WGS84 (EPSG:4326) if needed, and compute exact geodesic flood area in km^2.

    Returns:
        (geojson_feature_collection, total_flood_area_km2, [west, south, east, north])
    """
    geod = pyproj.Geod(ellps="WGS84")

    with rasterio.open(mask_tif_path) as src:
        mask_arr = src.read(1)
        src_crs = src.crs
        src_transform = src.transform

        if src_crs is None:
            raise ValueError(f"GeoTIFF missing CRS: {mask_tif_path}")

        wgs84 = rasterio.crs.CRS.from_epsg(4326)
        west, south, east, north = transform_bounds(src_crs, wgs84, *src.bounds)
        bounds_wgs84 = [float(west), float(south), float(east), float(north)]

        transformer: pyproj.Transformer | None = None
        if src_crs != wgs84:
            transformer = pyproj.Transformer.from_crs(src_crs, wgs84, always_xy=True)

        poly_records: list[tuple[float, dict[str, Any]]] = []
        total_area_m2 = 0.0

        water_binary = (mask_arr == 1).astype(np.uint8)
        if np.any(water_binary):
            for geom_dict, val in shapes(
                water_binary, mask=(water_binary == 1), transform=src_transform
            ):
                if int(val) != 1:
                    continue
                geom = shape(geom_dict)
                if transformer is not None:
                    geom = shapely_transform(transformer.transform, geom)
                signed_area_m2, _ = geod.geometry_area_perimeter(geom)
                area_m2 = abs(float(signed_area_m2))
                total_area_m2 += area_m2
                poly_records.append((area_m2, mapping(geom)))

    # Sort largest flood polygons first so GeoJSON payloads remain responsive for web maps
    poly_records.sort(key=lambda item: item[0], reverse=True)
    features = [
        {
            "type": "Feature",
            "properties": {
                "class": "flood_water",
                "area_m2": round(area_m2, 2),
                "area_km2": round(area_m2 / 1_000_000.0, 6),
            },
            "geometry": geom_json,
        }
        for area_m2, geom_json in poly_records[:max_features]
    ]

    fc: dict[str, Any] = {
        "type": "FeatureCollection",
        "features": features,
        "properties": {
            "total_polygons": len(poly_records),
            "returned_polygons": len(features),
        },
    }
    total_area_km2 = total_area_m2 / 1_000_000.0
    return fc, total_area_km2, bounds_wgs84


def render_flood_overlay_png(mask_tif_path: Path, out_png_path: Path) -> Path:
    """
    Render a transparent RGBA flood mask overlay PNG:
      - Water (1): bright cyan/blue (#00B4D8, alpha=185)
      - Non-water (0) / NoData (255): fully transparent (alpha=0)
    """
    with rasterio.open(mask_tif_path) as src:
        mask_arr = src.read(1)

    height, width = mask_arr.shape
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    water = mask_arr == 1
    rgba[water, 0] = 0
    rgba[water, 1] = 196
    rgba[water, 2] = 255
    rgba[water, 3] = 190
    return _write_rgba_png(out_png_path, rgba)
