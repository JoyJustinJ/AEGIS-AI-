"use client";

import { useEffect, useRef } from "react";
import L from "leaflet";
import type { ChipSummary, InferenceRunRecord } from "@/types/aegis";
import { formatAreaKm2, resolveBackendArtifactUrl } from "@/lib/api";

interface FloodMapProps {
  chips: ChipSummary[];
  selectedChipId: string;
  onSelectChip: (chipId: string) => void;
  activeRun: InferenceRunRecord | null;
  baseLayer: "satellite" | "streets";
  showPolygons: boolean;
  showOverlay: boolean;
}

export default function FloodMap({
  chips,
  selectedChipId,
  onSelectChip,
  activeRun,
  baseLayer,
  showPolygons,
  showOverlay,
}: FloodMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const baseTileRef = useRef<L.TileLayer | null>(null);
  const chipLayerRef = useRef<L.LayerGroup | null>(null);
  const overlayLayerRef = useRef<L.ImageOverlay | null>(null);
  const geoJsonLayerRef = useRef<L.GeoJSON | null>(null);

  // Initialize Leaflet map once on mount
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = L.map(containerRef.current, {
      center: [-14.2, -65.2],
      zoom: 5,
      preferCanvas: true,
    });

    chipLayerRef.current = L.layerGroup().addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
      baseTileRef.current = null;
      chipLayerRef.current = null;
      overlayLayerRef.current = null;
      geoJsonLayerRef.current = null;
    };
  }, []);

  // Switch satellite / street base tile layer
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    if (baseTileRef.current) {
      baseTileRef.current.remove();
    }

    const tileUrl =
      baseLayer === "satellite"
        ? "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
        : "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png";

    const attribution =
      baseLayer === "satellite"
        ? "Tiles &copy; Esri"
        : "&copy; OpenStreetMap contributors";

    baseTileRef.current = L.tileLayer(tileUrl, { attribution, maxZoom: 18 }).addTo(map);
  }, [baseLayer]);

  // Render chip bounding boxes
  useEffect(() => {
    const map = mapRef.current;
    const group = chipLayerRef.current;
    if (!map || !group) return;

    group.clearLayers();
    let focusedBounds: L.LatLngBounds | null = null;

    for (const chip of chips) {
      const [west, south, east, north] = chip.bounds_wgs84;
      const bounds: L.LatLngBoundsExpression = [
        [south, west],
        [north, east],
      ];
      const isSelected = chip.chip_id === selectedChipId;
      const rect = L.rectangle(bounds, {
        color: isSelected ? "#38bdf8" : "#64748b",
        weight: isSelected ? 2.5 : 1,
        fillOpacity: isSelected ? 0.12 : 0.04,
      });
      rect.bindTooltip(`${chip.chip_id} (${chip.event})`);
      rect.on("click", () => onSelectChip(chip.chip_id));
      rect.addTo(group);

      if (isSelected) {
        focusedBounds = L.latLngBounds(bounds);
      }
    }

    if (focusedBounds && !activeRun) {
      map.fitBounds(focusedBounds.pad(0.4));
    }
  }, [chips, selectedChipId, onSelectChip, activeRun]);

  // Render active inference PNG overlay & GeoJSON flood polygons
  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;

    if (overlayLayerRef.current) {
      overlayLayerRef.current.remove();
      overlayLayerRef.current = null;
    }
    if (geoJsonLayerRef.current) {
      geoJsonLayerRef.current.remove();
      geoJsonLayerRef.current = null;
    }

    if (!activeRun) return;

    const [west, south, east, north] = activeRun.bounds_wgs84;
    const imageBounds: L.LatLngBoundsExpression = [
      [south, west],
      [north, east],
    ];

    if (showOverlay && activeRun.overlay_png_url) {
      overlayLayerRef.current = L.imageOverlay(
        resolveBackendArtifactUrl(activeRun.overlay_png_url),
        imageBounds,
        { opacity: 0.8 }
      ).addTo(map);
    }

    if (showPolygons && activeRun.geojson_feature_collection) {
      const fc = activeRun.geojson_feature_collection;
      geoJsonLayerRef.current = L.geoJSON(fc as unknown as GeoJSON.GeoJsonObject, {
        style: {
          color: "#22d3ee",
          weight: 1.4,
          fillColor: "#06b6d4",
          fillOpacity: 0.32,
        },
        onEachFeature: (feature, layer) => {
          const areaKm2 = feature.properties?.area_km2 as number | undefined;
          const areaM2 = feature.properties?.area_m2 as number | undefined;
          if (areaKm2 !== undefined) {
            layer.bindPopup(
              `<strong>Detected Flood Polygon</strong><br/>Area: ${formatAreaKm2(areaKm2)} (${Math.round(areaM2 ?? 0).toLocaleString()} m&sup2;)`
            );
          }
        },
      }).addTo(map);
    }

    map.fitBounds(L.latLngBounds(imageBounds).pad(0.25));
  }, [activeRun, showOverlay, showPolygons]);

  return (
    <div
      ref={containerRef}
      className="h-[440px] w-full rounded-xl border border-slate-800 bg-slate-900 shadow-inner"
    />
  );
}
