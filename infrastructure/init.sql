-- AEGIS AI Spatial Database Schema (PostgreSQL + PostGIS)
CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS inference_runs (
    run_id TEXT PRIMARY KEY,
    chip_id TEXT,
    source_filename TEXT NOT NULL,
    checkpoint_name TEXT NOT NULL,
    status TEXT NOT NULL,
    crs TEXT NOT NULL,
    height INTEGER NOT NULL,
    width INTEGER NOT NULL,
    valid_pixel_count BIGINT NOT NULL,
    water_pixel_count BIGINT NOT NULL,
    water_fraction DOUBLE PRECISION NOT NULL,
    flood_area_km2 DOUBLE PRECISION NOT NULL,
    bbox GEOMETRY(Polygon, 4326),
    flood_geom GEOMETRY(MultiPolygon, 4326),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_inference_runs_bbox_gist
    ON inference_runs USING GIST (bbox);

CREATE INDEX IF NOT EXISTS idx_inference_runs_flood_geom_gist
    ON inference_runs USING GIST (flood_geom);

CREATE TABLE IF NOT EXISTS flood_incidents (
    incident_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    event_name TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('low', 'moderate', 'high', 'critical')),
    status TEXT NOT NULL CHECK (status IN ('monitoring', 'active', 'contained', 'resolved')),
    run_id TEXT REFERENCES inference_runs(run_id) ON DELETE SET NULL,
    estimated_area_km2 DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    notes TEXT NOT NULL DEFAULT '',
    geom GEOMETRY(Geometry, 4326),
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_flood_incidents_geom_gist
    ON flood_incidents USING GIST (geom);
