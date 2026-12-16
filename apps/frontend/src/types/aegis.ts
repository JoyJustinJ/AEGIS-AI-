export interface HealthResponse {
  status: "ok";
  cuda_available: boolean;
  device: string;
  model_loaded: boolean;
  checkpoint_path: string | null;
  storage_backend: string;
}

export interface DatasetOverviewResponse {
  dataset_present: boolean;
  verification_status: string | null;
  total_chips: number;
  total_rasters: number;
  water_fraction_of_valid: number | null;
  events: Array<{
    event: string;
    bolivia_holdout: string;
    train: string;
    valid: string;
    test: string;
    total_chips: string;
    event_leakage_classification: string;
  }>;
  label_distribution: Array<{
    category: string;
    pixel_count: string;
    percentage_of_total: string;
    percentage_of_valid: string;
  }>;
  sar_band_statistics: Record<string, unknown> | null;
  known_upstream_anomalies: Array<Record<string, unknown>>;
}

export interface ChipSummary {
  chip_id: string;
  event: string;
  crs: string;
  bounds_wgs84: [number, number, number, number];
  water_pixels: number;
  nonwater_pixels: number;
  nodata_pixels: number;
}

export interface EpochTelemetry {
  epoch: number;
  train_loss: number;
  val_loss: number;
  val_water_iou: number;
  val_nonwater_iou: number;
  val_miou: number;
  val_f1: number;
  val_precision: number;
  val_recall: number;
  val_accuracy: number;
  learning_rate: number;
  is_best: boolean;
}

export interface ExperimentSummary {
  run_id: string;
  config: Record<string, unknown>;
  epochs: EpochTelemetry[];
  test_evaluation: {
    test?: {
      loss: number;
      metrics: {
        water_iou: number;
        nonwater_iou: number;
        miou: number;
        f1: number;
        precision: number;
        recall: number;
        accuracy: number;
        temp_flood_recall?: number | null;
        perm_water_recall?: number | null;
        valid_pixels: number;
      };
    };
  } | null;
}

export interface GeoJsonFeatureCollection {
  type: "FeatureCollection";
  features: Array<{
    type: "Feature";
    properties: {
      class: string;
      area_m2: number;
      area_km2: number;
    };
    geometry: {
      type: string;
      coordinates: unknown;
    };
  }>;
  properties?: {
    total_polygons: number;
    returned_polygons: number;
  };
}

export interface InferenceRunRecord {
  run_id: string;
  chip_id: string | null;
  source_filename: string;
  checkpoint_name: string;
  status: "COMPLETED" | "FAILED";
  created_at_utc: string;
  height: number;
  width: number;
  crs: string;
  tile_size: number;
  stride: number;
  valid_pixel_count: number;
  water_pixel_count: number;
  water_fraction: number;
  flood_area_km2: number;
  bounds_wgs84: [number, number, number, number];
  prob_tif_url: string;
  mask_tif_url: string;
  overlay_png_url: string;
  geojson_feature_collection: GeoJsonFeatureCollection | null;
}

export interface IncidentCreate {
  title: string;
  event_name: string;
  severity: "low" | "moderate" | "high" | "critical";
  status: "monitoring" | "active" | "contained" | "resolved";
  run_id?: string | null;
  estimated_area_km2: number;
  notes: string;
}

export interface IncidentRecord extends IncidentCreate {
  incident_id: string;
  created_at_utc: string;
}
