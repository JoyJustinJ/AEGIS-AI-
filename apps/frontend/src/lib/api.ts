import type {
  ChipSummary,
  DatasetOverviewResponse,
  ExperimentSummary,
  HealthResponse,
  IncidentCreate,
  IncidentRecord,
  InferenceRunRecord,
} from "@/types/aegis";

export function getApiBaseUrl(): string {
  const configured =
    process.env.NEXT_PUBLIC_API_URL?.trim() || "http://127.0.0.1:8000/api/v1";
  return configured.replace(/\/+$/, "");
}

export function getBackendOrigin(): string {
  return getApiBaseUrl().replace(/\/api\/v1$/, "");
}

export function resolveBackendArtifactUrl(relativeUrl: string): string {
  if (/^https?:\/\//i.test(relativeUrl)) {
    return relativeUrl;
  }
  const origin = getBackendOrigin();
  const normalized = relativeUrl.startsWith("/") ? relativeUrl : `/${relativeUrl}`;
  return `${origin}${normalized}`;
}

export function formatPercent(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "N/A";
  }
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatAreaKm2(areaKm2: number | null | undefined): string {
  if (areaKm2 === null || areaKm2 === undefined || Number.isNaN(areaKm2)) {
    return "0.00 km2";
  }
  return `${areaKm2.toFixed(2)} km2`;
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${getApiBaseUrl()}${path}`, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // keep statusText fallback
    }
    throw new Error(`API ${res.status}: ${detail}`);
  }
  return (await res.json()) as T;
}

export const aegisApi = {
  health: () => fetchJson<HealthResponse>("/health"),
  datasetSummary: () => fetchJson<DatasetOverviewResponse>("/dataset/summary"),
  listChips: (event?: string, limit = 150) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (event) params.set("event", event);
    return fetchJson<ChipSummary[]>(`/dataset/chips?${params.toString()}`);
  },
  listExperiments: () => fetchJson<ExperimentSummary[]>("/experiments"),
  listRuns: () => fetchJson<InferenceRunRecord[]>("/runs"),
  inferChip: (payload: {
    chip_id: string;
    tile_size: number;
    stride: number;
    threshold: number;
  }) =>
    fetchJson<InferenceRunRecord>("/infer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payload, include_polygons: true }),
    }),
  inferUpload: (params: {
    file: File;
    tile_size: number;
    stride: number;
    threshold: number;
  }) => {
    const form = new FormData();
    form.append("file", params.file);
    form.append("tile_size", String(params.tile_size));
    form.append("stride", String(params.stride));
    form.append("threshold", String(params.threshold));
    form.append("include_polygons", "true");
    return fetchJson<InferenceRunRecord>("/infer/upload", {
      method: "POST",
      body: form,
    });
  },
  listIncidents: () => fetchJson<IncidentRecord[]>("/incidents"),
  createIncident: (payload: IncidentCreate) =>
    fetchJson<IncidentRecord>("/incidents", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteIncident: (incidentId: string) =>
    fetchJson<{ deleted: boolean }>(`/incidents/${encodeURIComponent(incidentId)}`, {
      method: "DELETE",
    }),
};
