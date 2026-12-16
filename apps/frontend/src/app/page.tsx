"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Download,
  Layers,
  MapPin,
  Play,
  ShieldAlert,
  Trash2,
  Upload,
} from "lucide-react";
import {
  aegisApi,
  formatAreaKm2,
  formatPercent,
  resolveBackendArtifactUrl,
} from "@/lib/api";
import type {
  ChipSummary,
  DatasetOverviewResponse,
  ExperimentSummary,
  HealthResponse,
  IncidentRecord,
  InferenceRunRecord,
} from "@/types/aegis";

const FloodMap = dynamic(() => import("@/components/FloodMap"), {
  ssr: false,
  loading: () => (
    <div className="flex h-[440px] w-full items-center justify-center rounded-xl border border-slate-800 bg-slate-900 text-sm text-slate-400">
      Initializing geospatial map engine...
    </div>
  ),
});

export default function AegisDashboardPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [dataset, setDataset] = useState<DatasetOverviewResponse | null>(null);
  const [chips, setChips] = useState<ChipSummary[]>([]);
  const [experiments, setExperiments] = useState<ExperimentSummary[]>([]);
  const [runs, setRuns] = useState<InferenceRunRecord[]>([]);
  const [incidents, setIncidents] = useState<IncidentRecord[]>([]);

  const [selectedEvent, setSelectedEvent] = useState<string>("Bolivia");
  const [selectedChipId, setSelectedChipId] = useState<string>("Bolivia_103757");
  const [activeRun, setActiveRun] = useState<InferenceRunRecord | null>(null);

  const [threshold, setThreshold] = useState<number>(0.5);
  const [tileSize, setTileSize] = useState<number>(256);
  const [stride, setStride] = useState<number>(192);
  const [uploadFile, setUploadFile] = useState<File | null>(null);

  const [baseLayer, setBaseLayer] = useState<"satellite" | "streets">("satellite");
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [showPolygons, setShowPolygons] = useState<boolean>(true);

  const [incTitle, setIncTitle] = useState<string>("");
  const [incSeverity, setIncSeverity] = useState<
    "low" | "moderate" | "high" | "critical"
  >("high");
  const [incNotes, setIncNotes] = useState<string>("");

  const [busyInfer, setBusyInfer] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"metrics" | "dataset" | "incidents">(
    "metrics"
  );

  const loadInitialState = useCallback(async () => {
    try {
      setErrorMsg(null);
      const [h, ds, exps, rList, incList] = await Promise.all([
        aegisApi.health(),
        aegisApi.datasetSummary(),
        aegisApi.listExperiments(),
        aegisApi.listRuns(),
        aegisApi.listIncidents(),
      ]);
      setHealth(h);
      setDataset(ds);
      setExperiments(exps);
      setRuns(rList);
      setIncidents(incList);
      if (rList.length > 0 && !activeRun) {
        setActiveRun(rList[0]);
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error
          ? err.message
          : "Unable to connect to AEGIS FastAPI backend"
      );
    }
  }, [activeRun]);

  useEffect(() => {
    void loadInitialState();
  }, [loadInitialState]);

  useEffect(() => {
    let cancelled = false;
    async function fetchChips() {
      try {
        const loaded = await aegisApi.listChips(selectedEvent || undefined, 150);
        if (cancelled) return;
        setChips(loaded);
        if (
          loaded.length > 0 &&
          !loaded.some((c) => c.chip_id === selectedChipId)
        ) {
          setSelectedChipId(loaded[0].chip_id);
        }
      } catch (err) {
        if (!cancelled && err instanceof Error) {
          setErrorMsg(err.message);
        }
      }
    }
    void fetchChips();
    return () => {
      cancelled = true;
    };
  }, [selectedEvent, selectedChipId]);

  async function handleRunChipInference() {
    if (!selectedChipId) return;
    setBusyInfer(true);
    setErrorMsg(null);
    try {
      const res = await aegisApi.inferChip({
        chip_id: selectedChipId,
        tile_size: tileSize,
        stride,
        threshold,
      });
      setActiveRun(res);
      setRuns((prev) => [res, ...prev.filter((r) => r.run_id !== res.run_id)]);
      const refreshedHealth = await aegisApi.health();
      setHealth(refreshedHealth);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Inference failed");
    } finally {
      setBusyInfer(false);
    }
  }

  async function handleUploadInference() {
    if (!uploadFile) return;
    setBusyInfer(true);
    setErrorMsg(null);
    try {
      const res = await aegisApi.inferUpload({
        file: uploadFile,
        tile_size: tileSize,
        stride,
        threshold,
      });
      setActiveRun(res);
      setRuns((prev) => [res, ...prev.filter((r) => r.run_id !== res.run_id)]);
      setUploadFile(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Upload inference failed");
    } finally {
      setBusyInfer(false);
    }
  }

  async function handleCreateIncident() {
    if (!incTitle.trim()) return;
    setErrorMsg(null);
    try {
      const created = await aegisApi.createIncident({
        title: incTitle.trim(),
        event_name: selectedEvent || "Custom Scene",
        severity: incSeverity,
        status: "active",
        run_id: activeRun?.run_id ?? null,
        estimated_area_km2: activeRun?.flood_area_km2 ?? 0.0,
        notes: incNotes.trim(),
      });
      setIncidents((prev) => [created, ...prev]);
      setIncTitle("");
      setIncNotes("");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to log incident");
    }
  }

  async function handleDeleteIncident(id: string) {
    try {
      await aegisApi.deleteIncident(id);
      setIncidents((prev) => prev.filter((inc) => inc.incident_id !== id));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to delete incident");
    }
  }

  const primaryExperiment = experiments[0] ?? null;
  const boliviaMetrics = primaryExperiment?.test_evaluation?.test?.metrics ?? null;

  const eventOptions = useMemo(() => {
    if (!dataset?.events?.length) return ["Bolivia", "Spain", "Sri-Lanka", "India"];
    return dataset.events.map((e) => e.event);
  }, [dataset]);

  return (
    <div className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
      {/* Header */}
      <header className="mb-6 flex flex-col justify-between gap-4 border-b border-slate-800 pb-5 sm:flex-row sm:items-center">
        <div>
          <div className="flex items-center gap-2.5">
            <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-400 ring-1 ring-cyan-500/30">
              <Activity className="h-4 w-4" />
            </span>
            <h1 className="text-xl font-bold tracking-tight text-white sm:text-2xl">
              AEGIS AI — Disaster Intelligence &amp; Flood Segmentation
            </h1>
          </div>
          <p className="mt-1 text-sm text-slate-400">
            Sentinel-1 SAR Dual-Polarization (VV/VH) Flood Detection &amp; Out-of-Event Validation
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-900 px-3 py-1.5 text-slate-300">
            <Cpu className="h-3.5 w-3.5 text-cyan-400" />
            {health ? `${health.device}` : "Connecting..."}
          </span>
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 ${
              dataset?.verification_status === "PASSED"
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : "border-amber-500/30 bg-amber-500/10 text-amber-300"
            }`}
          >
            <CheckCircle2 className="h-3.5 w-3.5" />
            {dataset?.dataset_present
              ? `Sen1Floods11: ${dataset.total_chips} chips (${dataset.verification_status})`
              : "Dataset audit pending"}
          </span>
        </div>
      </header>

      {errorMsg && (
        <div className="mb-5 flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Top Scientific KPI Row */}
      <section className="mb-6 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Bolivia Holdout Water IoU
          </p>
          <p className="mt-1.5 text-2xl font-bold text-cyan-400">
            {formatPercent(boliviaMetrics?.water_iou)}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Out-of-event geographic holdout (15 chips)
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Holdout Mean IoU / F1
          </p>
          <p className="mt-1.5 text-2xl font-bold text-white">
            {formatPercent(boliviaMetrics?.miou)} / {formatPercent(boliviaMetrics?.f1)}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Temp flood recall: {formatPercent(boliviaMetrics?.temp_flood_recall)}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Active Scene Flood Area
          </p>
          <p className="mt-1.5 text-2xl font-bold text-emerald-400">
            {activeRun ? formatAreaKm2(activeRun.flood_area_km2) : "—"}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {activeRun
              ? `${formatPercent(activeRun.water_fraction)} of ${activeRun.valid_pixel_count.toLocaleString()} valid px`
              : "Select a chip or upload GeoTIFF"}
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            Active Incidents
          </p>
          <p className="mt-1.5 text-2xl font-bold text-amber-400">{incidents.length}</p>
          <p className="mt-1 text-xs text-slate-500">
            Inference runs logged: {runs.length}
          </p>
        </div>
      </section>

      {/* Main Workspace Grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Geospatial Map + Layer Controls */}
        <div className="space-y-4 lg:col-span-8">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <Layers className="h-4 w-4 text-cyan-400" />
                <span>Geospatial Flood Intelligence Map</span>
              </div>
              <div className="flex flex-wrap items-center gap-3 text-xs text-slate-300">
                <select
                  aria-label="Base Map Layer"
                  value={baseLayer}
                  onChange={(e) =>
                    setBaseLayer(e.target.value as "satellite" | "streets")
                  }
                  className="rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-200"
                >
                  <option value="satellite">Esri Satellite</option>
                  <option value="streets">OpenStreetMap</option>
                </select>
                <label className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={showOverlay}
                    onChange={(e) => setShowOverlay(e.target.checked)}
                    className="accent-cyan-400"
                  />
                  Raster Mask
                </label>
                <label className="flex cursor-pointer items-center gap-1.5">
                  <input
                    type="checkbox"
                    checked={showPolygons}
                    onChange={(e) => setShowPolygons(e.target.checked)}
                    className="accent-cyan-400"
                  />
                  Vector Polygons
                </label>
              </div>
            </div>

            <FloodMap
              chips={chips}
              selectedChipId={selectedChipId}
              onSelectChip={setSelectedChipId}
              activeRun={activeRun}
              baseLayer={baseLayer}
              showOverlay={showOverlay}
              showPolygons={showPolygons}
            />

            {activeRun && (
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs text-slate-300">
                <div>
                  <span className="font-semibold text-cyan-300">
                    {activeRun.chip_id ?? activeRun.source_filename}
                  </span>{" "}
                  &bull; {activeRun.height}&times;{activeRun.width} ({activeRun.crs}) &bull;{" "}
                  {activeRun.water_pixel_count.toLocaleString()} flood pixels
                </div>
                <div className="flex items-center gap-2">
                  <a
                    href={resolveBackendArtifactUrl(activeRun.mask_tif_url)}
                    className="inline-flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 text-slate-200 hover:bg-slate-700"
                  >
                    <Download className="h-3 w-3" /> Mask GeoTIFF
                  </a>
                  <a
                    href={resolveBackendArtifactUrl(activeRun.prob_tif_url)}
                    className="inline-flex items-center gap-1 rounded bg-slate-800 px-2.5 py-1 text-slate-200 hover:bg-slate-700"
                  >
                    <Download className="h-3 w-3" /> Prob GeoTIFF
                  </a>
                </div>
              </div>
            )}
          </div>

          {/* Lower Analysis Tabs */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="mb-4 flex gap-2 border-b border-slate-800 pb-2 text-xs font-medium">
              <button
                type="button"
                onClick={() => setActiveTab("metrics")}
                className={`rounded-md px-3 py-1.5 ${
                  activeTab === "metrics"
                    ? "bg-cyan-500/20 text-cyan-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Experiment Telemetry
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("dataset")}
                className={`rounded-md px-3 py-1.5 ${
                  activeTab === "dataset"
                    ? "bg-cyan-500/20 text-cyan-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Dataset Audit &amp; Splits
              </button>
              <button
                type="button"
                onClick={() => setActiveTab("incidents")}
                className={`rounded-md px-3 py-1.5 ${
                  activeTab === "incidents"
                    ? "bg-cyan-500/20 text-cyan-300"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Emergency Incidents ({incidents.length})
              </button>
            </div>

            {activeTab === "metrics" && (
              <div>
                {primaryExperiment ? (
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-center justify-between text-xs text-slate-300">
                      <span>
                        Run:{" "}
                        <strong className="text-white">{primaryExperiment.run_id}</strong>{" "}
                        ({String(primaryExperiment.config.arch ?? "attention_unet")})
                      </span>
                      <span>
                        Epochs logged: {primaryExperiment.epochs.length}
                      </span>
                    </div>
                    <div className="max-h-56 overflow-y-auto rounded-lg border border-slate-800">
                      <table className="w-full text-left text-xs">
                        <thead className="bg-slate-950 text-slate-400">
                          <tr>
                            <th className="px-3 py-2">Epoch</th>
                            <th className="px-3 py-2">Train Loss</th>
                            <th className="px-3 py-2">Val Loss</th>
                            <th className="px-3 py-2">Water IoU</th>
                            <th className="px-3 py-2">mIoU</th>
                            <th className="px-3 py-2">F1</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800">
                          {primaryExperiment.epochs.map((ep) => (
                            <tr
                              key={ep.epoch}
                              className={ep.is_best ? "bg-cyan-950/30" : ""}
                            >
                              <td className="px-3 py-1.5 font-medium text-white">
                                {ep.epoch} {ep.is_best ? "★" : ""}
                              </td>
                              <td className="px-3 py-1.5">{ep.train_loss.toFixed(4)}</td>
                              <td className="px-3 py-1.5">{ep.val_loss.toFixed(4)}</td>
                              <td className="px-3 py-1.5 text-cyan-300">
                                {formatPercent(ep.val_water_iou)}
                              </td>
                              <td className="px-3 py-1.5">{formatPercent(ep.val_miou)}</td>
                              <td className="px-3 py-1.5">{formatPercent(ep.val_f1)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                ) : (
                  <p className="text-sm text-slate-400">
                    No training runs recorded yet in experiments directory.
                  </p>
                )}
              </div>
            )}

            {activeTab === "dataset" && (
              <div className="max-h-60 overflow-y-auto rounded-lg border border-slate-800">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-950 text-slate-400">
                    <tr>
                      <th className="px-3 py-2">Flood Event</th>
                      <th className="px-3 py-2">Chips</th>
                      <th className="px-3 py-2">Official Split Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800">
                    {(dataset?.events ?? []).map((ev) => (
                      <tr key={ev.event}>
                        <td className="px-3 py-1.5 font-medium text-white">{ev.event}</td>
                        <td className="px-3 py-1.5">{ev.total_chips}</td>
                        <td className="px-3 py-1.5 text-slate-300">
                          {ev.event_leakage_classification}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {activeTab === "incidents" && (
              <div className="space-y-4">
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                  <input
                    type="text"
                    placeholder="Incident title (e.g., Beni Basin Surge)"
                    value={incTitle}
                    onChange={(e) => setIncTitle(e.target.value)}
                    className="rounded-md border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white sm:col-span-2"
                  />
                  <select
                    value={incSeverity}
                    onChange={(e) =>
                      setIncSeverity(
                        e.target.value as "low" | "moderate" | "high" | "critical"
                      )
                    }
                    className="rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                  >
                    <option value="low">Severity: Low</option>
                    <option value="moderate">Severity: Moderate</option>
                    <option value="high">Severity: High</option>
                    <option value="critical">Severity: Critical</option>
                  </select>
                  <input
                    type="text"
                    placeholder="Operational notes..."
                    value={incNotes}
                    onChange={(e) => setIncNotes(e.target.value)}
                    className="rounded-md border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-white sm:col-span-2"
                  />
                  <button
                    type="button"
                    onClick={() => void handleCreateIncident()}
                    className="inline-flex items-center justify-center gap-1.5 rounded-md bg-amber-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-amber-400"
                  >
                    <ShieldAlert className="h-3.5 w-3.5" /> Log Incident
                  </button>
                </div>

                <div className="space-y-2">
                  {incidents.map((inc) => (
                    <div
                      key={inc.incident_id}
                      className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-950/60 px-3 py-2 text-xs"
                    >
                      <div>
                        <p className="font-semibold text-white">
                          [{inc.severity.toUpperCase()}] {inc.title}
                        </p>
                        <p className="text-slate-400">
                          {inc.event_name} &bull; {formatAreaKm2(inc.estimated_area_km2)}{" "}
                          {inc.notes ? `— ${inc.notes}` : ""}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => void handleDeleteIncident(inc.incident_id)}
                        className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-rose-400"
                        aria-label={`Delete ${inc.title}`}
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                  {incidents.length === 0 && (
                    <p className="text-xs text-slate-500">
                      No active flood incidents recorded.
                    </p>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right: Inference & Scene Controls */}
        <div className="space-y-4 lg:col-span-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
              <MapPin className="h-4 w-4 text-cyan-400" />
              Run SAR Flood Segmentation
            </h2>

            <div className="space-y-3 text-xs">
              <div>
                <label className="mb-1 block text-slate-400">Flood Event Filter</label>
                <select
                  value={selectedEvent}
                  onChange={(e) => setSelectedEvent(e.target.value)}
                  className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-white"
                >
                  <option value="">All Events</option>
                  {eventOptions.map((ev) => (
                    <option key={ev} value={ev}>
                      {ev}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1 block text-slate-400">
                  Sen1Floods11 Chip ({chips.length} listed)
                </label>
                <select
                  value={selectedChipId}
                  onChange={(e) => setSelectedChipId(e.target.value)}
                  className="w-full rounded-md border border-slate-700 bg-slate-950 px-3 py-2 text-white"
                >
                  {chips.map((c) => (
                    <option key={c.chip_id} value={c.chip_id}>
                      {c.chip_id} ({c.water_pixels.toLocaleString()} water px)
                    </option>
                  ))}
                </select>
              </div>

              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label className="mb-1 block text-slate-400">Threshold</label>
                  <input
                    type="number"
                    min="0.1"
                    max="0.9"
                    step="0.05"
                    value={threshold}
                    onChange={(e) => setThreshold(Number(e.target.value))}
                    className="w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-white"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">Tile</label>
                  <select
                    value={tileSize}
                    onChange={(e) => setTileSize(Number(e.target.value))}
                    className="w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-white"
                  >
                    <option value={256}>256</option>
                    <option value={512}>512</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">Stride</label>
                  <select
                    value={stride}
                    onChange={(e) => setStride(Number(e.target.value))}
                    className="w-full rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-white"
                  >
                    <option value={128}>128</option>
                    <option value={192}>192</option>
                    <option value={256}>256</option>
                  </select>
                </div>
              </div>

              <button
                type="button"
                disabled={busyInfer || !selectedChipId}
                onClick={() => void handleRunChipInference()}
                className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                {busyInfer ? "Running AMP Inference..." : "Detect Flood Extent"}
              </button>
            </div>

            <div className="mt-5 border-t border-slate-800 pt-4 text-xs">
              <label className="mb-2 block font-medium text-slate-300">
                Or Upload External Sentinel-1 GeoTIFF (VV, VH)
              </label>
              <input
                type="file"
                accept=".tif,.tiff,.geotiff"
                onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
                className="mb-2 block w-full text-xs text-slate-400 file:mr-2 file:rounded file:border-0 file:bg-slate-800 file:px-2.5 file:py-1 file:text-xs file:text-slate-200 hover:file:bg-slate-700"
              />
              <button
                type="button"
                disabled={busyInfer || !uploadFile}
                onClick={() => void handleUploadInference()}
                className="inline-flex w-full items-center justify-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-4 py-2 text-xs font-semibold text-slate-100 hover:bg-slate-700 disabled:opacity-50"
              >
                <Upload className="h-3.5 w-3.5" />
                Upload &amp; Segment GeoTIFF
              </button>
            </div>
          </div>

          {/* Recent Inference Runs */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <h3 className="mb-3 text-sm font-semibold text-white">
              Recent Inference Runs
            </h3>
            <div className="max-h-60 space-y-2 overflow-y-auto text-xs">
              {runs.map((r) => (
                <button
                  key={r.run_id}
                  type="button"
                  onClick={() => setActiveRun(r)}
                  className={`w-full rounded-lg border px-3 py-2 text-left transition ${
                    activeRun?.run_id === r.run_id
                      ? "border-cyan-500/50 bg-cyan-950/30"
                      : "border-slate-800 bg-slate-950/50 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center justify-between font-medium text-white">
                    <span>{r.chip_id ?? r.source_filename}</span>
                    <span className="text-cyan-400">
                      {formatAreaKm2(r.flood_area_km2)}
                    </span>
                  </div>
                  <div className="mt-0.5 text-slate-400">
                    {formatPercent(r.water_fraction)} flood &bull; {r.checkpoint_name}
                  </div>
                </button>
              ))}
              {runs.length === 0 && (
                <p className="text-slate-500">
                  No inference runs executed yet in this session.
                </p>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
