# AGENTS.md — AEGIS AI Engineering & Agent Operational Standards

> **AEGIS AI**: Intelligent Disaster Intelligence & Emergency Response Platform  
> **Mission**: Develop a professional, research-oriented AI platform for satellite-image-based flood detection, geospatial analysis, and disaster intelligence.

---

## 1. Operating Environment & Hardware Profile

All AI agents and developers operating in this repository must design, train, and deploy systems optimized for the following baseline environment:

- **Operating System**: Windows 11
- **Primary GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM)
- **Host Memory**: 16 GB System RAM
- **Runtime / Language**: Python 3.11
- **Development Tooling**: Antigravity IDE / Agentic Pair Programming

### Hardware Optimization Guidelines
- **VRAM Budget (<= 6 GB)**:
  - Use Automatic Mixed Precision (`torch.cuda.amp.autocast`) for training and inference.
  - Cap batch sizes conservatively: start with batch size 1–2 initially, then empirically benchmark VRAM utilization before considering any increase (6 GB VRAM budget constraint).
  - Use gradient accumulation when larger effective batch sizes are required.
  - Implement tiled / windowed inference for large GeoTIFF scenes to prevent OOM errors.
  - Explicitly clear CUDA cache (`torch.cuda.empty_cache()`) between validation loops and inference runs.
- **System RAM Budget (16 GB)**:
  - Avoid loading full satellite scenes entirely into memory; utilize windowed reads via `rasterio.windows.Window`.
  - Process geospatial vectors in chunks using `geopandas` or generator pipelines when scaling.

---

## 2. Technical Stack & Architecture

- **Deep Learning Framework**: PyTorch with torchvision (strictly typed, deterministic pipelines).
- **Segmentation Architectures**: Custom U-Net and Attention U-Net for multi-spectral SAR / optical flood segmentation.
- **Geospatial Processing Engine**: `rasterio`, `numpy`, `geopandas`, `shapely`, `pyproj`.
- **Backend API**: FastAPI (asynchronous endpoints, Pydantic v2 schemas, typed responses).
- **Database**: PostgreSQL with PostGIS extension for spatial querying, tile indexing, and incident records.
- **Frontend Dashboard**: Next.js (App Router), TypeScript, Tailwind CSS, Leaflet / MapLibre GL for geospatial visualization.
- **Initial Research Dataset**: `Sen1Floods11` (Sentinel-1 SAR and Sentinel-2 optical imagery with flood water ground truth masks).

---

## 3. Core Engineering Rules

Every agent, assistant, and contributor must adhere to these 12 non-negotiable rules:

1. **Zero Fabrication of Research Results**: Never invent or approximate model accuracy metrics, mIoU, F1 scores, loss curves, or benchmarks. Every reported metric must stem from an actual logged evaluation run.
2. **Immutable Scientific Data & Labels**: Never silently alter, drop, smooth, or filter ground-truth masks, geospatial coordinates, or raw pixel data. Any data cleansing or transformation must be explicitly scripted, parameterized, and reproducible.
3. **Reproducibility by Design**: Fix and log random seeds across NumPy, PyTorch, CUDA, and Python built-ins. Persist all training parameters in versioned YAML/JSON configuration files.
4. **Disaster-Event-Based Validation Split**: Separate training, validation, and test splits strictly by distinct flood events / geographical regions (spatial/temporal out-of-event holdouts) to prevent spatial autocorrelation data leakage.
5. **Decoupled Training vs. Inference**: Keep AI training workflows, data loaders, and experiment loops strictly decoupled from the real-time application inference service and FastAPI API layers.
6. **Code Quality & Typing**: Write modular, maintainable, PEP 8-compliant Python code with comprehensive type hints (`typing`), descriptive docstrings, and strict error handling.
7. **Automated Verification**: Implement unit and integration tests (using `pytest` for Python and Jest/Playwright for frontend) for data pipelines, model forward passes, coordinate transformations, and API contracts.
8. **Security & Credential Hygiene**: Never commit API keys, cloud tokens, database credentials, or `.env` files to source control. Use `.env.example` templates and load credentials via environment variables.
9. **Checkpoint & Dataset Protection**: Never overwrite existing datasets, processed cache, or model checkpoints without explicit confirmation and documented justification. Use structured artifact directories with timestamps or semantic version tags.
10. **Architecture Decisions & Provenance**: Document architectural decisions (ADRs) and maintain clear provenance for all external data sources, sensor bands, CRS projections, and baseline weights.
11. **Verification Before Completion**: Always run linting, static type checks, or test suites to validate code correctness before marking any phase or task as complete.
12. **Incremental Code Generation**: Do not attempt to generate entire applications, large subsystems, or massive multi-module scaffolds in a single blind prompt. Deliver focused, testable increments.

---

## 4. Operational Workflow & Agent Protocols

### Phased Delivery Model
- Work in small, independently verifiable phases.
- Before executing any large structural, architectural, or dependency changes, explain the exact scope and plan to the user.
- **Never proceed to another phase without explicit user approval.**

### Standardized Phase Closeout Reporting
At the end of every completed phase or task turn, provide a structured summary containing:
- **Files Created / Modified**: Absolute or workspace-relative paths of all touched files.
- **Commands Executed**: Shell commands, package operations, and environment checks run.
- **Test / Verification Results**: Outputs from test executions, syntax checks, or sanity checks.
- **Outstanding Issues & Next Steps**: Any blockers, open questions, or the planned agenda for the next phase.

