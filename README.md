# AEGIS AI — Intelligent Disaster Intelligence & Emergency Response Platform

AEGIS AI is a research-oriented, high-performance artificial intelligence platform designed for satellite-imagery-based flood detection, multi-hazard geospatial analysis, and emergency response intelligence.

---

## 1. System Overview

AEGIS AI provides automated, rapid flood boundary segmentation and spatial impact analytics from multi-sensor Earth observation data (Sentinel-1 Synthetic Aperture Radar and Sentinel-2 optical imagery). 

### Key Pillars
- **Scientific AI Modeling**: Deep learning segmentation architectures (Custom U-Net and Attention U-Net) trained on the benchmark `Sen1Floods11` dataset.
- **Geospatial Processing Engine**: High-performance windowed raster and vector processing using `rasterio`, `numpy`, and `geopandas`.
- **Decoupled Architecture**: Decoupled AI research/training pipelines and production inference services.
- **Disaster Response Dashboard**: Real-time interactive spatial dashboard powered by Next.js, MapLibre/Leaflet, and FastAPI with PostGIS.

---

## 2. Technical Stack

| Layer | Technologies |
|---|---|
| **AI / Deep Learning** | Python 3.11, PyTorch (CUDA-accelerated, AMP / FP16), torchvision |
| **Geospatial Processing** | Rasterio, NumPy, GeoPandas, Shapely, PyProj |
| **Backend API** | FastAPI, Pydantic v2, Uvicorn |
| **Spatial Database** | PostgreSQL with PostGIS extension |
| **Frontend Application** | Next.js (App Router), TypeScript, Tailwind CSS, MapLibre GL / Leaflet |
| **Benchmarking Dataset** | `Sen1Floods11` (Sentinel-1 SAR + Sentinel-2 MSI + Ground Truth Water Masks) |

---

## 3. Hardware Profile & Constraints

The system is optimized for edge-workstation development constraints:
- **Operating System**: Windows 11
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM)
- **Host Memory**: 16 GB System RAM
- **Runtime**: Python 3.11

> **Hardware Budget Compliance**: All model architectures, tile sizes (256×256 / 512×512), conservative batch sizes (1–2 initially, benchmarked prior to scaling), and inference sliding-window strides are designed to operate strictly within the 6 GB VRAM and 16 GB host RAM budget using Automatic Mixed Precision (`torch.cuda.amp`) and windowed raster streaming.

---

## 4. Repository Layout

```text
AEGIS-AI/
├── AGENTS.md                  # Operational standards & 12 core engineering rules
├── README.md                  # Project overview and architecture documentation
├── .gitignore                 # Comprehensive data, checkpoint & secret exclusions
├── ai/                        # AI & Machine Learning Research Core
│   ├── datasets/              # Dataset loaders, split configs, metadata
│   │   ├── raw/               # (Gitignored) Raw satellite scenes and masks
│   │   └── processed/         # (Gitignored) Cleaned, tiled training pairs
│   ├── models/                # PyTorch architectures (U-Net, Attention U-Net)
│   │   └── checkpoints/       # (Gitignored) Trained model weights (.pt, .pth)
│   ├── training/              # Training loops, loss functions, AMP pipelines
│   │   └── outputs/           # (Gitignored) Experiment metrics & logs
│   ├── evaluation/            # Scientific evaluation metrics (mIoU, F1, Precision)
│   └── inference/             # Tiled inference engine & GeoTIFF export pipelines
├── apps/
│   ├── backend/               # FastAPI asynchronous service & PostGIS adapters
│   └── frontend/              # Next.js TypeScript disaster intelligence dashboard
├── docs/                      # Architecture decisions (ADRs) and design specs
├── infrastructure/            # Database schemas, migrations, Docker / PostGIS configs
├── scripts/                   # Utility automation & dataset verification tools
└── tests/                     # Unit, integration, and spatial regression test suites
```

---

## 5. Development Status

- [x] **Phase 1: Project Standards Definition** — Operational rules, memory constraints, and research protocols logged in `AGENTS.md`.
- [x] **Phase 2: Baseline Repository Initialization** — Standardized folder architecture, comprehensive root `.gitignore`, and AI dependency definitions created.
- [x] **Phase 3: Runtime & CUDA Environment Setup** — WSL2 Python 3.12 + PyTorch CUDA (`RTX 3050 6 GB`) and geospatial toolchain verified.
- [x] **Phase 4: Dataset Pipeline & Real-World Audit** — All `1,343` `Sen1Floods11 v1.1` objects acquired (`C:\AEGIS-DATA\raw\sen1floods11`), 100% raster audit `PASSED`, out-of-event splits (`359 / 72 / 15`) and windowed PyTorch `Dataset` implemented.
- [x] **Phase 5: Model Architectures** — Custom `UNet` and `AttentionUNet` (`base_channels=32`) with FP16 AMP compatibility (< 1 GiB peak VRAM at `batch_size=2, 512x512`).
- [x] **Phase 6: Training & Evaluation Engines** — Masked BCE+Dice loss, reproducible AMP trainer, streaming evaluation metrics, and 15-epoch `baseline_attunet_e15_s42` benchmarked on unseen `Bolivia` holdout (`Water IoU: 70.12%`, `mIoU: 81.90%`, `F1: 82.44%`).
- [x] **Phase 7: Inference & Geospatial Serving Engine** — Windowed sliding-tile AMP predictor (`ai/inference/`) with overlap blending and georeferenced GeoTIFF export.
- [x] **Phase 8: Backend API (FastAPI) & Spatial DB** — `apps/backend/` REST service (inference, WGS84 polygonization, geodesic area, PNG overlay, incident CRUD) and PostGIS Docker/SQL schema (`infrastructure/`).
- [x] **Phase 9: Frontend Intelligence Dashboard** — `apps/frontend/` Next.js App Router + TypeScript + Tailwind + Leaflet geospatial operations dashboard.

---

## 6. Engineering Standards

Development strictly enforces the 12 engineering rules defined in [`AGENTS.md`](AGENTS.md), including zero fabrication of research results, immutable scientific data, strict event-based validation splits, and full separation of training and inference services.

