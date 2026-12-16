# ADR 0001: External Data Storage Architecture & Hardware-Constrained Training Pipeline

- **Status**: Accepted
- **Date**: 2026-11-12
- **Author**: AEGIS AI Infrastructure Engineering Team
- **Deciders**: Principal Software Architect, Senior ML Infrastructure Engineer

---

## 1. Context & Problem Statement

AEGIS AI is developed within an environment synchronized via Microsoft OneDrive (`C:\Users\jkjus\OneDrive\Desktop\PROJECTS - CHECK\AEGIS-AI`), running on a workstation with an NVIDIA GeForce RTX 3050 Laptop GPU (6.00 GB VRAM), 16.0 GB host RAM, and Windows 11.

Training deep learning segmentation models (Custom U-Net, Attention U-Net) on satellite imagery (`Sen1Floods11`) introduces two critical engineering challenges:
1. **File System Synchronization & Locking Latency**: Multi-gigabyte satellite scenes (Sentinel-1 SAR and Sentinel-2 optical GeoTIFFs), tiled raster caches, and frequent model checkpointing (`.pt`/`.pth`) collide with OneDrive's background syncing daemon, leading to Windows file-locking errors (`WinError 32: The process cannot access the file because it is being used by another process`), network bandwidth exhaustion, and process stutter.
2. **Hardware Constraints**: The 6.00 GB VRAM ceiling necessitates strict memory management, automatic mixed precision (AMP), small batch sizes, and optimized dataset pipelines to prevent Out-Of-Memory (OOM) faults.

---

## 2. Decision Drivers

- **Zero Training Disruption**: Prevent background cloud sync services from acquiring OS-level file handles on active datasets, training logs, or checkpoint binaries.
- **High-Throughput Windowed I/O**: Ensure low-latency disk reads during PyTorch `DataLoader` batch generation.
- **Reproducible Dependency Management**: Protect CUDA 13.0 GPU-accelerated PyTorch binaries from accidental replacement by standard CPU-only PyPI wheels.
- **Strict Compliance with AGENTS.md Rules**: Respect hardware budgets (<= 6 GB VRAM, 16 GB host RAM) and maintain clean separation between source code and scientific artifacts.

---

## 3. Architecture Decisions

### 3.1 External Local Storage (`C:\AEGIS-DATA`)
All voluminous datasets, intermediate tiled rasters, training logs, and model checkpoints are decoupled from the OneDrive folder and stored on a dedicated local SSD volume at `C:\AEGIS-DATA`:

```text
C:\AEGIS-DATA\
├── raw/            # Pristine, immutable satellite scenes and flood ground truth masks
├── processed/      # Pre-chipped/tiled geospatial tensors (256x256 / 512x512)
├── splits/         # Out-of-event validation and test split manifests
├── checkpoints/    # Model weight serialized states (*.pt, *.pth)
└── experiments/    # Training logs, loss curves, and evaluation runs
```

- **Environment-Driven Configuration**: File paths are abstracted via environment variables (`DATA_ROOT`, `DATA_RAW_DIR`, `DATA_PROCESSED_DIR`, `CHECKPOINT_DIR`, `EXPERIMENT_OUTPUT_DIR`) defined in `.env.example` and ingested by configuration loaders.
- **OneDrive Scope**: Only lightweight source code, unit/integration tests, documentation, and configuration templates remain in the OneDrive repository.

### 3.2 Decoupled PyTorch CUDA Installation
PyTorch with CUDA acceleration (`torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`) requires dedicated wheel repositories (`--index-url https://download.pytorch.org/whl/cu130`).
- Standard PyPI installs default to CPU-only or mismatched CUDA runtimes if installed via a monolithic `pip install -r requirements.txt`.
- General dependencies (`rasterio`, `geopandas`, `pydantic`, `pyyaml`, etc.) are decoupled in `ai/requirements.txt` with clear pre-requisite guidance ensuring the active GPU-enabled PyTorch environment is preserved.
- Package specifications in `pyproject.toml` declare `torch>=2.14.0` without restrictive upper ceilings that would trigger automated package downgrades.

### 3.3 Hardware-Constrained Training Specifications
To ensure stable execution within the 6.00 GB VRAM and 16.0 GB host RAM profile:
1. **Batch Size Baseline**: Cap batch size at 1–2 initially for multi-band satellite patches (e.g., 256×256 or 512×512 tiles). Empirically profile VRAM consumption before considering larger batches.
2. **Gradient Accumulation**: When higher effective batch sizes (e.g., 8, 16) are needed for optimizer stability, use gradient accumulation steps instead of physical batch expansion.
3. **Automatic Mixed Precision (AMP)**: Enforce `torch.cuda.amp.autocast()` and `torch.cuda.amp.GradScaler()` across all forward and backward passes.
4. **DataLoader Worker Ceiling**: Limit `num_workers` to 2 on Windows to avoid process memory overhead and duplication of host RAM.
5. **Memory Hygiene**: Call `torch.cuda.empty_cache()` between training and validation epochs.

---

## 4. Consequences & Verification

- **Positive**: Complete elimination of OneDrive file-locking conflicts; maximized NVMe/SSD read/write speeds; protected CUDA 13.0 PyTorch runtime.
- **Negative / Trade-off**: Contributors must initialize `C:\AEGIS-DATA` on their host machine and configure `.env` before executing data loading or training workflows.
- **Verification Strategy**: Automated test suites in `tests/unit/` will mock filesystem paths, while integration tests in `tests/integration/` will verify path resolution against configured environment variables.

