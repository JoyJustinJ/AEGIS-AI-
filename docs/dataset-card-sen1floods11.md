# Dataset Card: Sen1Floods11 (v1.1)

**Document ID:** `docs/dataset-card-sen1floods11.md`  
**Target Project:** AEGIS AI (Satellite-Image Flood Detection & Disaster Intelligence)  
**Author:** AEGIS AI Research & ML Infrastructure Team  
**Date:** 2026-11-12  
**Status:** Draft — Awaiting Research Review  

---

## 1. Dataset Overview

**Sen1Floods11** is a globally distributed, georeferenced benchmark dataset created by Cloud to Street to train, validate, and test deep learning models for surface water and flood segmentation using satellite observations.

The complete dataset spans **11 historic flood events** across 6 continents, encompassing 14 biomes and 357 ecoregions (covering approximately $120,406 \text{ km}^2$). The collection pairs synthetic aperture radar (SAR) from **Sentinel-1** with multi-spectral optical data from **Sentinel-2**.

### Subsets in Sen1Floods11
1. **Hand-Labeled Benchmark Dataset (`flood_handlabeled`)**:
   - **446 total image chips** ($512 \times 512$ pixels, 10 m ground resolution).
   - Manually annotated and verified following the multi-source process described in the foundational research paper (Bonafilia et al., 2020):
     - Sentinel-1 VH imagery.
     - Sentinel-2 false-colour composites.
     - Reference Sentinel-2 water classifications.
     - Analyst corrections and NoData markings.
   - Represents the high-confidence scientific ground truth for model benchmarking.
2. **Weakly Labeled Dataset (`flood_weaklabeled`)**:
   - **4,385 image chips** ($512 \times 512$ pixels).
   - Labeled automatically using optical thresholding indices (e.g., NDVI, MNDWI) on Sentinel-2 scenes.
   - Excluded from initial AEGIS AI modeling to prevent label noise and large download footprints.

> **AEGIS AI Experimental Scope Focus**:  
> Under our 6 GB VRAM constraint and research integrity mandate (Rules 1 & 2), AEGIS AI initially focuses strictly on the **hand-labeled Sentinel-1 image chips** (`S1Hand` and `LabelHand`). Optical Sentinel-2 imagery (`S2Hand`) is explicitly **excluded** from this initial two-channel SAR baseline experiment.

---

## 2. Source, Provenance & Citation

### Source Repositories & Access Endpoints
- **Original GitHub Repository:** [https://github.com/cloudtostreet/Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11)
- **Dataset Documentation:** [https://github.com/cloudtostreet/Sen1Floods11/blob/master/docs/README.md](https://github.com/cloudtostreet/Sen1Floods11/blob/master/docs/README.md)
- **Primary Research Paper:**  
  Bonafilia, D., Tellman, B., Anderson, T., Issenberg, E. (2020). *"Sen1Floods11: A Georeferenced Dataset to Train and Test Deep Learning Flood Algorithms for Sentinel-1."* IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW), pp. 210–211.  
  DOI/Link: [https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html](https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html)
- **Public Google Cloud Storage Bucket:** `gs://sen1floods11/`
- **Public HTTP Mirror Endpoint:** `https://storage.googleapis.com/sen1floods11/`

### Attribution & Academic Citation Requirements
Academic citation of the original CVPRW paper is required by the dataset authors:
```bibtex
@InProceedings{Bonafilia_2020_CVPR_Workshops,
  author    = {Bonafilia, Derrick and Tellman, Beth and Anderson, Tyler and Issenberg, Erica},
  title     = {Sen1Floods11: A Georeferenced Dataset to Train and Test Deep Learning Flood Algorithms for Sentinel-1},
  booktitle = {The IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
  month     = {June},
  year      = {2020},
  pages     = {210-211}
}
```
*Copernicus Attribution*: Because input imagery originates from Copernicus Sentinel-1, downstream publications and applications must include: *"Contains modified Copernicus Sentinel data [2016–2019]"*.

---

## 3. Dataset Licensing & Status

- **Verified Fact (Repository License Absence)**:  
  The official GitHub repository (`cloudtostreet/Sen1Floods11`) does **not** contain an explicit `LICENSE` or `LICENSE.md` file in its root directory or documentation.
- **Third-Party Registries**:  
  Certain third-party catalogs (such as Radiant MLHub and EOTDL) describe Sen1Floods11 under CC BY 4.0; however, this license has **not** been formally confirmed by the primary authors in the canonical repository.
- **Current Legal Status**:  
  The exact applicable legal license for the primary dataset repository has **not yet been conclusively established**.
- **Unresolved Question / Open Issue**:  
  Formal written license confirmation from the dataset owners (Cloud to Street / authors) remains an open issue to be verified before any external or commercial deployment.

---

## 4. File Structure (Version 1.1)

In version 1.1, files are organized as Cloud Optimized GeoTIFFs (COGs) following the naming scheme `EVENT_CHIPID_LAYER.tif`:

```text
gs://sen1floods11/v1.1/
├── data/
│   └── flood_events/
│       └── HandLabeled/
│           ├── S1Hand/          # 446 Sentinel-1 2-band SAR GeoTIFF chips
│           ├── S2Hand/          # 446 Sentinel-2 optical chips (Excluded from this phase)
│           ├── LabelHand/       # 446 Ground-truth surface water classification mask GeoTIFF chips
│           └── JRCWaterHand/    # Permanent-water reference labels (JRC Global Surface Water)
├── splits/
│   └── flood_handlabeled/
│       ├── flood_train_data.csv # Official training split manifest
│       ├── flood_valid_data.csv # Official validation split manifest
│       ├── flood_test_data.csv  # Official test split manifest
│       └── flood_bolivia_data.csv # Isolated Bolivia holdout manifest
└── CNN_Chips_FTC.geojson        # Chip bounding boxes, geographic footprints, and event metadata (dataset root)
```

### Role of `JRCWaterHand` and Metadata
- **`JRCWaterHand/`**: Contains permanent-water reference labels derived from the European Commission Joint Research Centre (JRC) Global Surface Water dataset, clipped and aligned to each hand-labeled chip extent.
  > **Usage Note**: `JRCWaterHand` may be required for a separate permanent-water filtering experiment (to decouple seasonal standing water from newly inundated floodplains). It is **not** automatically part of the initial two-channel VV/VH input.
- **`CNN_Chips_FTC.geojson`**: Provides the official spatial footprints, bounding boxes, and event attributes for every chip in the dataset, required for mapping chip IDs to flood events.

---

## 5. Input Specifications: Sentinel-1 SAR Channels

### Verified Technical Facts
- **Sensor & Mode**: Sentinel-1 C-band Synthetic Aperture Radar (SAR), Interferometric Wide (IW) swath Ground Range Detected (GRD) mode (10 m spatial resolution).
- **Channels**: Each `*S1Hand.tif` file is a 2-band raster:
  - **Band 1**: VV polarization (Vertical transmit, Vertical receive).
  - **Band 2**: VH polarization (Vertical transmit, Horizontal receive).
- **Data Type**: `Float32` (32-bit single-precision floating point).
- **Physical Unit**: Radar Backscatter Coefficient ($\sigma^0$) expressed in **decibels (dB)**:
  $$\sigma^0_{\text{dB}} = 10 \cdot \log_{10}(\sigma^0)$$

### Empirical Range & Measurement Protocol
- **Removal of Assumed Bounds**: Earlier documentation referenced a generic $-45.0\text{ dB}$ to $+10.0\text{ dB}$ heuristic. This universal range is **not** an established standard across all geographic scenes and is removed.
- **Required Protocol**: Actual minimum, maximum, mean, standard deviation, percentile distributions (e.g., 1st and 99th percentiles), and NoData sentinel representations for VV and VH must be **empirically measured directly from the downloaded GeoTIFF files** before establishing normalization or clipping parameters.

---

## 6. Label Semantics & Ground Truth Masks

Each `*LabelHand.tif` file is a single-band GeoTIFF ($512 \times 512$ pixels) co-registered with the SAR chips.

### Encoded Mask Classes
| Value | Class Category | Physical & Semantic Interpretation |
|---|---|---|
| **`1`** | **Water** | Identified surface water. **Crucial Semantic Distinction**: This includes **both permanent surface water** (lakes, rivers, reservoirs) and **temporary flood water**. Not all positive pixels represent event-specific inundation. |
| **`0`** | **Non-Water** | Dry ground, unflooded terrain, urban infrastructure, and vegetation. |
| **`-1`** | **NoData / Invalid** | Missing data, swath boundaries, or areas where cloud/shadow ambiguity prevented visual ground-truthing. |

### Research Considerations & Handling
- **Masking NoData (`-1`)**: Pixels with value `-1` **must be strictly excluded** from loss computation (`ignore_index = -1` in PyTorch) and excluded from all evaluation metrics (mIoU, Precision, Recall, F1).
- **Permanent-Water Filtering (Open Research Decision)**: Because raw positive labels do not differentiate between seasonal/permanent water bodies and newly inundated floodplains, distinguishing permanent water from temporary flood inundation requires external water masks (e.g., `JRCWaterHand`). This constitutes a **separate research decision** to be evaluated during model post-processing rather than altering raw labels.

---

## 7. Official Split Methodology & Independence Analysis

### The 11 Recorded Flood Events
1. **Bolivia**
2. **Ghana**
3. **India**
4. **Mekong** (Cambodia / Vietnam / Laos)
5. **Nigeria**
6. **Pakistan**
7. **Paraguay**
8. **Somalia**
9. **Spain**
10. **Sri Lanka**
11. **United States (USA)**

### Published Partition Methodology
- **Total Hand-Labeled Pool**: Exactly **446 hand-labeled chips** are available across the 11 events.
- **Bolivia Geographic Holdout**: In the foundational research paper (Bonafilia et al., 2020), all hand-labeled chips from the **Bolivia event (reported as 15 chips)** are completely separated as a dedicated geographic holdout test set (`flood_bolivia_data.csv`).
  - *Supporting Provenance*: The reported 15-chip figure is consistent with published totals: 446 total hand-labelled chips minus the 431 chips allocated across the random splits (252 train, 89 validation, and 90 test chips: $446 - (252 + 89 + 90) = 15$).
  - *Verification Mandate*: The exact 15-chip count must be programmatically confirmed against `flood_bolivia_data.csv` and `CNN_Chips_FTC.geojson` after download.
- **Standard Random Partition**: The remaining **431 chips** are divided into:
  - **`flood_train_data.csv`**: **252 training chips** (~58.5% of the 431 chips)
  - **`flood_valid_data.csv`**: **89 validation chips** (~20.6% of the 431 chips)
  - **`flood_test_data.csv`**: **90 test chips** (~20.9% of the 431 chips)
  - Sum: $252 + 89 + 90 = 431\text{ chips}$.

### Analysis of Event Independence & Data Leakage
- **Verified Finding**: The standard 252 / 89 / 90 split was constructed using a **random chip-level partition** across the remaining 10 events.
- **Lack of Event Independence**: Because the partition was random rather than event-stratified, image chips from the **same flood events** (e.g., USA, India, Mekong) appear across the training, validation, and test subsets simultaneously.
- **Spatial Autocorrelation Risk**: Chips from the same geographic event share identical orbital passes, incidence angles, soil moisture baselines, and terrain morphologies. Evaluating on the random test set measures local interpolation rather than out-of-event geographic generalization.
- **Inspection Status**: The exact chip lists within the split CSV manifests must be parsed and programmatically verified against the metadata once downloaded to confirm exact event representation per split.

---

## 8. Recommended Experimental Evaluation Strategy

To adhere strictly to [`AGENTS.md`](file:///c:/Users/jkjus/OneDrive/Desktop/PROJECTS%20-%20CHECK/AEGIS-AI/AGENTS.md) **Rule 4** (*"Separate training, validation and test splits strictly by distinct flood events / geographical regions"*):

1. **Benchmark Baseline (Reproducibility Track)**:
   - Run initial baseline evaluation using the official 252 / 89 / 90 splits plus the Bolivia holdout (reported 15 chips) to enable direct scientific comparison with published literature (Bonafilia et al., 2020).
2. **Strict Out-of-Event Evaluation (AEGIS AI Scientific Track)**:
   - Primary Out-of-Event Test Target: **Bolivia** (reported 15 hand-labeled chips completely held out from training).
   - Additional Event Holdouts: Prior to selecting any other event (such as Somalia, Spain, or Sri Lanka) as a held-out test or validation event, the **event metadata (`CNN_Chips_FTC.geojson`) and chip counts per event must first be downloaded and inspected** to ensure that candidate holdout events contain sufficient water and land pixels to yield statistically meaningful metrics.

---

## 9. Storage Requirements Analysis

### External Storage Estimates (Unverified)
Community listings and third-party benchmark references cite the following approximations for the Sen1Floods11 v1.1 hand-labeled GeoTIFFs:
- **Sentinel-1 SAR Chips (`S1Hand/`, 446 chips)**: $\approx 695 \text{ MB}$.
- **Ground Truth Masks (`LabelHand/`, 446 chips)**: $\approx 2.43 \text{ MB}$.
- **Split CSVs and Metadata**: $< 1 \text{ MB}$.
- **Combined Hand-Labeled S1 + Label Footprint**: **$\approx 700 \text{ MB}$**.

> [!WARNING]
> **Unverified Estimates**: The specific figures of 695 MB for `S1Hand` and 2.43 MB for `LabelHand` stem from informal third-party community benchmarks. Because their exact primary provenance cannot be conclusively established from official Cloud to Street repository documentation, they are labeled as **unverified estimates** and must not be treated as confirmed dataset sizes until measured directly from the downloaded files on local storage.

### Scope Exclusion
- **Sentinel-2 Optical Chips (`S2Hand/`)**: Excluded from this phase. Optical scenes (13 bands at Float32) would multiply storage by several gigabytes without serving our initial two-channel SAR flood segmentation model.
- **Full Weakly Labeled Collection**: Excluded.

---

## 10. Reproducible Download & Verification Strategy

### Target Storage Destination
All raw dataset files will reside outside OneDrive on local storage:
```text
C:\AEGIS-DATA\raw\sen1floods11\
├── S1Hand/
├── LabelHand/
├── JRCWaterHand/
└── splits/
```
*(WSL2 path: `/mnt/c/AEGIS-DATA/raw/sen1floods11/`)*

### Download Methodology
1. **Targeted Subdirectory Fetch**:
   Download strictly `S1Hand/`, `LabelHand/`, `JRCWaterHand/`, `CNN_Chips_FTC.geojson`, and `splits/flood_handlabeled/` via Google Cloud SDK (`gsutil -m rsync` / `gcloud storage rsync`) or a deterministic Python HTTPS streaming script from `https://storage.googleapis.com/sen1floods11/v1.1/`.
2. **Post-Download Integrity Verification**:
   - Verify file counts: Exactly 446 `*S1Hand.tif` files and 446 `*LabelHand.tif` files.
   - Confirm exact chip count of `flood_bolivia_data.csv` against metadata.
   - Generate SHA-256 checksum manifest (`checksums.sha256`).
   - Run a non-modifying Rasterio audit script verifying:
     - All files open cleanly without corruption.
     - Shape equals $(512, 512)$ with CRS defined.
     - `S1Hand` band count equals 2 (`Float32`).
     - `LabelHand` pixel values are strictly within $\{-1, 0, 1\}$.
     - Compute and log actual empirical min, max, mean, and standard deviation for VV and VH.

---

## 11. Known Limitations & Research Considerations

1. **Specular Confusion**: Smooth non-water surfaces (e.g., flat asphalt runways, smooth dry sand, calm playa surfaces) can mimic the low radar backscatter of open water, causing potential commission errors.
2. **Topographic Shadows**: Steep terrain ridges cast radar shadows, resulting in low backscatter that requires topographic masking (e.g., HAND or slope masks).
3. **Emergent Vegetation**: Inundated vegetation causes corner-reflector double-bounce scattering, making flood water beneath tree canopies appear bright rather than dark.
4. **Wind Roughening**: Strong surface winds over open water generate surface roughness, increasing backscatter and causing potential omission errors.
5. **Class Imbalance**: Non-water pixels (`0`) heavily dominate water pixels (`1`), requiring loss functions resilient to class imbalance (e.g., Focal Loss, Dice/BCE combinations).
