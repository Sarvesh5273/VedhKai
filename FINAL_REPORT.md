# VedhKai — Final Project Research & Engineering Report (`FINAL_REPORT.md`)

> **VedhKai** — वेध (Sanskrit: *penetrating*) + 海 (Japanese: *ocean*).  
> Reproducible AI-assisted SAR ocean observation with dual-mode detection, geospatial boundary mapping, calibrated uncertainty estimation, and selective human-review deferral.

---

## 1. Project Architecture Overview

VedhKai is organized into two cleanly isolated, reproducible ML pipelines unified behind a dual-mode web application (`server.py` + `web/`):

```text
VedhKai/
├── audit_dataset.py               # Zenodo GeoTIFF dataset audit → data/audit.json
├── train.py / eval_holdout.py     # Binary Sentinel-1 GeoTIFF U-Net pipeline (preserved)
├── src/
│   ├── data.py, model.py, metrics.py  # Original GeoTIFF binary U-Net modules (untouched)
│   ├── gis.py                     # CRS/affine metadata, UTM→WGS84, GeoJSON & km² area
│   ├── osd_data.py                # OSD JPG/PNG audit loader, normalization, stratified split
│   ├── osd_model.py               # Input channel inspector + 5-class OsdUNet
│   ├── osd_metrics.py             # 5×5 confusion matrix, per-class IoU/F1, CE/Dice/Focal losses
│   ├── osd_error_analysis.py      # Oil vs Look-alike decomposition & error highlight maps
│   └── osd_uncertainty.py         # Temperature scaling, ECE/NLL/Brier, entropy & human review
├── audit_osd.py                   # OSD 1,112-sample audit → data/osd_audit.json
├── train_osd.py / eval_osd.py     # Separate 5-class OSD U-Net training & 110-test evaluation
├── analyze_osd_errors.py          # Phase 3 error diagnostics & highlight visualizations
├── calibrate_and_review_osd.py    # Phase 4 validation-only calibration & human-review triage
├── run_osd_experiments.py         # Phase 3 comparison harness (skipped due to CPU limits)
├── server.py                      # HTTP bridge serving web/dist + GeoTIFF & OSD APIs
├── web/                           # React 19 + TypeScript + Vite + React-Leaflet console
├── samples/                       # Synthetic GeoTIFF test fixture + matching mask (256×256)
├── data/
│   ├── audit.json                 # SHA-256 manifest for 21 Zenodo GeoTIFF scenes
│   ├── osd_audit.json             # SHA-256 manifest for 1,112 OSD JPG/PNG samples
│   └── raw/osd/                   # OSD dataset (1,002 train / 110 test)
└── tests/                         # Unit & integration test suites
```

---

## 2. Datasets & Preprocessing

### 2.1 Zenodo 4672426 (Sentinel-1 GeoTIFF Mode)
- **Source & Sensor:** Gulf of Mexico Sentinel-1 VV dB (`float32`), `EPSG:32616` (`10 m × 10 m`), 21 observed image/mask pairs (23 advertised; 2 missing/corrupted), ~195M pixels (`2.13%` oil).
- **Preprocessing & Safety Guards (`src/data.py`):**
  1. **Date-disjoint splitting:** `split_scenes()` rejects overlapping acquisition dates (fixing 3 leaked dates in the creator's original split).
  2. **Zero-nodata guard:** Creator masks set `nodata = 0.0` with unverified background semantics; `iter_patches()` refuses to treat `0` as confirmed negative unless `--assume-zero-background` is passed.
  3. **Percentile normalization:** Scales `[p1, p99]` (`-31.0 dB` to `-19.0 dB`) to `[0, 1]` using training-split statistics only.
  4. **Edge-clamped `128×128` patching:** Excludes out-of-bounds padding and NaNs via `valid_mask`.

### 2.2 OSD / Krestenitis M4D Dataset (OSD Image Mode)
- **Source & Composition (`data/osd_audit.json`):** `1,112` samples (`1,002` train + `110` test), all `650 × 1250` px (`903,500,000` total pixels), with 5 explicit classes in `labels_1D/*.png`:
  - `0` Sea Surface (`88.30%`), `1` Oil Spill (`1.01%`), `2` Look-alike (`5.59%`), `3` Ship (`0.04%`), `4` Land (`5.06%`).
- **Channel Inspection (`inspect_osd_input_channels`):** Programmatic inspection of all `1,112` `.jpg` images confirmed every file stores 3 bit-identical RGB channels (`max_channel_diff == 0`). Therefore, `OsdUNet` uses **`in_channels = 1`**.
- **Preprocessing & Splitting (`src/osd_data.py`):**
  - Scales `[0, 255]` intensities to `[0, 1]`, then standardizes with training-only statistics (`mean = 0.517234`, `std = 0.245248`).
  - Stratifies `1,002` training samples deterministically (`seed = 42`, `val_fraction = 0.15`) into **`852` train / `150` validation**, keeping all **`110` test samples untouched**.

---

## 3. Model Architectures, Training & Evaluation

- **Binary GeoTIFF U-Net (`src/model.py`):** 3-level deterministic U-Net (`1 → 8 → 16 → 32 → 64` bottleneck → `1`) trained with `valid_mask`-masked weighted `BCEWithLogitsLoss`. Holdout evaluation on `2018_12_31_b` (`96` tiles) achieved **IoU `0.354`, Recall `0.925`, Precision `0.365`, F1 `0.523`**, versus **`0.000` IoU** (`0.996` accuracy) for an all-background shortcut.
- **OSD 5-Class U-Net (`src/osd_model.py`):** Separate 3-level U-Net (`OsdUNet(in_channels=1, num_classes=5, base_channels=8)`, **121,069 parameters**) trained for 10 epochs (`batch_size=16`, `128×128` foreground-biased patches, Adam `lr=0.002`, CosineAnnealingLR, `ignore_index=-100` masked `CrossEntropyLoss` with smoothed inverse $\sqrt{f}$ weights `[0.25, 2.2597, 0.9476, 6.0, 1.0]`).
- **Untouched 110-Test Evaluation (`eval_osd.py`):** Full `650 × 1250` evaluation yielded **5-class mIoU `0.3649`** (`Oil IoU = 0.1892`, `Look-alike IoU = 0.3125`, `Land IoU = 0.4393`, `Sea IoU = 0.8707`, `Ship IoU = 0.0125`). See [FINAL_RESULTS.md](file:///d:/TY%20College/TY%20-%20EDI/VedhKai/FINAL_RESULTS.md) for full tables.

---

## 4. Phase 3 Error Analysis & Phase 4 Calibration / Human Review

- **Error Analysis (`analyze_osd_errors.py`):**
  - **Oil vs. Look-alike:** `61.47%` of all missed Oil (`216,917` px) was misclassified as Look-alike, while `21.77%` of Oil false positives (`485,347` px) came from Look-alikes (`70.35%` came from dark Sea Surface zones).
  - **Ship Imbalance:** Ships occupy `0.0123%` of test pixels (`1 : 7,360` vs. Sea); aggressive class weighting (`6.0`) pushed Ship recall to `61.97%` while generating `534,270` false positives (`1.26%` precision).
  - *Optimization Note:* `ce_dice`, `focal_dice`, and wider-channel runs were implemented in `train_osd.py` and `run_osd_experiments.py`, but multi-run retraining was skipped due to CPU runtime limits.
- **Validation-Only Calibration & Selective Deferral (`calibrate_and_review_osd.py`):**
  - Fitting scalar temperature **`T = 0.66876`** on the `150` validation scenes reduced Validation ECE from `0.0681` to **`0.0146`** and unseen Test ECE from `0.0819` to **`0.0363`** (Test NLL `0.3579 → 0.3244`).
  - Applying `ReviewPolicy` (`confidence >= 0.70`, `margin >= 0.25`, `entropy <= 0.65`, `min_oil_pixels = 250`, `defer_oil_fraction = 0.35`) to the `110` test scenes deferred **70 scenes** (`63.6%`) to human review—**intercepting 21 of 22 (`95.5%`) non-oil false-alarm scenes**—while passing **39 automatic alerts** of which **`38 / 39` (`97.4%`)** contained confirmed ground-truth oil.

---

## 5. System Workflow & Dual-Mode Web Application

1. **Sentinel-1 GeoTIFF Mode:** `.tif/.tiff` upload → `geotiff.js` header/band/CRS validation → percentile normalization → `128×128` patching → binary U-Net (if `runs/*/model.pt` present) → React-Leaflet GIS map (`src/gis.py` + `gisGeometry.ts`) showing scene footprint, CRS, resolution, GeoJSON spill polygons, and affected area ($\text{km}^2$).
2. **OSD Image Mode:** `.jpg/.png` upload → 1-channel check → Z-score normalization → `OsdUNet` (`runs/osd_5class_baseline/best_model.pt`) → Temperature Scaling ($T = 0.66876$) → 4-panel visualization (`SAR | 5-Class Mask | Confidence/Entropy Map | Human Review Overlay`), class percentages, conditional 5-class metrics, and `AUTO_OIL_ALERT` / `DEFER_HUMAN_REVIEW` / `NO_OIL_ALERT` decision.

---

## 6. Research Gaps, Limitations & Future Improvements

1. **Why OSD Images Cannot Be Geographically Mapped:**
   OSD `.jpg` and `.png` files are plain raster image exports without GeoTIFF `GeoKeyDirectoryTag` (CRS), `ModelPixelScaleTag`, or `ModelTiepointTag` (affine transform). Without verified Sentinel-1 product IDs and georeferencing headers from M4D, projecting OSD predictions onto a map or computing $\text{km}^2$ area would require fabricating coordinates—which VedhKai explicitly refuses to do.
2. **Unverified Zenodo Background Semantics & Missing Local GeoTIFF Weights:**
   Zenodo 4672426 masks label `nodata = 0.0`; raw Zenodo rasters and a trained binary `runs/*/model.pt` checkpoint are not present in this local workspace (`rasterio`/`pytest` also require syncing the `uv` `.venv`).
3. **Baseline Capacity & Ship Imbalance:**
   The OSD model remains a lightweight `121k`-parameter baseline (`10` epochs on CPU). Running the implemented `ce_dice` / `focal_dice` + `gentle_cap3` experiments or a pretrained encoder on GPU (Phase 2–3 in [PLAN.md](file:///d:/TY%20College/TY%20-%20EDI/VedhKai/PLAN.md)), along with lookalike-aware feature calibration and external-region validation (Phase 4), are the primary next steps for publication.
