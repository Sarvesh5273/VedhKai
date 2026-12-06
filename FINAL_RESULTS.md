# VedhKai — Final Measured Results (`FINAL_RESULTS.md`)

All metrics below are directly measured from repository runs, audit manifests, and test evaluations—no projected, extrapolated, or fabricated numbers.

---

## 1. Pipeline Comparison: Sentinel-1 GeoTIFF vs. OSD Five-Class

| Dimension | Sentinel-1 GeoTIFF Mode | OSD Image Mode |
|---|---|---|
| **Dataset** | Zenodo 4672426 (`doi:10.5281/zenodo.4672426`) | OSD / Krestenitis M4D (`data/raw/osd/`) |
| **Samples** | **21** scene pairs (23 advertised; 2 missing/corrupted) | **1,112** tiles (`1,002` train + `110` test) |
| **File Format & Input** | Single-band `float32` GeoTIFF (`.tif`) in VV dB | 3-channel `.jpg` (bit-identical R/G/B → `1` ch) + `labels_1D` `.png` |
| **Image Resolution** | Variable (`1116×2340` to `4572×5701`), `10 m` pixels | Fixed `650 × 1250` px (no physical meter scale) |
| **Labels & Classes** | Binary (`1.0` = Oil; `0.0` = `nodata`, semantics unverified) | 5 classes (`0` Sea, `1` Oil, `2` Look-alike, `3` Ship, `4` Land) |
| **Split Strategy** | Date-disjoint (`18` train / `2` val / `1` test group) | Stratified (`852` train / `150` val / `110` untouched test) |
| **Model & Params** | `UNet(1 → 1)` (`src/model.py`) | `OsdUNet(1 → 5, base=8)` (`121,069` params) |
| **Loss Function** | Masked class-weighted `BCEWithLogitsLoss` | Masked class-weighted `CrossEntropyLoss` |
| **Georeferencing / GIS** | **Yes** (`EPSG:32616`, GeoJSON polygons, $\text{km}^2$ area) | **No** (`georeferenced: false`; image-based outputs only) |
| **Calibration & Deferral** | **Planned** (not implemented on binary GeoTIFF) | **Implemented** ($T = 0.66876$, `ReviewPolicy` triage) |

---

## 2. Sentinel-1 GeoTIFF Binary Holdout Benchmark

Source: [README.md](file:///d:/TY%20College/TY%20-%20EDI/VedhKai/README.md) (`eval_holdout.py` on held-out scene `2018_12_31_b`, `seed = 42`, `96` non-overlapping `128×128` tiles, `--assume-zero-background`):

| Model | IoU | Precision | Recall | F1-Score | Accuracy (Context) | ECE / Review |
|---|---:|---:|---:|---:|---:|---|
| **VedhKai Binary U-Net** | **0.354** | **0.365** | **0.925** | **0.523** | 0.869 | Not implemented |
| **All-Background Baseline ("Accuracy Trap")** | 0.000 | — | 0.000 | 0.000 | **0.996** | — |

---

## 3. OSD Five-Class Baseline Results (`110` Untouched Test Samples)

Source: [runs/osd_5class_baseline/test_results.json](file:///d:/TY%20College/TY%20-%20EDI/VedhKai/runs/osd_5class_baseline/test_results.json) (`best_model.pt` at Epoch 10, `89,375,000` full-resolution test pixels):

- **Validation (`150` scenes, Epoch 10):** `val_loss = 0.488484`, **`val_mean_iou = 0.361167`**, `val_oil_iou = 0.187675`, `val_lookalike_iou = 0.362355`
- **Test Summary (`110` scenes):** **`mean_iou = 0.3649`** (`0.364852`), **`mean_f1 = 0.4721`**, `pixel_accuracy = 0.8684`

### Per-Class Test Metrics

| Class ID | Class Name | Support (Pixels) | Dataset Share | IoU | Precision | Recall | F1-Score |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0` | Sea Surface | 80,898,518 | 90.5158% | **0.8707** | 0.9813 | 0.8854 | 0.9309 |
| `1` | Oil Spill | 955,554 | 1.0692% | **0.1892** | 0.2128 | 0.6307 | 0.3183 |
| `2` | Look-alike | 4,632,623 | 5.1834% | **0.3125** | 0.3674 | 0.6766 | 0.4762 |
| `3` | Ship | 10,991 | 0.0123% | **0.0125** | 0.0126 | 0.6197 | 0.0247 |
| `4` | Land | 2,877,314 | 3.2194% | **0.4393** | 0.5013 | 0.7805 | 0.6104 |

### 5×5 Test Confusion Matrix (`rows = True`, `cols = Predicted`)

| True \ Pred | `0` Sea | `1` Oil | `2` Look-alike | `3` Ship | `4` Land |
|---|---:|---:|---:|---:|---:|
| **`0` Sea** | 71,626,347 | 1,568,123 | 5,178,690 | 311,170 | 2,214,188 |
| **`1` Oil** | 121,753 | 602,642 | 216,917 | 324 | 13,918 |
| **`2` Look-alike** | 1,005,860 | 485,347 | 3,134,485 | 2,409 | 4,522 |
| **`3` Ship** | 2,139 | 155 | 56 | 6,811 | 1,830 |
| **`4` Land** | 234,236 | 175,401 | 1,645 | 220,367 | 2,245,665 |

---

## 4. Phase 3 Error Analysis Summary (OSD Baseline)

Source: [runs/osd_5class_baseline/error_analysis/error_analysis_test.json](file:///d:/TY%20College/TY%20-%20EDI/VedhKai/runs/osd_5class_baseline/error_analysis/error_analysis_test.json)

| Error Metric | Pixels | Percentage |
|---|---:|---:|
| **Oil False Positives (Total)** | 2,229,026 | — |
| ↳ Sea Surface → Oil | 1,568,123 | **70.35%** of Oil FPs |
| ↳ Look-alike → Oil | 485,347 | **21.77%** of Oil FPs (10.48% of Look-alike) |
| ↳ Land → Oil | 175,401 | **7.87%** of Oil FPs |
| ↳ Ship → Oil | 155 | **0.01%** of Oil FPs |
| **Oil False Negatives (Total)** | 352,912 | — |
| ↳ Oil → Look-alike | 216,917 | **61.47%** of Oil FNs (22.70% of True Oil) |
| ↳ Oil → Sea Surface | 121,753 | **34.50%** of Oil FNs |
| ↳ Oil → Land / Ship | 14,242 | **4.04%** of Oil FNs |
| **Ship Imbalance vs. Sea** | `10,991` vs `80,898,518` | **`1 : 7,360.43`** (534,270 FPs: 58.24% Sea, 41.25% Land) |

*(Note: Phase 3 multi-run training experiments were skipped due to CPU runtime limits; `runs/osd_5class_baseline/best_model.pt` remains the baseline model.)*

---

## 5. Phase 4 Calibration & Human-Review Statistics (OSD)

Source: [runs/osd_5class_baseline/phase4_calibration/calibration_and_review.json](file:///d:/TY%20College/TY%20-%20EDI/VedhKai/runs/osd_5class_baseline/phase4_calibration/calibration_and_review.json) (scalar temperature **`T = 0.66876`** fitted on validation only):

| Split | ECE Before → After | NLL Before → After | Brier Before → After |
|---|---|---|---|
| **Validation (`150` scenes, fit)** | `0.0681` → **`0.0146`** (-78.5%) | `0.3516` → **`0.3143`** | `0.1803` → **`0.1730`** |
| **Test (`110` scenes, frozen $T$)** | `0.0819` → **`0.0363`** (-55.7%) | `0.3579` → **`0.3244`** | `0.1882` → **`0.1849`** |

- **Test Selective Risk–Coverage (`AURC = 0.0249`):**
  - 100% coverage: `12.97%` pixel error risk (`conf >= 0.237`)
  - 90% coverage: `9.35%` pixel error risk (`conf >= 0.613`)
  - 70% coverage: `1.68%` pixel error risk (`conf >= 0.858`)
  - 50% coverage: `0.51%` pixel error risk (`conf >= 0.960`)
- **Test Scene Human-Review Triage (`110` scenes):**
  - **`DEFER_HUMAN_REVIEW`:** **70** scenes (`63.6%`) — intercepted **21 / 22 (`95.5%`)** non-oil false-alarm scenes + `49` uncertain oil scenes.
  - **`AUTO_OIL_ALERT`:** **39** scenes (`35.5%`) — **`38 / 39` (`97.4%`)** contain confirmed ground-truth oil (`1` false-alarm scene).
  - **`NO_OIL_ALERT`:** **1** scene (`0.9%`, `1` scene with GT oil missed).

---

## 6. Final Validation & Sample Verification Status

| Check | Outcome | Scope / Notes |
|---|---|---|
| OSD Unit, Pipeline, Phase 3, Phase 4 & Server Tests | **21 / 21 PASSED** (`4.886s`) | `unittest` on Python 3.13 + PyTorch 2.8.0+cpu |
| `src/gis.py` Projection, Area & GeoJSON Check | **PASSED** | `EPSG:32616` UTM → WGS84, `100 m²/px`, polygon holes |
| Frontend GeoTIFF Geometry (`verify_gis.mjs`) | **PASSED** | Verified on `samples/sample_sentinel1_vv_256x256.tif` & mask (`0.2999 km²`) |
| Frontend TypeScript (`npx tsc --noEmit`) & Build (`vite build`) | **PASSED** | Zero TS errors; built `web/dist/` |
| Live HTTP Endpoint Verification (`server.py` Python 3.13) | **PASSED** | `/api/status`, `/api/runs`, `/api/osd/summary`, `/api/predict` (`mode=osd` on `img_0028.jpg` & `img_0095.jpg`) |
| Legacy GeoTIFF Pytest Suite (`tests/test_pipeline.py`, `tests/test_gis.py`) | **BLOCKED (Env)** | `pytest` & `rasterio` not installed in system Python; `data/raw/zenodo-4672426/` & `runs/*/model.pt` absent locally |
