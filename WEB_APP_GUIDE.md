# VedhKai Dual-Mode Web Application Guide

VedhKai supports two oil-spill detection pipelines inside the unified Ocean Observation Console (`server.py` + `web/`):

## 1. Starting the Application

Run `server.py` using Python 3.13 (where `torch`, `numpy`, and `Pillow` are installed):

```powershell
cd "d:\TY College\TY - EDI\VedhKai"
C:\Users\AJIT\AppData\Local\Programs\Python\Python313\python.exe server.py --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser. *(For frontend hot-reload development, run `npm run dev` inside `web/` on `http://localhost:5173` while `server.py` runs on port `8000`.)*

---

## 2. Mode 1 — Sentinel-1 GeoTIFF Mode (Binary + GIS)

- **Input:** Single-band calibrated Sentinel-1 VV GeoTIFF (`.tif` / `.tiff`), e.g. `samples\sample_sentinel1_vv_256x256.tif` or Zenodo 4672426 scenes.
- **Optional Ground Truth:** Binary GeoTIFF mask (`0`/`1`) with explicit `--assume-zero-background` opt-in when `nodata = 0`.
- **Pipeline:** GeoTIFF Validation → Percentile Normalization (`p1 = -31.0`, `scale = 12.0`) → `128×128` Patch Extraction → Binary U-Net (`runs/*/model.pt`, if trained via `train.py`).
- **Outputs:**
  - **Detection Results:** Original normalized SAR VV image, binary oil-spill mask, overlay, and conditional IoU/Precision/Recall/F1.
  - **GIS Map:** Interactive React-Leaflet map displaying the scene footprint, CRS, pixel resolution (`m × m`), WGS84 coordinates, and GeoJSON spill polygons + affected area ($\text{km}^2$) when a binary checkpoint is loaded.

---

## 3. Mode 2 — OSD Image Mode (5-Class + Confidence & Human Review)

- **Input:** OSD SAR `.jpg` / `.jpeg` / `.png` image (e.g. from `data\raw\osd\test\images\`, or via the **Load Test Sample** selector on the Upload screen).
- **Optional Ground Truth:** Matching 1-D label PNG (`0` Sea Surface, `1` Oil Spill, `2` Look-alike, `3` Ship, `4` Land) from `data\raw\osd\test\labels_1D\`.
- **Pipeline:** Single-channel grayscale verification (`in_channels = 1`) → Training-split Z-score normalization → `OsdUNet` (`runs/osd_5class_baseline/best_model.pt`) → Validation-fitted Temperature Scaling ($T = 0.66876$) → Phase 4 Human-Review Policy (`AUTO_OIL_ALERT` / `DEFER_HUMAN_REVIEW` / `NO_OIL_ALERT`).
- **Outputs:**
  - **Detection Results:** Original SAR image, 5-class segmentation mask, calibrated Confidence / Normalized Entropy map, Human Review overlay, class-wise pixel percentages, and conditional 5-class IoU/F1.
  - **Alerts & Review:** Live active scene decision plus validation/test calibration metrics (ECE, NLL, AURC) and 110-sample test triage breakdown.
  - **GIS Map Behavior:** Explicitly blocked for `.jpg`/`.png` images because they lack CRS/coordinates—no fake geographic coordinates or GIS polygons are generated.

---

## 4. Verification Tests

```powershell
# All OSD unit, pipeline, error-analysis, calibration, and dual-mode server tests
C:\Users\AJIT\AppData\Local\Programs\Python\Python313\python.exe -m unittest -v tests/test_osd.py tests/test_osd_pipeline.py tests/test_osd_phase3.py tests/test_osd_phase4.py tests/test_server_dual_mode.py

# Frontend TypeScript check & production build
cd web
npx tsc --noEmit
npm run build
```
