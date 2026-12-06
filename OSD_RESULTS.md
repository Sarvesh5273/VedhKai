# OSD Five-Class U-Net Baseline, Error Analysis & Phase 4 Calibration Results

Separate 5-class segmentation pipeline for the **Oil Spill Detection (OSD / M4D)** dataset (`data/raw/osd/`), keeping the original binary GeoTIFF U-Net (`src/model.py`, `src/data.py`, `src/metrics.py`, `train.py`, `eval_holdout.py`) untouched.

> **Baseline Status Note:** Phase 3 multi-run optimization experiments (`ce_dice`, `focal_dice`, wider channels) are implemented in `train_osd.py` and `run_osd_experiments.py`, **but full multi-run retraining was skipped due to CPU runtime constraints**. Accordingly, `runs/osd_5class_baseline/best_model.pt` remains the active baseline model, and no training-based accuracy improvements are claimed.

---

## 1. Input Channel Inspection

Auditing all **1,112** `.jpg` images in `data/osd_audit.json` (`inspect_osd_input_channels` in `src/osd_model.py`) showed:

- Stored container: 3-channel JPEG (`RGB`, `650 × 1250`).
- Bit-identical channels: **`1,112 / 1,112`** images have `R == G == B` (`max_channel_diff == 0`).
- **Selected input channels:** **`in_channels = 1`** (single grayscale intensity channel, avoiding 3× redundant input convolutions).

---

## 2. Baseline Training Configuration (`runs/osd_5class_baseline`)

| Setting | Value |
|---|---|
| Model | `OsdUNet(in_channels=1, num_classes=5, base_channels=8)` — **121,069 parameters** |
| Splits (`seed=42`) | **852 train / 150 validation / 110 untouched test** |
| Normalization (train-only) | `[0, 255] → [0, 1]`, z-score `mean = 0.517234`, `std = 0.245248` |
| Loss | Masked `CrossEntropyLoss` (`ignore_index=-100`) |
| Class weights (`0..4`) | `[0.25, 2.2597, 0.9476, 6.0, 1.0]` (smoothed inverse $\sqrt{f}$ clamped `[0.25, 6.0]`) |
| Training schedule | 10 epochs, batch size 16, `128×128` patches (`3` foreground-biased/img), Adam `lr=0.002` + CosineAnnealingLR |
| Best checkpoint | `runs/osd_5class_baseline/best_model.pt` (**Epoch 10**, `val_mean_iou = 0.361167`, `437.43s` CPU) |

---

## 3. Untouched Test Set Evaluation (`110` Samples, `89,375,000` Pixels)

Evaluated at full `650 × 1250` resolution via `eval_osd.py` (`leakage_verified_clean = true`):

- **Mean IoU (5-class mIoU):** **`0.3649`** (`36.49%`)
- **Pixel Accuracy (context only):** `0.8684` (`86.84%`)

| Class ID | Class Name | Support (Pixels) | IoU | Precision | Recall | F1-Score |
|---:|---|---:|---:|---:|---:|---:|
| `0` | Sea Surface | 80,898,518 | **0.8707** | 0.9813 | 0.8854 | 0.9309 |
| `1` | Oil Spill | 955,554 | **0.1892** | 0.2128 | 0.6307 | 0.3183 |
| `2` | Look-alike | 4,632,623 | **0.3125** | 0.3674 | 0.6766 | 0.4762 |
| `3` | Ship | 10,991 | **0.0125** | 0.0126 | 0.6197 | 0.0247 |
| `4` | Land | 2,877,314 | **0.4393** | 0.5013 | 0.7805 | 0.6104 |

### Test Confusion Matrix (`rows = True`, `cols = Predicted`)

| True \ Pred | `0` Sea | `1` Oil | `2` Look-alike | `3` Ship | `4` Land |
|---|---:|---:|---:|---:|---:|
| **`0` Sea** | 71,626,347 | 1,568,123 | 5,178,690 | 311,170 | 2,214,188 |
| **`1` Oil** | 121,753 | 602,642 | 216,917 | 324 | 13,918 |
| **`2` Look-alike** | 1,005,860 | 485,347 | 3,134,485 | 2,409 | 4,522 |
| **`3` Ship** | 2,139 | 155 | 56 | 6,811 | 1,830 |
| **`4` Land** | 234,236 | 175,401 | 1,645 | 220,367 | 2,245,665 |

---

## 4. Phase 3 Error Analysis (`analyze_osd_errors.py`)

Detailed analysis saved in `runs/osd_5class_baseline/error_analysis/error_analysis_test.json` with diagnostic highlight maps (`err_test_*.png` and `error_breakdown_test.png`):

1. **Oil vs. Look-alike Confusion:**
   - **Missed Oil (`Oil → Look-alike`):** `216,917` px (`22.70%` of all true Oil pixels; **`61.47%`** of all Oil False Negatives).
   - **False Alarm (`Look-alike → Oil`):** `485,347` px (`10.48%` of true Look-alike pixels; **`21.77%`** of all Oil False Positives).
2. **Oil False-Positive & False-Negative Pixel Breakdown:**
   - **Total Oil FP = `2,229,026` px:** Sea Surface `1,568,123` (`70.35%`), Look-alike `485,347` (`21.77%`), Land `175,401` (`7.87%`), Ship `155` (`0.01%`).
   - **Total Oil FN = `352,912` px:** Look-alike `216,917` (`61.47%`), Sea Surface `121,753` (`34.50%`), Land `13,918` (`3.94%`), Ship `324` (`0.09%`).
3. **Ship Class & Class-Imbalance Diagnosis:**
   - Ships account for only **`0.0123%`** (`10,991` px) of test pixels—an extreme **`1 : 7,360`** imbalance against Sea Surface (`90.52%`).
   - The baseline `6.0` Ship weight yielded `61.97%` recall (`6,811` TP) at the cost of `534,270` false positives (`58.24%` from Sea, `41.25%` from Land), limiting Ship precision to `1.26%`.

---

## 5. Phase 4 Confidence Calibration & Human-Review Deferral (`calibrate_and_review_osd.py`)

Temperature scaling ($T$) was fitted **strictly on the 150 validation scenes** (minimizing NLL; test data never touched during calibration), then evaluated frozen on the 110 untouched test scenes (`runs/osd_5class_baseline/phase4_calibration/calibration_and_review.json`):

- **Fitted Temperature:** **`T = 0.66876`**

| Split | Metric | Before Calibration ($T=1.0$) | After Calibration ($T=0.66876$) |
|---|---|---:|---:|
| **Validation (150 scenes)** | ECE | `0.0681` | **`0.0146`** (-78.5%) |
| **Validation (150 scenes)** | NLL | `0.3516` | **`0.3143`** |
| **Validation (150 scenes)** | Brier | `0.1803` | **`0.1730`** |
| **Test (110 untouched)** | ECE | `0.0819` | **`0.0363`** (-55.7%) |
| **Test (110 untouched)** | NLL | `0.3579` | **`0.3244`** |
| **Test (110 untouched)** | Brier | `0.1882` | **`0.1849`** |

### Selective Risk–Coverage & Human-Review Triage (110 Test Scenes)

Predeclared `ReviewPolicy` (`confidence >= 0.70`, `margin >= 0.25`, `entropy <= 0.65`, `min_oil_pixels = 250`, `defer_oil_fraction = 0.35`) routes uncertain oil predictions to **`DEFER_HUMAN_REVIEW`** instead of firing automatic alerts:

- **Risk–Coverage AURC:** **`0.0249`** (pixel error risk drops from `9.35%` at 90% coverage to `1.68%` at 70% coverage and `0.51%` at 50% coverage).
- **Scene Triage Outcomes (110 Test Scenes):**
  - **`DEFER_HUMAN_REVIEW`:** **70 scenes** (`63.6%`) — includes **21 of 22** non-oil false-alarm scenes (`95.5%` false-alarm interception) plus `49` uncertain/ambiguous oil scenes.
  - **`AUTO_OIL_ALERT`:** **39 scenes** (`35.5%`) — **`38 / 39` (`97.4%`) contain confirmed ground-truth oil**, with only **1** false-alarm scene slipping past thresholds.
  - **`NO_OIL_ALERT`:** **1 scene** (`0.9%`).
- **Confidence & Uncertainty Visualizations:** Saved in `runs/osd_5class_baseline/phase4_calibration/` (`calibration_and_review_summary.png` and `conf_review_*.png`).

---

## 6. Reproducing Commands

```powershell
# Run all OSD unit & integration tests (audit, loader, 5-class U-Net, Phase 3 error analysis, Phase 4 calibration)
C:\Users\AJIT\AppData\Local\Programs\Python\Python313\python.exe -m unittest -v tests/test_osd.py tests/test_osd_pipeline.py tests/test_osd_phase3.py tests/test_osd_phase4.py

# Phase 3 Error Analysis on baseline
C:\Users\AJIT\AppData\Local\Programs\Python\Python313\python.exe analyze_osd_errors.py --run runs/osd_5class_baseline --split test --num-visualizations 6 --threads 8

# Phase 4 Validation-Only Calibration + Human-Review Evaluation
C:\Users\AJIT\AppData\Local\Programs\Python\Python313\python.exe calibrate_and_review_osd.py --run runs/osd_5class_baseline --num-visualizations 6 --threads 8
```
