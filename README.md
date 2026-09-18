# VedhKai — Penetrating Ocean Observation for SAR Oil-Spill Detection

> **VedhKai** — वेध (Sanskrit: penetrating) + 海 (Japanese: ocean). The satellite
> watches water with deep, unhurried precision. When it is uncertain, it says so.

Reproducible research baseline for SAR oil-spill segmentation.
**Status: pipeline verified, research not yet claimable.**
Read `RESEARCH.md` for the literature picture and `PLAN.md` for the phased plan.

---

## 1. What this project is about

Oil spills detected by satellite (SAR) need fast, reliable automated detection. But
current systems either miss spills or flood operators with false alarms — especially when
waves, clouds, or low-wind zones look like oil. The research question:

> Can a model learn to say **"I'm not sure — send this to a human"** and reduce false
> alarms on unseen regions **without hiding real spills?**

This repo is the reproducible foundation for answering that question. It is **not** the
answer yet.

## 2. The problem in one picture

```mermaid
pie title What the satellite actually sees (2.1% oil)
    "Sea surface (no oil)" : 97.873
    "Oil spill" : 2.127
```

Oil is a needle in a haystack. A model that predicts "all water" gets **97.9% accuracy**
and **zero IoU** — the accuracy trap. Every number in this repo is reported as IoU,
precision, recall and F1, never accuracy alone.

## 3. The dataset

```mermaid
xychart-beta
    title "Oil coverage per scene (% of pixels)"
    x-axis ["08_21", "09_14", "12_07", "07_b", "12_19", "19_b", "31_b", "0816", "0908", "0224", "0307", "0319", "0331", "0822", "09_26", "19_d", "19_e", "19_f", "1015", "224b", "19b"]
    y-axis "Oil pixels (%)" 0 --> 8
    bar [2.0, 4.3, 1.6, 0.3, 1.7, 0.9, 3.7, 1.1, 1.0, 1.3, 0.6, 0.5, 0.3, 0.3, 3.3, 2.3, 0.5, 7.2, 5.2, 1.0, 1.0]
```

| Property | Value |
|---|---|
| Source | Zenodo 4672426, CC-BY-4.0 (Gulf of Mexico, Sentinel-1 VV dB) |
| Scenes | **21** (advertised 23; 2 pairs missing or corrupted) |
| Total pixels | 195M (oil: 4.1M = 2.1%) |
| Oil range | 0.29% – 7.18% per scene (extreme imbalance) |
| Masks | Binary: 1.0 = oil, 0.0 = nodata (background semantics **unverified**) |
| CRS | EPSG:32616, 10m resolution |
| Audit | `data/audit.json` — SHA-256 for every file, committed |

## 4. Model architecture

```mermaid
flowchart LR
    subgraph encoder["Encoder"]
        direction TB
        E1["ConvBlock\n1→8ch\n128×128"] --> P1["MaxPool 2×2"]
        P1 --> E2["ConvBlock\n8→16ch\n64×64"]
        E2 --> P2["MaxPool 2×2"]
        P2 --> E3["ConvBlock\n16→32ch\n32×32"]
        E3 --> P3["MaxPool 2×2"]
    end

    subgraph bottleneck["Bottleneck"]
        B["ConvBlock\n32→64ch\n16×16"]
    end

    subgraph decoder["Decoder"]
        direction TB
        U3["UpConv 2×2\n64→32ch"] --> D3["ConvBlock\n64→32ch\n32×32"]
        D3 --> U2["UpConv 2×2\n32→16ch"]
        U2 --> D2["ConvBlock\n32→16ch\n64×64"]
        D2 --> U1["UpConv 2×2\n16→8ch"]
        U1 --> D1["ConvBlock\n16→8ch\n128×128"]
    end

    subgraph head["Output"]
        H["1×1 Conv\n8→1ch\n128×128"]
    end

    E1 -.->|"skip"| D1
    E2 -.->|"skip"| D2
    E3 -.->|"skip"| D3

    P3 --> B
    B --> U3
    D1 --> H

    style encoder fill:#1a1a2e,stroke:#16213e,color:#e0e0e0
    style bottleneck fill:#0f3460,stroke:#16213e,color:#e0e0e0
    style decoder fill:#1a1a2e,stroke:#16213e,color:#e0e0e0
    style head fill:#533483,stroke:#16213e,color:#e0e0e0
```

The architecture is a standard 3-level U-Net. The research contribution is **not** the
architecture — it is what happens **after** the raw output: calibration, uncertainty
estimation, and selective deferral.

## 5. How a SAR patch flows through the system

```mermaid
flowchart TD
    RAW["Sentinel-1 VV dB\nraw GeoTIFF\nfloat32"] --> AUDIT["SHA-256 verified\nagainst audit.json"]
    AUDIT --> SPLIT["split_scenes()\nacquisition-date grouped\n(no date leakage)"]
    SPLIT --> NORM["normalize()\ntrain-split percentiles\np1=−31.0, p99=−19.0"]
    NORM --> PATCH["extract_patches()\n128×128 tiles\nedge-clamped, seeded grid"]
    PATCH --> VALID["valid mask =\ninside scene\nAND finite values\nAND image nodata mask"]
    VALID --> MASK{"Mask nodata=0?"}
    MASK -->|"caller passes\n--assume-zero-background"| BACKFILL["backfill invalid pixels\nwith offset → normalize to 0"]
    MASK -->|"no opt-in"| REJECT["REJECT\n(we don't know what\nzero means)"]
    BACKFILL --> MODEL["U-Net forward\nseeded, deterministic"]
    MODEL --> SIGMOID["sigmoid → oil probability\nper pixel"]
    SIGMOID --> THRESHOLD["0.5 threshold → binary mask"]
    THRESHOLD --> CONFUSION["masked confusion counts\ninvalid pixels excluded\nfrom ALL cells"]
    CONFUSION --> METRICS["IoU / Precision / Recall / F1\nper scene, per tile"]
```

## 6. The three guards (why things fail loudly)

```mermaid
flowchart TD
    subgraph G1["Guard 1: date leakage"]
        A1["Supplied split shares\n3 dates across train/test"] --> B1["split_scenes rejects\nunknown/overlapping groups"]
        B1 --> C1["date-disjoint splits\n(conservative)"]
    end

    subgraph G2["Guard 2: unknown background"]
        A2["Mask nodata=0\n(semantics unclear)"] --> B2["iter_patches refuses\nunless --assume-zero-background"]
        B2 --> C2["explicit documented\nassumption, not silent error"]
    end

    subgraph G3["Guard 3: metric inflation"]
        A3["Padding / NaN / out-of-bounds\ncould create false negatives"] --> B3["valid mask excludes them;\nmasked pixels enter NO\ncell (regression-tested)"]
        B3 --> C3["metrics reflect real pixels\nonly"]
    end

    style G1 fill:#1a1a2e,stroke:#e74c3c,color:#e0e0e0
    style G2 fill:#1a1a2e,stroke:#e67e22,color:#e0e0e0
    style G3 fill:#1a1a2e,stroke:#2ecc71,color:#e0e0e0
```

## 7. The research question: deferred review

```mermaid
flowchart LR
    subgraph NOW["Current systems"]
        direction TB
        N1["Model sees tile"] --> N2["Predict: oil / no oil"]
        N2 -->|"always decides"| N3["Alert or ignore"]
        N3 --> N4["Operators overwhelmed\nby false alarms"]
    end

    subgraph FUTURE["VedhKai goal"]
        direction TB
        F1["Model sees tile"] --> F2["Predict: oil / no oil\n+ confidence score"]
        F2 --> F3{"Confidence\nabove threshold?"}
        F3 -->|"high confidence"| F4["Automated alert"]
        F3 -->|"uncertain"| F5["Defer to human review"]
        F5 --> F6["Operator checks\ncritical cases only"]
    end

    NOW -->|"measured by"| R1["risk–coverage curve:\nhow many tiles deferred\nvs how many spills missed"]
    FUTURE -->|"measured by"| R2["same curve,\ncompared at matched\nreview workload"]

    style NOW fill:#1a1a2e,stroke:#e74c3c,color:#e0e0e0
    style FUTURE fill:#1a1a2e,stroke:#2ecc71,color:#e0e0e0
```

The research gap: prior work uses confidence filtering ("reject low-confidence"), but
does not measure **end-to-end event recall** at a fixed review budget with
**calibrated** probabilities under geographic shift. That is what VedhKai tests.

## 8. What exists today vs what is planned

```mermaid
flowchart LR
    subgraph DONE["Done & verified"]
        D1["Dataset audit\n(21 scenes, SHA-256)"]
        D2["Date-grouped splits\n(no leakage)"]
        D3["Patch pipeline\n(valid masking)"]
        D4["Weighted BCE\n(no collapse)"]
        D5["23 regression tests"]
        D6["Holdout eval script"]
    end

    subgraph RESULTS["First holdout result"]
        R1["Scene 2018_12_31_b\n(seed 42, 96 tiles)"]
        R2["Model: IoU 0.354\nRecall 0.925, Precision 0.365"]
        R3["All-background: IoU 0.0\nAccuracy 0.996"]
    end

    subgraph BLOCKED["Blocked on you"]
        B1["OSD dataset access\n(supervisor email to M4D)"]
    end

    subgraph PLANNED["Planned"]
        P1["Phase 2: per-class\nbaseline on OSD"]
        P2["Phase 3: calibration\n+ defer-for-review"]
        P3["Phase 4: external\nregion validation"]
        P4["Phase 5: paper\n(TGRS/GRSL, no fee)"]
    end

    DONE --> RESULTS
    RESULTS --> BLOCKED
    BLOCKED --> PLANNED

    style DONE fill:#1a1a2e,stroke:#2ecc71,color:#e0e0e0
    style RESULTS fill:#1a1a2e,stroke:#3498db,color:#e0e0e0
    style BLOCKED fill:#1a1a2e,stroke:#e74c3c,color:#e0e0e0
    style PLANNED fill:#1a1a2e,stroke:#95a5a6,color:#e0e0e0
```

## 9. First holdout result (honest numbers)

```mermaid
xychart-beta
    title "Holdout scene 2018_12_31_b — model vs all-background baseline"
    x-axis ["IoU", "Precision", "Recall", "F1"]
    y-axis "Score" 0 --> 1
    bar [0.354, 0.365, 0.925, 0.523]
    bar [0.0, 0.0, 0.0, 0.0]
```

| | Model (VedhKai demo) | All-background "shortcut" |
|---|---|---|
| IoU | **0.354** | 0.0 |
| Precision | 0.365 | — |
| Recall | 0.925 | 0.0 |
| F1 | 0.523 | 0.0 |
| Accuracy | 0.869 | **0.996** (the trap) |

**Takeaway:** the model finds oil (92.5% recall) but over-predicts (36.5% precision).
The accuracy trap is real: an all-background model scores 99.6% accuracy. This is why
we never report accuracy alone. Full calibration and threshold tuning are Phase 3 research.

## 10. Repository layout

```text
VedhKai/
├── audit_dataset.py        # one-time dataset audit → data/audit.json
├── train.py                # reproducible training entry point
├── eval_holdout.py         # score checkpoint on never-opened test scenes
├── src/
│   ├── data.py             # patches, normalization, date-grouped splits
│   ├── metrics.py          # masked confusion + IoU/P/R/F1
│   └── model.py            # deterministic U-Net + seeding
├── tests/                  # 23 regression tests
├── data/
│   ├── audit.json          # committed (SHA-256 for every file)
│   └── raw/                # gitignored rasters (~1.7 GB)
├── runs/                   # gitignored: config + results + model per run
├── RESEARCH.md             # literature review + verified prior work
└── PLAN.md                 # phased plan with exit criteria
```

## 11. Getting started

```bash
# environment
uv sync --python /opt/homebrew/bin/python3.11

# quality gates (all must pass)
uv run ruff check .
uv run mypy .
uv run pytest -q

# re-audit dataset
uv run python audit_dataset.py \
    --data data/raw/zenodo-4672426 \
    --output data/audit.json

# smoke training
uv run python train.py \
    --output runs/my_smoke \
    --epochs 8 \
    --patches-per-scene 96 \
    --batch-size 8 \
    --base-channels 8 \
    --assume-zero-background

# holdout evaluation (first-ever use of test scenes)
uv run python eval_holdout.py --run runs/my_smoke
```

Get the data: download `Radar_data.rar` from
[Zenodo 4672426](https://zenodo.org/records/4672426) (md5
`cff59307844603e86d2b1c641d1b5a37`), extract to `data/raw/zenodo-4672426/`.

## 12. Team rules

1. **Never** treat mask zeros as background without the opt-in flag and a written note.
2. **Never** touch test scenes outside a predeclared final run.
3. Every number must trace back to a `runs/<name>/config.json`.
4. Commits: one logical change, message explains *why*.
5. Before pushing: ruff + mypy + pytest, all green.

## 13. Current blocker

**OSD/Krestenitis dataset access.** Requires a supervisor's institutional email to
mikrestenitis@iti.gr (template: https://mklab.iti.gr/files/Email_Template.pdf).
Without this, the project stops at the pipeline-verification stage.
