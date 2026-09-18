# VedhKai — Penetrating Ocean Observation for SAR Oil-Spill Detection

Reproducible foundation for a research study on SAR oil-spill segmentation.
**Status: pipeline verified, research not yet claimable.** Read `RESEARCH.md` for the
literature picture and `PLAN.md` for the phased plan. Everything below is what actually
exists in this repo and how to run it.

> **VedhKai** — वेध (Sanskrit: penetrating) + 海 (Japanese: ocean). The satellite
> watches water with deep, unhurried precision. When it is uncertain, it says so.

---

## 1. Why this repo exists

The original project idea (YOLOv8 + GIS dashboard) is already covered by published work —
it is an engineering product, not research. After a sourced literature review
(`RESEARCH.md`), the working direction is:

> Teach a segmentation model not only *where* oil is, but *when it is unsure*, and
> measure whether "defer this tile for human review" reduces false alarms on
> geographically unseen scenes **without hiding missed spills**.

That question is **provisional** — novelty is not yet verified, and the current dataset
cannot support publication on its own. What this repo guarantees is that every number
that will ever be produced here is **reproducible, checksummed, and leakage-aware**.

## 2. Repository layout

```text
EDI/
├── audit_dataset.py      # One-time dataset audit -> data/audit.json (hashes, CRS, labels)
├── train.py              # Reproducible training/eval entry point (writes runs/<name>/)
├── src/
│   ├── data.py           # Patch extraction, normalization, date-grouped splits, guards
│   ├── metrics.py        # Masked confusion counts + IoU/precision/recall/F1
│   └── model.py          # Tiny deterministic U-Net + seeding helpers
├── tests/                # 23 regression tests locking down all invariants
├── data/
│   ├── audit.json        # COMMITTED audit report (ground truth about the dataset)
│   └── raw/              # Downloaded rasters (gitignored; ~1.7 GB uncompressed)
├── runs/                 # One folder per run: config.json, results.json, model.pt (gitignored)
├── RESEARCH.md           # What prior work exists; where the provisional gap is
└── PLAN.md               # Phased plan with exit criteria and predeclared failure states
```

## 3. How the pipeline works

### 3.1 End-to-end flow

```mermaid
flowchart TD
    A["Zenodo 4672426\n(CC-BY-4.0, Gulf of Mexico)"] --> B["audit_dataset.py\nSHA-256 every pair\nrecord CRS/labels/nodata"]
    B --> C["data/audit.json\n(committed ground truth)"]
    C --> D["train.py\nverify checksums BEFORE training"]
    D --> E["split_scenes\nby acquisition DATE\n(no date leakage)"]
    E --> F["normalization stats\nfrom TRAIN split only"]
    F --> G["patch sampling\nper scene, seeded"]
    G --> H["iter_patches\nvalid = inside AND finite AND\nimage-nodata AND (opt-in) mask-valid"]
    H --> I["tiny U-Net\nseeded, deterministic CPU"]
    I --> J["masked loss\n(invalid pixels ignored)"]
    J --> K["evaluate on sampled\nval tiles, per scene"]
    K --> L["runs/<name>/\nconfig + results + model\n(provenance trail)"]
    M["held-out TEST scenes\nNEVER opened"]:::locked
    classDef locked fill:#fdd,stroke:#c00,color:#900;
```

### 3.1.1 What a run directory contains

Every execution of `train.py` writes an evidence bundle into `runs/<name>/`:

```mermaid
flowchart LR
    R["runs/smoke_verified_a/"] --> C["config.json\nargs, versions (torch/numpy/rasterio/GDAL),\nthreads, normalization, splits, per-tile\ncoordinates, code+data SHA-256, limitations"]
    R --> S["model.pt\nweights + normalization stats + arch width"]
    R --> O["results.json\nhistory, per-scene counts/metrics,\ntest_evaluated: false"]
```

Two runs with the same seed produce **byte-identical** histories and weights; the run
records enough provenance (input hashes, code hashes, exact tile coordinates) for a
third party to re-derive every number.

### 3.2 The leakage guards (why they exist)

Three separate data problems were found in the audit, and each has a code-level guard:

```mermaid
flowchart TD
    subgraph P1["Problem 1: supplied split leaks 3 dates across train/test"]
        G1["split_scenes groups by date; rejects\noverlapping/unknown/empty groups"]
    end
    subgraph P2["Problem 2: mask nodata=0 means 'unknown', not 'no oil'"]
        G2["iter_patches raises unless caller passes\n--assume-zero-background (smoke-only opt-in)"]
    end
    subgraph P3["Problem 3: wrong pixels could silently inflate metrics"]
        G3["valid mask excludes nodata/NaN/out-of-bounds;\nmasked pixels can enter NO confusion cell\n(regression-tested); padding normalizes to 0"]
    end
    P1 --> OK1["date-disjoint splits"]
    P2 --> OK2["honest label semantics"]
    P3 --> OK3["trustworthy metrics"]
```

If any of these guards fire, they **fail loudly** rather than produce a plausible-looking
number. This is deliberate: a wrong-but-plausible number is worse than an error.

### 3.3 Evaluation semantics

Metrics are computed only over **valid** pixels (inside the scene, finite values, and —
under the smoke-only opt-in — mask pixels that are not nodata). A tile containing only
invalid pixels contributes nothing. The reported scope in `results.json` is explicit:

> `uniform sampled non-overlapping validation tiles; not full-scene metrics`

Full-scene mosaicking exists in the plan (Phase 2) but is **not implemented yet** — do not
quote the smoke numbers as scene-level performance.

## 4. What the smoke runs showed (and what they did NOT)

Two runs (`runs/smoke_verified_a`, `runs/smoke_verified_b`):

- 2 epochs, 4–16 tiles per scene, 30k-parameter U-Net, CPU, seed 42
- histories and model weights **identical across runs** (determinism verified)
- validation IoU ≈ 0.001–0.009 → the model learned essentially nothing useful
- the **all-background reference** on the same tiles: accuracy 0.984, IoU 0 —
  which is why accuracy alone is never reported

```mermaid
quadrantChart
    title How to read any number this repo produces
    x-axis "Not reproducible" --> "Reproducible"
    y-axis "Not leakage-safe" --> "Leakage-safe"
    "Baseline papers (patch-random splits)": [0.35, 0.3]
    "Smoke runs (this repo)": [0.9, 0.7]
    "Target: Phase 2 OSD baseline": [0.95, 0.95]
    "Publication claim (Phase 3+)": [0.95, 0.95]
```

**Interpretation:** the smoke runs sit in the top-right for *pipeline trust*, but near the
bottom for *evidence value*. They prove the machinery works; they prove nothing about
detection quality. The 21-scene dataset, even fully used, cannot support a publication
(single region, no lookalike labels, ~1.5 years of acquisitions, unverified background
semantics).

## 5. Getting started

```bash
# 1. environment (Python 3.11 via uv; deps are locked in uv.lock)
uv sync --python /opt/homebrew/bin/python3.11

# 2. quality gates (must all pass before any commit)
uv run ruff check .
uv run mypy .
uv run pytest -q            # 23 tests, ~1 s

# 3. re-audit the dataset (regenerates data/audit.json; delete first if re-running)
uv run python audit_dataset.py --data data/raw/zenodo-4672426 --output data/audit.json

# 4. smoke training (requires the explicit background assumption)
uv run python train.py --output runs/my_smoke --epochs 2 \
    --patches-per-scene 16 --batch-size 4 --assume-zero-background
```

Where to get the raw data: download `Radar_data.rar` from
[Zenodo record 4672426](https://zenodo.org/records/4672426) (md5
`cff59307844603e86d2b1c641d1b5a37`) and extract to `data/raw/zenodo-4672426/`.
`train.py` re-verifies every file against `data/audit.json` before training, so a
corrupted or partial dataset fails immediately.

## 6. Team workflow rules

1. **Never** treat mask zeros as background in any committed run without the opt-in flag
   and a written note; the semantics question is still open (see `RESEARCH.md` §4).
2. **Never** touch the test-date scenes (`20181231`) outside a predeclared final run —
   `train.py` already refuses to open them; keep it that way.
3. Every result must be traceable to a `runs/<name>/config.json`; if a number cannot be
   tied to a config + hashes, it does not exist.
4. Commits: one logical change each, message explains *why*, not just *what*.
5. Before pushing: ruff + mypy + pytest, all green.

## 7. Where the research is going

```mermaid
timeline
    title Phases (details and exit criteria in PLAN.md)
    Phase 0 : You obtain OSD access (supervisor email to M4D/MKLab) : venue decision (TGRS vs GRSL)
    Phase 1 : OSD re-audit + event-disjoint split manifest : written label-semantics policy
    Phase 2 : Reproducible per-class baseline on OSD (oil vs lookalike) : scene-bootstrap CIs
    Phase 3 : Predeclared calibration + defer-for-review experiment : risk-coverage vs plain thresholding
    Phase 4 : External-region validation (conditional on Phase 3)
    Phase 5 : Manuscript (TGRS <=10 pp or GRSL <=3 pp, verified no-fee routes)
```

Current position: **end of Phase 2 prerequisites; blocked on Phase 0** (dataset access,
which requires a supervisor's institutional email — template in `RESEARCH.md` §4/§6).
The provisional research question, protocol, and predeclared failure conditions are all
written down in `PLAN.md` before any experiment runs, which is exactly what reviewers
will ask for.

## 8. Known limitations (do not rediscover these the hard way)

- `runs/smoke_verified_*` numbers are **not** performance claims (sampled tiles, tiny
  model, 2 epochs, unverified background assumption).
- Date-disjoint ≠ event-disjoint; the same spill event can appear on multiple dates.
  True event grouping needs the OSD metadata (Phase 1).
- `data/audit.json` records the dataset as 21 image/mask pairs; the Zenodo description
  advertises 23. We train only on what was verified, and say so.
- All research-direction statements in `RESEARCH.md` are explicitly *provisional* until
  the two inaccessible full texts (ICKECS 2026; DeepSegFusion) are checked.
