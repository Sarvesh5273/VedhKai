# Phased Research Plan — SAR Oil-Spill Detection

Principle: one bounded, verifiable milestone at a time; every claim is gated on evidence;
nothing is claimed as novel or publishable until its experiment exists and passes review.

## Current status (done and verified)

- Dataset audited: Zenodo 4672426, CC-BY-4.0, checksummed, 21 pairs (advertised 23),
  nodata=0 background semantics outstanding, supplied split leaks 3 dates (data/audit.json).
- Date-disjoint split logic with regression tests (tests/test_pipeline.py, 23 tests).
- Tiny U-Net smoke run executed twice, byte-identical results, checksums verified
  (runs/smoke_verified_a, runs/smoke_verified_b). Results are pipeline proof, NOT science.
- Verified publication routes: TGRS ≤10 pages traditional (no fee), GRSL ≤3 pages (no fee).

## Phase 0 — User decisions (blocked on user)

1. Confirm willingness to email the M4D/MKLab team (template at
   https://mklab.iti.gr/files/Email_Template.pdf) requesting OSD access via a supervisor.
2. Confirm target: TGRS (10 pages) or GRSL (3 pages) as primary venue.
3. Confirm no lookalike labels will be fabricated from unlabeled data.

## Phase 1 — Data foundation (1–2 weeks part-time)

1. Secure OSD access; request per-image Sentinel-1 product IDs, acquisition times,
   event IDs, crop/zoom relationships, and permission to publish derived manifests.
2. Re-audit every delivered image: dtype, nodata, georeferencing, label values,
   checksum; extend audit_dataset.py to OSD once delivered.
3. Build event-disjoint split manifest from the requested metadata BEFORE cropping.
   If event metadata is refused, treat all patches from one scene as one group and say so.
4. Decide background-semantics policy in writing (what an unlabeled pixel means).

Exit criteria: audit.json for OSD with event groups; written split manifest; zero
unlabeled pixels treated as confirmed negatives without an explicit documented assumption.

## Phase 2 — Reproducible baseline on OSD (2–4 weeks)

1. Extend train.py: fixed seed, per-class metrics (oil, lookalike, sea), scene-level
   aggregation; two backbones (existing UNet + one pretrained encoder) under identical
   preprocessing; CPU/MPS-safe; single 465 MB–scale dataset must run overnight on M4.
2. Metrics: oil IoU, lookalike IoU, oil precision/recall, false positives per scene;
   overall accuracy reported only as context. No accuracy-only claims.
3. Bootstrap confidence intervals at scene level (1,000 resamples, fixed seed).
4. Freeze the baseline: no architecture changes after the first frozen run; improvements
   get their own numbered runs.

Exit criteria: baseline results reproduce byte-identically across two runs on the same
machine; per-class numbers match hand-checked spot computations on 3 scenes.

## Phase 3 — The testable question (3–6 weeks)

Predeclared hypothesis: on geographically held-out scenes, a calibration + selective-
prediction layer changes the false-alarm/recall trade-off at matched review workload,
compared with (a) raw confidence thresholding and (b) plain temperature scaling.

1. Fit post-hoc calibrators on a calibration split disjoint from test: temperature
   scaling, and one lookalike-aware feature-based calibrator (features: oil score,
   oil-vs-lookalike margin, tile texture stats — all computable at inference).
2. Report: ECE/NLL/Brier per class and per region; risk–coverage curves; AURC;
   false alarms at fixed coverage; recall at fixed false-alarm budget.
3. Failure conditions (predeclared): if temperature scaling alone matches the
   lookalike-aware calibrator at all coverages, or if gains come from hiding misses,
   report the negative result honestly and change direction.

## Phase 4 — External validation (conditional on Phase 1–3 success)

1. Peru data if released with a DOI, or a self-annotated region (e.g., Sentinel-1 over
   one documented spill) with a documented annotation protocol.
2. Report per-region metrics and calibration transfer separately; no pooled-metric claims.

## Phase 5 — Manuscript

1. Structure: verified problem → verified gap → predeclared protocol → results with
   intervals → limitations. No "novel framework" language without evidence.
2. Run the reproducibility checklist: code hashes, run configs, seeds, environment
   (already emitted by train.py) referenced in the paper's reproducibility section.
3. Venue decision: TGRS if the calibration/selection study is substantial; GRSL if it is
   one compact verified advance. Do not promise acceptance in either.

## Standing constraints

- Never treat nodata as negative without written justification.
- Never claim event-disjoint unless the event manifest proves it.
- Any run that cannot reproduce byte-identically is not evidence.
- No git commits, no external sharing of OSD-derived data (license forbids redistribution).
