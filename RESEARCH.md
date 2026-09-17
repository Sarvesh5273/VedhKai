# Research Assessment — SAR Oil-Spill Detection

Date: 2026-09-17. All claims below were verified against retrieved sources in this session;
items I could not verify are labeled explicitly. No acceptance, novelty, or performance
claims are made.

## 1. Verified prior work (retrieved full text or abstract)

| Work | Status | Key verified facts | URL |
|---|---|---|---|
| DAKTer (Moon et al.) | arXiv v2 2025-03-18; journal version IEEE TCSVT 36(9) 2026 | Diffusion augmentation + distillation; OSD 1,002 train/110 test; SegFormer oil IoU 48.92→56.47 | https://arxiv.org/abs/2412.08116 |
| MORP–Synth (Juarez et al.) | arXiv v1 2025-12-02 | Mediterranean→Peru transfer; five-class labels incl. lookalike; reported internal inconsistencies (patch counts 2,112 vs 2,013; event overlap across splits in Table 8) | https://arxiv.org/abs/2512.02290 |
| OSCD/TAHI (Lai et al.) | arXiv v1 2026-01-05 | Change detection with synthetic pre-spill reference; oil IoU 82.94 on synthetic pairs; real temporal pairs untested | https://arxiv.org/abs/2601.02139 |
| DeepSegFusion (Yata et al.) | arXiv v1 2026-01-17 | Abstract only; IoU 0.5685, AUC 0.9330; full text not retrievable this session | https://arxiv.org/abs/2601.12015 |
| Cross-sea framework (Yan et al.) | Frontiers in Env. Science, 2026-07-31 | Cross-region eval on 27 Chinese scenes; 0.80 confidence filtering; scene F1 0.878; no calibration or abstention analysis | https://www.frontiersin.org/journals/environmental-science/articles/10.3389/fenvs.2026.1909612/full |
| Uncertainty-aware ensemble (Jithendra et al.) | ICKECS 2026 proceedings | Entropy-weighted ensemble + distillation, binary classification, F1 0.9525; abstract only; full text not obtained | https://doi.org/10.1109/ickecs70176.2026.11528089 |
| TransOilSeg (Chai et al.) | IEEE TGRS 2025 | Transfer learning addressing lookalike confusion; abstract only | https://doi.org/10.1109/tgrs.2025.3542810 |

## 2. What is already established (do not claim as novel)

- Lookalike discrimination, cross-region transfer, synthetic augmentation,
  uncertainty-weighted ensembles, and confidence thresholding all have direct prior work.
- "YOLO/GIS/dashboard for oil spills" is an engineering project, not a research contribution.

## 3. Provisional gap (NOT yet verified as unoccupied)

Whether lookalike-aware probability calibration and explicit selective prediction
("defer for review" with measured risk–coverage at matched review workload) improve
decisions on geographically held-out scenes compared with plain confidence filtering.
No full text inspected this session demonstrates per-prediction calibration +
abstention for SAR oil spills. This remains unproven until (a) full texts of the two
uncertainty-adjacent papers are checked and (b) experiments show ordinary thresholding
does not already solve it.

## 4. Dataset status

| Dataset | Status | Key facts |
|---|---|---|
| Zenodo 4672426 (audited locally) | Downloaded, checksum-verified, fully audited | CC-BY-4.0; 21 image/mask pairs (advertised 23); float32 dB; EPSG:32616; masks label only spill=1, everything else nodata=0 (background semantics unverified by creator); supplied split shares 3 dates across train/test |
| OSD / Krestenitis (M4D) | Access-controlled, NOT downloaded | 1,112 Sentinel-1 tiles, 5 classes incl. lookalike; institutional-email request required; terms forbid commercial use and redistribution; per-image event metadata must be requested | 
| Peru (MORP–Synth) | Code public; masks "cannot be will be uploaded" (paper's own words); no DOI yet | Event overlap across splits documented in paper Table 8 |

## 5. Verified publication cost facts (as of 2026-09-17)

- IEEE TGRS traditional route: no OA fee; mandatory overlength from page 11 ($230/page;
  $200 GRSS member); optional OA $2,800. Zero-cost if ≤10 printed pages, traditional route.
  https://www.grss-ieee.org/publications/author-resources/tgrs-information-for-authors/
- IEEE GRSL: no charge pages 1–3; pages 4–5 $230/page non-GRSS, $0 for qualifying GRSS-member
  corresponding author (submissions after 2025-06-01); max 5 pages.
  https://www.grss-ieee.org/publications/geoscience-and-remote-sensing-letters/
- IEEE conferences require paid registration per accepted paper (IGARSS 2026: $450–1,150).
  https://2026.ieeeigarss.org/registration.php

## 6. Honest feasibility statement

With only the audited 21-scene dataset, a publishable claim is not achievable:
single region, ~1.5 years, no lookalike labels, unverified background semantics,
no external test region. A publishable study requires OSD access (via supervisor,
mikrestenitis@iti.gr per M4D instructions), event-disjoint splits, and ideally one
external region. The code in this repo is the reproducible foundation for that study,
not the study itself.

## 7. Limits of this assessment

- Semantic Scholar rate-limited; some Crossref/publisher pages blocked; DeepSegFusion and
  the ICKECS paper were abstract-only. Absence of prior work on calibration+abstention is
  "not found", not "does not exist".
- The zero-nodata background semantics question is outstanding and can only be closed by
  the dataset creator or independent annotation.
