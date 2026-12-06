import type { SceneRecord } from "../types";

/**
 * Exact scene audit snapshot extracted from `data/audit.json`
 * (Zenodo 4672426, DOI: 10.5281/zenodo.4672426, CC-BY-4.0).
 * Conservative date-disjoint split matches `train.py` lines 159-160:
 *   val_groups = ["20190908", "20200822"]
 *   test_groups = ["20181231"]
 */
export const DATASET_METADATA = {
  name: "Oil Spill Segmentation (Zenodo 4672426)",
  creator: "William Alberto Ramirez",
  doi: "10.5281/zenodo.4672426",
  license: "CC-BY-4.0",
  sensor: "Sentinel-1 VV SAR (float32 dB)",
  crs: "EPSG:32616 (10 m resolution)",
  advertisedScenes: 23,
  observedScenes: 21,
  missingOrCorrupted: 2,
  sharedDatesInSuppliedSplit: ["20181219", "20200224", "20200319"],
  normalizationDefault: {
    offset: -31.0,
    scale: 12.0,
    description: "Train-split 1st–99th percentile scaling (p1 = -31.0 dB, p99 = -19.0 dB)",
  },
  maskSemanticsNote:
    "Mask nodata = 0.0; only 1.0 (oil) is positively labeled. Background semantics are unverified by creator and require explicit --assume-zero-background opt-in.",
};

function assignVedhkaiSplit(dateGroup: string): "train" | "val" | "test" {
  if (dateGroup === "20190908" || dateGroup === "20200822") return "val";
  if (dateGroup === "20181231") return "test";
  return "train";
}

function makeScene(
  scene_id: string,
  date_group: string,
  supplied_split: "train" | "test",
  shape: [number, number],
  oil_pixels: number,
  p1_db: number,
  p50_db: number,
  p99_db: number,
  origin_utm: [number, number],
  image_sha256_prefix: string,
): SceneRecord {
  const total_pixels = shape[0] * shape[1];
  return {
    scene_id,
    date_group,
    supplied_split,
    vedhkai_split: assignVedhkaiSplit(date_group),
    shape,
    oil_pixels,
    total_pixels,
    oil_pct: Number(((oil_pixels / total_pixels) * 100).toFixed(2)),
    p1_db: Number(p1_db.toFixed(2)),
    p50_db: Number(p50_db.toFixed(2)),
    p99_db: Number(p99_db.toFixed(2)),
    crs: "EPSG:32616",
    origin_utm,
    resolution_m: 10,
    georeferencing_matches: true,
    image_sha256_prefix,
  };
}

export const AUDIT_SCENES: SceneRecord[] = [
  makeScene("2018_08_21_", "20180821", "train", [4572, 5701], 518479, -32.33, -24.91, -20.54, [304351.7, 3235153.5], "5e2fc58e"),
  makeScene("2018_09_14_", "20180914", "train", [3216, 3602], 501300, -32.93, -27.56, -23.21, [303167.3, 3230871.5], "82f62276"),
  makeScene("2018_12_07", "20181207", "train", [2259, 4424], 163126, -25.25, -19.25, -15.28, [277954.2, 3213027.7], "f6f34c75"),
  makeScene("2018_12_07_b", "20181207", "train", [2058, 4922], 29110, -18.06, -14.99, -12.02, [128944.2, 3138117.7], "8da35384"),
  makeScene("2018_12_19", "20181219", "train", [2421, 5164], 205958, -26.73, -19.69, -8.31, [205731.6, 3264118.9], "32c44be0"),
  makeScene("2018_12_19_b", "20181219", "train", [2165, 4640], 86142, -20.31, -16.61, -13.89, [197661.6, 3216508.9], "d6f99be4"),
  makeScene("2018_12_31_b", "20181231", "train", [2965, 5564], 601327, -30.39, -22.40, -8.74, [264101.8, 3213994.6], "9502bec6"),
  makeScene("20190816", "20190816", "train", [1942, 3470], 72209, -26.04, -23.03, -18.72, [301998.8, 3214835.1], "03a281f6"),
  makeScene("20190908", "20190908", "train", [1891, 3283], 59628, -31.12, -25.90, -23.06, [835862.3, 2723662.7], "f0bb5abd"),
  makeScene("20200224", "20200224", "train", [4195, 3108], 171827, -32.83, -22.98, -18.16, [287182.7, 3204698.0], "605b35d5"),
  makeScene("20200307", "20200307", "train", [1994, 3263], 41095, -25.97, -22.72, -20.20, [288055.9, 3207279.0], "96d7d0a6"),
  makeScene("20200319", "20200319", "train", [1476, 2072], 13889, -26.16, -22.58, -19.54, [281662.0, 3282632.7], "79643d48"),
  makeScene("20200331", "20200331", "train", [2007, 3690], 22074, -26.78, -22.08, -7.58, [286987.7, 3220092.0], "2b2f1e16"),
  makeScene("20200822", "20200822", "train", [1839, 2978], 15848, -25.18, -22.27, -19.28, [293222.2, 3218980.3], "0cbadac5"),
  makeScene("2018_09_26", "20180926", "test", [2555, 5083], 425005, -30.72, -22.04, -11.80, [263759.3, 3210617.5], "eb382bb4"),
  makeScene("2018_12_19_d", "20181219", "test", [1116, 2340], 59487, -30.80, -23.41, -3.61, [282071.6, 3247408.9], "53d1565f"),
  makeScene("2018_12_19_e", "20181219", "test", [2380, 3772], 41400, -26.55, -21.87, -19.33, [320181.6, 3239908.9], "f79d5ce3"),
  makeScene("2018_12_19_f_", "20181219", "test", [2554, 3250], 596199, -32.82, -21.72, -17.99, [298131.6, 3225518.9], "9eea992e"),
  makeScene("20191015", "20191015", "test", [1683, 5050], 441360, -30.15, -23.90, -20.44, [264486.6, 3203959.7], "ab702ce7"),
  makeScene("20200224_b", "20200224", "test", [1709, 2590], 44911, -18.25, -15.38, -12.95, [198362.7, 3195108.0], "4b75aeff"),
  makeScene("20200319b", "20200319", "test", [1528, 2641], 38732, -23.56, -20.58, -16.85, [289172.0, 3215562.7], "5503f0ee"),
];

/**
 * Documented holdout evaluation from README.md (Section 8 & 9).
 * Reported transparently as a verified repo benchmark.
 */
export const DOCUMENTED_HOLDOUT = {
  sceneId: "2018_12_31_b",
  seed: 42,
  tilesEvaluated: 96,
  patchSize: 128,
  baseChannels: 8,
  epochs: 8,
  scope: "Uniform sampled non-overlapping test tiles (96 tiles); --assume-zero-background",
  model: {
    iou: 0.354,
    precision: 0.365,
    recall: 0.925,
    f1: 0.523,
    accuracy: 0.869,
  },
  allBackgroundBaseline: {
    iou: 0.0,
    precision: null as number | null,
    recall: 0.0,
    f1: 0.0,
    accuracy: 0.996,
  },
};

export const RECENT_ACTIVITY = [
  {
    id: "act-1",
    status: "verified" as const,
    title: "Holdout evaluation logged on scene 2018_12_31_b",
    detail: "96 tiles (128×128), IoU 0.354, Recall 0.925, Precision 0.365 vs 0.000 all-background IoU.",
    source: "README.md · eval_holdout.py",
  },
  {
    id: "act-2",
    status: "verified" as const,
    title: "Byte-identical training verified (smoke_verified_a / b)",
    detail: "Two independent seeded CPU runs produced identical weights and loss histories.",
    source: "PLAN.md · tests/test_pipeline.py",
  },
  {
    id: "act-3",
    status: "verified" as const,
    title: "23 regression tests passing",
    detail: "Covers patch alignment, zero-nodata guard, masked confusion counts, and date-disjoint splits.",
    source: "tests/test_pipeline.py",
  },
  {
    id: "act-4",
    status: "verified" as const,
    title: "21-scene Zenodo 4672426 dataset audited",
    detail: "SHA-256 checksums stored in data/audit.json; flagged 3 leaked dates in original supplied split.",
    source: "audit_dataset.py · data/audit.json",
  },
  {
    id: "act-5",
    status: "blocked" as const,
    title: "Phase 1 blocked on OSD / Krestenitis 5-class dataset access",
    detail: "Requires supervisor institutional request to M4D/MKLab (mikrestenitis@iti.gr) for lookalike classes.",
    source: "PLAN.md · RESEARCH.md",
  },
];

export const UNET_ARCHITECTURE = [
  { stage: "Encoder 1", channels: "1 → 8", resolution: "128 × 128", op: "2× (Conv3×3 + BN + ReLU)" },
  { stage: "Encoder 2", channels: "8 → 16", resolution: "64 × 64", op: "MaxPool 2×2 + ConvBlock" },
  { stage: "Encoder 3", channels: "16 → 32", resolution: "32 × 32", op: "MaxPool 2×2 + ConvBlock" },
  { stage: "Bottleneck", channels: "32 → 64", resolution: "16 × 16", op: "MaxPool 2×2 + ConvBlock" },
  { stage: "Decoder 3→1", channels: "64 → 8", resolution: "32→128", op: "ConvTranspose2d + Skip Concat" },
  { stage: "Head", channels: "8 → 1", resolution: "128 × 128", op: "1×1 Conv Logits → Sigmoid ≥ 0.5" },
];

export const RESEARCH_ROADMAP = [
  {
    phase: "Phase 0–1",
    title: "Audit & OSD Access",
    status: "in_progress" as const,
    summary: "Zenodo 4672426 audited (21 scenes). Awaiting OSD 5-class dataset access (oil, lookalike, sea).",
  },
  {
    phase: "Phase 2",
    title: "Multi-Class Baseline",
    status: "planned" as const,
    summary: "Extend train.py to 5-class OSD metrics, pretrained encoder comparison, and 1,000-resample bootstrap CIs.",
  },
  {
    phase: "Phase 3",
    title: "Calibration & Defer-for-Review",
    status: "planned" as const,
    summary: "Lookalike-aware probability calibration, selective prediction, risk–coverage curves, and AURC evaluation.",
  },
  {
    phase: "Phase 4–5",
    title: "GIS Export & External Validation",
    status: "planned" as const,
    summary: "Georeferenced spill boundaries, affected area computation, cross-region validation, and manuscript.",
  },
];
