export type PageId =
  | "dashboard"
  | "upload"
  | "results"
  | "performance"
  | "gis"
  | "review";

export type DetectionMode = "geotiff" | "osd";

export interface SceneRecord {
  scene_id: string;
  date_group: string;
  supplied_split: "train" | "test";
  vedhkai_split: "train" | "val" | "test";
  shape: [number, number];
  oil_pixels: number;
  total_pixels: number;
  oil_pct: number;
  p1_db: number;
  p50_db: number;
  p99_db: number;
  crs: string;
  origin_utm: [number, number];
  resolution_m: number;
  georeferencing_matches: boolean;
  image_sha256_prefix: string;
}

export interface ValidationCheck {
  label: string;
  passed: boolean;
  detail: string;
  severity: "pass" | "warn" | "fail";
}

export interface GeoJsonFeature<P = Record<string, unknown>> {
  type: "Feature";
  id?: string;
  properties: P;
  geometry: {
    type: "Polygon";
    coordinates: number[][][];
  };
}

export interface GeoJsonFeatureCollection<P = Record<string, unknown>> {
  type: "FeatureCollection";
  properties?: Record<string, unknown>;
  features: Array<GeoJsonFeature<P>>;
}

export interface SpillFeatureProperties {
  polygon_id: number;
  label: string;
  pixel_count: number;
  area_m2: number;
  area_km2: number;
  centroid_wgs84: [number, number];
}

export interface SceneFootprintProperties {
  scene_name: string;
  crs: string;
  width: number;
  height: number;
  pixel_resolution_m: [number, number];
}

export interface GeoSpatialMetadata {
  crs: string;
  transform: [number, number, number, number, number, number];
  width: number;
  height: number;
  pixelResolutionM: [number, number];
  pixelAreaM2: number;
  boundsNative: [number, number, number, number];
  boundsWgs84: [number, number, number, number];
  centerWgs84: [number, number];
  cornersWgs84: Array<[number, number]>;
}

export interface GisPayload {
  georeferenced: boolean;
  error?: string;
  metadata?: GeoSpatialMetadata;
  sceneFootprint?: GeoJsonFeatureCollection<SceneFootprintProperties>;
  spillGeoJson?: GeoJsonFeatureCollection<SpillFeatureProperties> | null;
  affectedAreaKm2?: number | null;
  polygonCount: number;
}

export interface ParsedGeoTiff {
  fileName: string;
  fileSizeBytes: number;
  width: number;
  height: number;
  bands: number;
  dtype: string;
  bitsPerSample: number;
  sampleFormat: number;
  crs: string | null;
  pixelScale: [number, number] | null;
  tiepoint: [number, number] | null;
  affineTransform: [number, number, number, number, number, number] | null;
  geoMetadata: GeoSpatialMetadata | null;
  geoError: string | null;
  nodata: number | null;
  p1Db: number;
  p50Db: number;
  p99Db: number;
  minDb: number;
  maxDb: number;
  finiteCount: number;
  totalPixels: number;
  normalizedPreviewWidth: number;
  normalizedPreviewHeight: number;
  previewDb: Float32Array;
  previewNormalized: Float32Array;
  previewValid: Uint8Array;
  patchGrid: {
    rows: number[];
    cols: number[];
    totalTiles: number;
  };
  validationChecks: ValidationCheck[];
  isValidForPipeline: boolean;
  fileObject: File;
}

export interface GroundTruthMask {
  fileName: string;
  width: number;
  height: number;
  nodata: number | null;
  uniqueValues: number[];
  oilPixels: number;
  totalPixels: number;
  assumeZeroBackground: boolean;
  previewMask: Uint8Array;
  fileObject: File;
}

export interface ParsedOsdImage {
  fileName: string;
  fileSizeBytes: number;
  width: number;
  height: number;
  previewWidth: number;
  previewHeight: number;
  channelsIdentical: boolean;
  meanUnit: number;
  previewUrl: string;
  fileObject: File;
}

export interface OsdGroundTruthMask {
  fileName: string;
  width: number;
  height: number;
  fileObject: File;
}

export interface OsdClassStat {
  class_id: number;
  name: string;
  pixels: number;
  pct: number;
  mean_confidence: number | null;
}

export type ReviewDecisionStatus = "AUTO_OIL_ALERT" | "DEFER_HUMAN_REVIEW" | "NO_OIL_ALERT";

export interface OsdReviewDecision {
  sample_id: string;
  review_status: ReviewDecisionStatus;
  defer_to_human: boolean;
  reasons: string[];
  predicted_oil_pixels: number;
  uncertain_oil_pixels: number;
  oil_uncertain_fraction: number;
  mean_oil_confidence: number;
  mean_oil_margin: number;
  mean_oil_entropy: number;
  overall_uncertain_fraction: number;
}

export interface OsdGroundTruthMetrics {
  mean_iou: number;
  mean_f1: number;
  pixel_accuracy: number;
  total_pixels: number;
  confusion_matrix: number[][];
  per_class: Record<
    string,
    {
      name: string;
      tp: number;
      fp: number;
      fn: number;
      support: number;
      iou: number;
      precision: number;
      recall: number;
      f1: number;
    }
  >;
}

export interface OsdInferenceResult {
  status: "completed" | "error";
  message: string;
  checkpointName?: string;
  temperature?: number;
  width?: number;
  height?: number;
  totalPixels?: number;
  meanConfidence?: number;
  meanEntropy?: number;
  classBreakdown?: OsdClassStat[];
  reviewDecision?: OsdReviewDecision;
  groundTruthMetrics?: OsdGroundTruthMetrics | null;
  previewWidth?: number;
  previewHeight?: number;
  previewClasses?: Uint8Array;
  previewConfidence?: Float32Array;
  previewEntropy?: Float32Array;
  previewUncertainOil?: Uint8Array;
}

export interface ConfusionCounts {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}

export interface EvaluationMetrics {
  iou: number;
  precision: number;
  recall: number;
  f1: number;
  accuracy: number;
}

export interface InferenceResult {
  status: "completed" | "no_checkpoint";
  message: string;
  checkpointName?: string;
  threshold: number;
  normalizationOffset: number;
  normalizationScale: number;
  patchSize: number;
  tilesProcessed: number;
  predictedOilPixels?: number;
  validPixels?: number;
  predictedOilPct?: number;
  meanConfidence?: number;
  previewProbabilities?: Float32Array;
  previewWidth?: number;
  previewHeight?: number;
  gis?: GisPayload;
  groundTruthMetrics?: EvaluationMetrics;
  confusionCounts?: ConfusionCounts;
}

export interface BackendStatus {
  connected: boolean;
  checkpointAvailable: boolean;
  checkpoints: string[];
  activeCheckpoint: string | null;
  osdCheckpointAvailable?: boolean;
  osdCheckpoints?: string[];
  activeOsdCheckpoint?: string | null;
  osdCalibrationTemp?: number | null;
  torchAvailable: boolean;
  rasterioAvailable: boolean;
  pillowAvailable?: boolean;
  error?: string;
}

export interface OsdPipelineSummary {
  available: boolean;
  run_name?: string;
  temperature?: number;
  available_test_samples?: string[];
  calibration?: {
    temperature_scaling?: { temperature: number; val_nll_before: number; val_nll_after: number };
    review_policy?: Record<string, number>;
    validation_calibration?: {
      before: Record<string, number>;
      after: Record<string, number>;
    };
    test_calibration?: {
      before: Record<string, number>;
      after: Record<string, number>;
    };
    test_risk_coverage?: {
      aurc: number;
      points: Array<{ coverage: number; accuracy: number; risk: number; confidence_cutoff: number }>;
    };
    test_triage_summary?: {
      total_test_scenes: number;
      counts: Record<ReviewDecisionStatus, number>;
      deferred_false_alarm_scenes_without_gt_oil: number;
      deferred_scenes_with_gt_oil: number;
      auto_alert_scenes_with_gt_oil: number;
      auto_alert_false_alarm_scenes_without_gt_oil: number;
      no_alert_missed_gt_oil_scenes: number;
    };
    scene_decisions?: Array<
      OsdReviewDecision & { gt_oil_pixels: number; gt_lookalike_pixels: number; has_gt_oil: boolean }
    >;
  } | null;
  test_results?: {
    test_samples_evaluated: number;
    metrics: OsdGroundTruthMetrics;
    confusion_matrix: number[][];
  } | null;
}
