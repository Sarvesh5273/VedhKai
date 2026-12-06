import { fromArrayBuffer } from "geotiff";
import type {
  ConfusionCounts,
  EvaluationMetrics,
  GeoSpatialMetadata,
  GroundTruthMask,
  ParsedGeoTiff,
  ValidationCheck,
} from "../types";
import { buildGeoMetadata, extractAffineFromTiffTags } from "./gisGeometry";

const MAX_PREVIEW_DIM = 640;

/**
 * Mirrors `patch_starts()` from `src/data.py`.
 */
export function patchStarts(size: number, patchSize: number, stride: number): number[] {
  if (Math.min(size, patchSize, stride) <= 0 || stride > patchSize) {
    throw new Error("Require positive dimensions and stride <= patch size");
  }
  if (stride === patchSize) {
    const out: number[] = [];
    for (let i = 0; i < size; i += stride) out.push(i);
    return out;
  }
  const set = new Set<number>();
  for (let start = 0; start < size; start += stride) {
    set.add(Math.min(start, Math.max(0, size - patchSize)));
  }
  return Array.from(set).sort((a, b) => a - b);
}

/**
 * Mirrors `normalize()` from `src/data.py`:
 * scaled = (array - offset) / scale; clip(scaled, 0.0, 1.0)
 */
export function normalizeValue(val: number, offset: number, scale: number): number {
  const scaled = (val - offset) / scale;
  if (!Number.isFinite(scaled)) return 0;
  return Math.min(1, Math.max(0, scaled));
}

function sampleFormatLabel(sampleFormat: number, bitsPerSample: number): string {
  if (sampleFormat === 3 && bitsPerSample === 32) return "float32";
  if (sampleFormat === 3 && bitsPerSample === 64) return "float64";
  if (sampleFormat === 2) return `int${bitsPerSample}`;
  if (sampleFormat === 1) return `uint${bitsPerSample}`;
  return `fmt${sampleFormat}-${bitsPerSample}bit`;
}

function percentileSorted(sorted: Float32Array, p: number): number {
  if (sorted.length === 0) return 0;
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  const frac = idx - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

export function isGeoTiffFileName(name: string): boolean {
  const lower = name.toLowerCase();
  return lower.endsWith(".tif") || lower.endsWith(".tiff");
}

export async function parseSarGeoTiff(
  file: File,
  normOffset = -31.0,
  normScale = 12.0,
): Promise<ParsedGeoTiff> {
  if (!isGeoTiffFileName(file.name)) {
    throw new Error(
      `Unsupported file "${file.name}". VedhKai requires calibrated Sentinel-1 GeoTIFF (.tif / .tiff) rasters, not ordinary RGB images.`,
    );
  }

  const buffer = await file.arrayBuffer();
  const bytes = new Uint8Array(buffer.slice(0, 4));
  const isLittleEndianTiff = bytes[0] === 0x49 && bytes[1] === 0x49 && (bytes[2] === 42 || bytes[2] === 43);
  const isBigEndianTiff = bytes[0] === 0x4d && bytes[1] === 0x4d && (bytes[3] === 42 || bytes[3] === 43);

  if (!isLittleEndianTiff && !isBigEndianTiff) {
    throw new Error(
      `Invalid TIFF header in "${file.name}". Expected GeoTIFF magic bytes (II* or MM*).`,
    );
  }

  const tiff = await fromArrayBuffer(buffer);
  const image = await tiff.getImage();

  const width = image.getWidth();
  const height = image.getHeight();
  const bands = image.getSamplesPerPixel();
  const fileDir = image.getFileDirectory();
  const firstScalar = (raw: unknown, fallback: number): number => {
    if (typeof raw === "number") return raw;
    if (Array.isArray(raw) && raw.length > 0) return Number(raw[0]);
    if (ArrayBuffer.isView(raw) && "length" in raw && (raw as Uint16Array).length > 0) {
      return Number((raw as Uint16Array)[0]);
    }
    return fallback;
  };
  const bitsPerSample = firstScalar(fileDir.BitsPerSample, 32);
  const sampleFormat = firstScalar(fileDir.SampleFormat, 1);
  const dtype = sampleFormatLabel(sampleFormat, bitsPerSample);
  const nodataRaw = image.getGDALNoData();
  const nodata = nodataRaw !== null && Number.isFinite(nodataRaw) ? nodataRaw : null;

  const geoKeys = image.getGeoKeys() as Record<string, unknown> | null;
  let crs: string | null = null;
  if (geoKeys) {
    const epsg = geoKeys.ProjectedCSTypeGeoKey ?? geoKeys.GeographicTypeGeoKey;
    if (typeof epsg === "number") {
      crs = `EPSG:${epsg}`;
    }
  }

  const scaleArr = fileDir.ModelPixelScale as ArrayLike<number> | undefined;
  const tieArr = fileDir.ModelTiepoint as ArrayLike<number> | undefined;
  const pixelScale: [number, number] | null =
    scaleArr && scaleArr.length >= 2 ? [Number(scaleArr[0]), Number(scaleArr[1])] : null;
  const tiepoint: [number, number] | null =
    tieArr && tieArr.length >= 6 ? [Number(tieArr[3]), Number(tieArr[4])] : null;
  const affineTransform = extractAffineFromTiffTags(fileDir as Record<string, unknown>);
  let geoMetadata: GeoSpatialMetadata | null = null;
  let geoError: string | null = null;
  try {
    geoMetadata = buildGeoMetadata(crs, affineTransform, width, height);
  } catch (err) {
    geoError = err instanceof Error ? err.message : "Invalid GeoTIFF georeferencing metadata.";
  }

  // Compute preview dimensions maintaining aspect ratio
  const aspect = width / height;
  let previewW = width;
  let previewH = height;
  if (width > MAX_PREVIEW_DIM || height > MAX_PREVIEW_DIM) {
    if (width >= height) {
      previewW = MAX_PREVIEW_DIM;
      previewH = Math.max(1, Math.round(MAX_PREVIEW_DIM / aspect));
    } else {
      previewH = MAX_PREVIEW_DIM;
      previewW = Math.max(1, Math.round(MAX_PREVIEW_DIM * aspect));
    }
  }

  const raster = await image.readRasters({
    samples: [0],
    width: previewW,
    height: previewH,
    interleave: false,
  });

  const band0 = raster[0] as Float32Array | Float64Array | Uint16Array | Uint8Array | Int16Array;
  const previewCount = previewW * previewH;
  const previewDb = new Float32Array(previewCount);
  const previewNormalized = new Float32Array(previewCount);
  const previewValid = new Uint8Array(previewCount);

  const finiteSamples: number[] = [];
  let finiteCount = 0;

  for (let i = 0; i < previewCount; i++) {
    const val = Number(band0[i]);
    const isNodata = nodata !== null && val === nodata;
    const isValid = Number.isFinite(val) && !isNodata;
    if (isValid) {
      previewValid[i] = 1;
      previewDb[i] = val;
      previewNormalized[i] = normalizeValue(val, normOffset, normScale);
      finiteSamples.push(val);
      finiteCount++;
    } else {
      previewValid[i] = 0;
      previewDb[i] = normOffset;
      previewNormalized[i] = 0;
    }
  }

  const sorted = new Float32Array(finiteSamples).sort();
  const minDb = sorted.length ? sorted[0] : 0;
  const maxDb = sorted.length ? sorted[sorted.length - 1] : 0;
  const p1Db = percentileSorted(sorted, 1);
  const p50Db = percentileSorted(sorted, 50);
  const p99Db = percentileSorted(sorted, 99);

  const rows = patchStarts(height, 128, 128);
  const cols = patchStarts(width, 128, 128);

  const checks: ValidationCheck[] = [
    {
      label: "GeoTIFF Container & Magic Bytes",
      passed: true,
      severity: "pass",
      detail: `${isLittleEndianTiff ? "Little-endian" : "Big-endian"} TIFF (${width} × ${height} px)`,
    },
    {
      label: "Single-Band SAR VV Check",
      passed: bands === 1,
      severity: bands === 1 ? "pass" : "fail",
      detail:
        bands === 1
          ? "1 raster band detected (matches Sentinel-1 VV single-band input)"
          : `${bands} bands detected; src/data.py expects single-band raster (count == 1)`,
    },
    {
      label: "Sample Data Type",
      passed: dtype === "float32",
      severity: dtype === "float32" ? "pass" : "warn",
      detail:
        dtype === "float32"
          ? "float32 backscatter values"
          : `Detected ${dtype}; Sentinel-1 VV scenes in audit.json use float32 dB`,
    },
    {
      label: "Finite Backscatter Values",
      passed: finiteCount > 0,
      severity: finiteCount > 0 ? "pass" : "fail",
      detail:
        finiteCount > 0
          ? `${finiteCount.toLocaleString()} / ${previewCount.toLocaleString()} preview pixels valid (p1=${p1Db.toFixed(2)} dB, p99=${p99Db.toFixed(2)} dB)`
          : "No finite non-nodata pixels found",
    },
    {
      label: "Georeferencing & CRS",
      passed: geoMetadata !== null,
      severity: geoMetadata ? "pass" : "warn",
      detail: geoMetadata
        ? `${geoMetadata.crs} · ${geoMetadata.pixelResolutionM[0].toFixed(1)}m × ${geoMetadata.pixelResolutionM[1].toFixed(1)}m · center (${geoMetadata.centerWgs84[1].toFixed(3)}°, ${geoMetadata.centerWgs84[0].toFixed(3)}°)`
        : (geoError ?? "GeoKeys/CRS absent in header (GIS map requires CRS + affine transform)"),
    },
  ];

  const isValidForPipeline = bands === 1 && finiteCount > 0;

  return {
    fileName: file.name,
    fileSizeBytes: file.size,
    width,
    height,
    bands,
    dtype,
    bitsPerSample,
    sampleFormat,
    crs,
    pixelScale,
    tiepoint,
    affineTransform,
    geoMetadata,
    geoError,
    nodata,
    p1Db,
    p50Db,
    p99Db,
    minDb,
    maxDb,
    finiteCount,
    totalPixels: width * height,
    normalizedPreviewWidth: previewW,
    normalizedPreviewHeight: previewH,
    previewDb,
    previewNormalized,
    previewValid,
    patchGrid: {
      rows,
      cols,
      totalTiles: rows.length * cols.length,
    },
    validationChecks: checks,
    isValidForPipeline,
    fileObject: file,
  };
}

export async function parseGroundTruthGeoTiff(
  file: File,
  expectedWidth: number,
  expectedHeight: number,
  previewWidth: number,
  previewHeight: number,
  assumeZeroBackground: boolean,
): Promise<GroundTruthMask> {
  if (!isGeoTiffFileName(file.name)) {
    throw new Error("Ground-truth mask must be a GeoTIFF (.tif / .tiff) file.");
  }

  const buffer = await file.arrayBuffer();
  const tiff = await fromArrayBuffer(buffer);
  const image = await tiff.getImage();
  const width = image.getWidth();
  const height = image.getHeight();
  const bands = image.getSamplesPerPixel();

  if (bands !== 1) {
    throw new Error(`Expected single-band mask, found ${bands} bands.`);
  }
  if (width !== expectedWidth || height !== expectedHeight) {
    throw new Error(
      `Shape mismatch: SAR image is ${expectedWidth}×${expectedHeight}, mask is ${width}×${height}.`,
    );
  }

  const nodataRaw = image.getGDALNoData();
  const nodata = nodataRaw !== null && Number.isFinite(nodataRaw) ? nodataRaw : null;

  if (nodata === 0 && !assumeZeroBackground) {
    throw new Error(
      "Mask nodata is 0.0; background semantics require explicit confirmation (--assume-zero-background).",
    );
  }

  const raster = await image.readRasters({
    samples: [0],
    width: previewWidth,
    height: previewHeight,
    interleave: false,
  });
  const band0 = raster[0] as Float32Array | Uint8Array | Int16Array | Float64Array;
  const previewMask = new Uint8Array(previewWidth * previewHeight);
  const uniqueSet = new Set<number>();
  let oilPixels = 0;

  for (let i = 0; i < previewMask.length; i++) {
    const val = Number(band0[i]);
    if (Number.isFinite(val)) {
      uniqueSet.add(val);
      if (val >= 0.5) {
        previewMask[i] = 1;
        oilPixels++;
      }
    }
  }

  const uniqueValues = Array.from(uniqueSet).sort((a, b) => a - b);
  if (!uniqueValues.every((v) => v === 0 || v === 1)) {
    throw new Error(`Unexpected binary label values in mask: [${uniqueValues.join(", ")}]`);
  }

  return {
    fileName: file.name,
    width,
    height,
    nodata,
    uniqueValues,
    oilPixels,
    totalPixels: width * height,
    assumeZeroBackground,
    previewMask,
    fileObject: file,
  };
}

export function computeMaskedMetricsFromArrays(
  predBinary: Uint8Array,
  gtBinary: Uint8Array,
  validMask: Uint8Array,
): { counts: ConfusionCounts; metrics: EvaluationMetrics } {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;

  for (let i = 0; i < validMask.length; i++) {
    if (!validMask[i]) continue;
    const p = predBinary[i] === 1;
    const t = gtBinary[i] === 1;
    if (p && t) tp++;
    else if (p && !t) fp++;
    else if (!p && t) fn++;
    else tn++;
  }

  const iouDenom = tp + fp + fn;
  const precDenom = tp + fp;
  const recDenom = tp + fn;
  const f1Denom = 2 * tp + fp + fn;
  const total = tp + fp + fn + tn;

  return {
    counts: { tp, fp, fn, tn },
    metrics: {
      iou: iouDenom ? tp / iouDenom : 0,
      precision: precDenom ? tp / precDenom : 0,
      recall: recDenom ? tp / recDenom : 0,
      f1: f1Denom ? (2 * tp) / f1Denom : 0,
      accuracy: total ? (tp + tn) / total : 0,
    },
  };
}

/**
 * Generates a small valid single-band float32 uncompressed GeoTIFF (256x256)
 * purely as a synthetic test fixture (no fake spill predictions—just raw Sentinel-1-like
 * dB backscatter values so anyone can test GeoTIFF parsing & validation without downloading 1.7 GB).
 */
export function buildSyntheticTestGeoTiffFile(): File {
  const width = 256;
  const height = 256;
  const pixelBytes = width * height * 4;
  // Standard little-endian classic TIFF with 10 IFD entries + GeoPixelScale + GeoTiepoint
  const headerSize = 8;
  const ifdEntryCount = 11;
  const ifdOffset = headerSize;
  const ifdSize = 2 + ifdEntryCount * 12 + 4;
  const extraDataOffset = ifdOffset + ifdSize;
  // ModelPixelScale (3 doubles = 24 bytes) + ModelTiepoint (6 doubles = 48 bytes)
  const pixelScaleOffset = extraDataOffset;
  const tiepointOffset = pixelScaleOffset + 24;
  const pixelDataOffset = tiepointOffset + 48;
  const totalBytes = pixelDataOffset + pixelBytes;

  const buffer = new ArrayBuffer(totalBytes);
  const view = new DataView(buffer);

  // TIFF Header: "II", 42, IFD offset = 8
  view.setUint8(0, 0x49);
  view.setUint8(1, 0x49);
  view.setUint16(2, 42, true);
  view.setUint32(4, ifdOffset, true);

  let pos = ifdOffset;
  view.setUint16(pos, ifdEntryCount, true);
  pos += 2;

  const writeEntry = (tag: number, type: number, count: number, valueOrOffset: number) => {
    view.setUint16(pos, tag, true);
    view.setUint16(pos + 2, type, true);
    view.setUint32(pos + 4, count, true);
    view.setUint32(pos + 8, valueOrOffset, true);
    pos += 12;
  };

  // Tags must be sorted ascending
  writeEntry(256, 4, 1, width); // ImageWidth
  writeEntry(257, 4, 1, height); // ImageLength
  writeEntry(258, 3, 1, 32); // BitsPerSample
  writeEntry(259, 3, 1, 1); // Compression = None
  writeEntry(262, 3, 1, 1); // PhotometricInterpretation = MinIsBlack
  writeEntry(273, 4, 1, pixelDataOffset); // StripOffsets
  writeEntry(277, 3, 1, 1); // SamplesPerPixel
  writeEntry(278, 4, 1, height); // RowsPerStrip
  writeEntry(279, 4, 1, pixelBytes); // StripByteCounts
  writeEntry(339, 3, 1, 3); // SampleFormat = IEEE float
  writeEntry(33550, 12, 3, pixelScaleOffset); // ModelPixelScaleTag (DOUBLE)
  // Next IFD = 0
  view.setUint32(pos, 0, true);

  // ModelPixelScale: 10m, 10m, 0m
  view.setFloat64(pixelScaleOffset, 10.0, true);
  view.setFloat64(pixelScaleOffset + 8, 10.0, true);
  view.setFloat64(pixelScaleOffset + 16, 0.0, true);

  // Deterministic pseudo-random Sentinel-1 VV dB ocean texture (-24 dB ± noise + darker slick)
  let seed = 42;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0xffffffff;
  };

  const floatView = new Float32Array(buffer, pixelDataOffset, width * height);
  for (let r = 0; r < height; r++) {
    for (let c = 0; c < width; c++) {
      const idx = r * width + c;
      const noise = (nextRand() + nextRand() - 1.0) * 2.8;
      // Subtle low-backscatter feature curve simulating VV damping
      const dx = (c - 132) / 48;
      const dy = (r - 118 - Math.sin(c / 24) * 18) / 22;
      const inFeature = dx * dx + dy * dy < 1.0;
      floatView[idx] = -22.5 + noise + (inFeature ? -7.2 : 0.0);
    }
  }

  return new File([buffer], "synthetic_vv_fixture_256x256.tif", {
    type: "image/tiff",
  });
}
