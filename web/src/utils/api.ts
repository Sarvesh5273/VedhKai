import type {
  BackendStatus,
  GeoSpatialMetadata,
  GisPayload,
  InferenceResult,
  OsdGroundTruthMask,
  OsdInferenceResult,
  OsdPipelineSummary,
  ParsedGeoTiff,
  ParsedOsdImage,
} from "../types";

export async function fetchBackendStatus(): Promise<BackendStatus> {
  try {
    const res = await fetch("/api/status");
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    return (await res.json()) as BackendStatus;
  } catch {
    return {
      connected: false,
      checkpointAvailable: false,
      checkpoints: [],
      activeCheckpoint: null,
      osdCheckpointAvailable: false,
      osdCheckpoints: [],
      activeOsdCheckpoint: null,
      osdCalibrationTemp: null,
      torchAvailable: false,
      rasterioAvailable: false,
      pillowAvailable: false,
    };
  }
}

export async function fetchOsdSummary(): Promise<OsdPipelineSummary> {
  try {
    const res = await fetch("/api/osd/summary");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return (await res.json()) as OsdPipelineSummary;
  } catch {
    return { available: false };
  }
}

export async function fetchOsdSampleFile(name: string, kind: "image" | "mask"): Promise<File> {
  const res = await fetch(`/api/osd/sample?name=${encodeURIComponent(name)}&kind=${kind}`);
  if (!res.ok) {
    throw new Error(`Sample ${name} (${kind}) unavailable (${res.status}).`);
  }
  const blob = await res.blob();
  const outName = kind === "mask" ? name.replace(/\.jpg$/i, ".png") : name;
  return new File([blob], outName, { type: kind === "mask" ? "image/png" : "image/jpeg" });
}

function mapBackendGis(raw: Record<string, unknown> | undefined): GisPayload | undefined {
  if (!raw) return undefined;
  if (!raw.georeferenced) {
    return {
      georeferenced: false,
      error: typeof raw.error === "string" ? raw.error : "GeoTIFF lacks georeferencing metadata.",
      polygonCount: 0,
    };
  }
  const m = raw.metadata as Record<string, unknown>;
  const metadata: GeoSpatialMetadata = {
    crs: String(m.crs),
    transform: m.transform as [number, number, number, number, number, number],
    width: Number(m.width),
    height: Number(m.height),
    pixelResolutionM: m.pixel_resolution_m as [number, number],
    pixelAreaM2: Number(m.pixel_area_m2),
    boundsNative: m.bounds_native as [number, number, number, number],
    boundsWgs84: m.bounds_wgs84 as [number, number, number, number],
    centerWgs84: m.center_wgs84 as [number, number],
    cornersWgs84: m.corners_wgs84 as Array<[number, number]>,
  };

  return {
    georeferenced: true,
    metadata,
    sceneFootprint: raw.scene_footprint as GisPayload["sceneFootprint"],
    spillGeoJson: (raw.spill_geojson as GisPayload["spillGeoJson"]) ?? null,
    affectedAreaKm2:
      typeof raw.affected_area_km2 === "number" ? raw.affected_area_km2 : null,
    polygonCount: Number(raw.polygon_count ?? 0),
  };
}

export async function runModelInference(
  sar: ParsedGeoTiff,
  threshold: number,
  checkpointName?: string | null,
): Promise<InferenceResult> {
  try {
    const status = await fetchBackendStatus();
    if (!status.connected) {
      return {
        status: "no_checkpoint",
        message:
          "Local Python inference backend is not running. GeoTIFF validation, normalization (-31.0 dB / 12.0 dB), and 128×128 patching completed in-browser. To run real U-Net segmentation, train a model (`train.py`) and start `server.py`.",
        threshold,
        normalizationOffset: -31.0,
        normalizationScale: 12.0,
        patchSize: 128,
        tilesProcessed: sar.patchGrid.totalTiles,
      };
    }

    if (!status.checkpointAvailable) {
      return {
        status: "no_checkpoint",
        message:
          "Python backend is connected, but no trained `runs/*/model.pt` GeoTIFF checkpoint was found. Run `train.py` first to generate a GeoTIFF checkpoint, or switch to OSD Image Mode (`runs/osd_5class_baseline/best_model.pt`).",
        threshold,
        normalizationOffset: -31.0,
        normalizationScale: 12.0,
        patchSize: 128,
        tilesProcessed: sar.patchGrid.totalTiles,
      };
    }

    const form = new FormData();
    form.append("mode", "geotiff");
    form.append("image", sar.fileObject);
    form.append("threshold", String(threshold));
    form.append("preview_width", String(sar.normalizedPreviewWidth));
    form.append("preview_height", String(sar.normalizedPreviewHeight));
    if (checkpointName) {
      form.append("checkpoint", checkpointName);
    }

    const res = await fetch("/api/predict", {
      method: "POST",
      body: form,
    });
    if (!res.ok) {
      const errText = await res.text();
      throw new Error(errText || `Prediction failed (${res.status})`);
    }
    const payload = await res.json();
    const probs = new Float32Array(payload.preview_probabilities as number[]);
    return {
      status: "completed",
      message: `Real U-Net inference completed using checkpoint ${payload.checkpoint_name}.`,
      checkpointName: payload.checkpoint_name,
      threshold,
      normalizationOffset: payload.normalization.offset,
      normalizationScale: payload.normalization.scale,
      patchSize: payload.patch_size,
      tilesProcessed: payload.tiles_processed,
      predictedOilPixels: payload.predicted_oil_pixels,
      validPixels: payload.valid_pixels,
      predictedOilPct: payload.predicted_oil_pct,
      meanConfidence: payload.mean_confidence,
      previewProbabilities: probs,
      previewWidth: payload.preview_width,
      previewHeight: payload.preview_height,
      gis: mapBackendGis(payload.gis as Record<string, unknown> | undefined),
    };
  } catch (err) {
    return {
      status: "no_checkpoint",
      message:
        err instanceof Error
          ? err.message
          : "Inference backend unreachable; no synthetic mask generated.",
      threshold,
      normalizationOffset: -31.0,
      normalizationScale: 12.0,
      patchSize: 128,
      tilesProcessed: sar.patchGrid.totalTiles,
    };
  }
}

export async function runOsdInference(
  osdImage: ParsedOsdImage,
  gtMask: OsdGroundTruthMask | null,
  checkpointName?: string | null,
): Promise<OsdInferenceResult> {
  try {
    const form = new FormData();
    form.append("mode", "osd");
    form.append("image", osdImage.fileObject);
    form.append("preview_width", String(osdImage.previewWidth));
    form.append("preview_height", String(osdImage.previewHeight));
    if (gtMask) {
      form.append("gt_mask", gtMask.fileObject);
    }
    if (checkpointName) {
      form.append("checkpoint", checkpointName);
    }

    const res = await fetch("/api/predict", {
      method: "POST",
      body: form,
    });
    const rawText = await res.text();
    if (!res.ok) {
      let msg = rawText || `OSD prediction failed (${res.status})`;
      try {
        const parsedErr = JSON.parse(rawText);
        if (parsedErr?.error) msg = String(parsedErr.error);
      } catch {
        // Keep rawText
      }
      throw new Error(msg);
    }
    const payload = JSON.parse(rawText);
    return {
      status: "completed",
      message: `5-class OSD U-Net inference completed (${payload.checkpoint_name}, T=${payload.temperature}).`,
      checkpointName: payload.checkpoint_name,
      temperature: payload.temperature,
      width: payload.width,
      height: payload.height,
      totalPixels: payload.total_pixels,
      meanConfidence: payload.mean_confidence,
      meanEntropy: payload.mean_entropy,
      classBreakdown: payload.class_breakdown,
      reviewDecision: payload.review_decision,
      groundTruthMetrics: payload.ground_truth_metrics ?? null,
      previewWidth: payload.preview_width,
      previewHeight: payload.preview_height,
      previewClasses: new Uint8Array(payload.preview_classes as number[]),
      previewConfidence: new Float32Array(payload.preview_confidence as number[]),
      previewEntropy: new Float32Array(payload.preview_entropy as number[]),
      previewUncertainOil: new Uint8Array(payload.preview_uncertain_oil as number[]),
    };
  } catch (err) {
    return {
      status: "error",
      message:
        err instanceof Error
          ? err.message
          : "OSD inference backend unreachable. Start server.py with Python 3.13 (torch + Pillow).",
    };
  }
}
