import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  BellRing,
  CheckCircle2,
  Eye,
  Grid,
  Info,
  Layers,
  Lock,
  ShieldCheck,
  Sliders,
  Upload,
} from "lucide-react";
import type {
  DetectionMode,
  GroundTruthMask,
  InferenceResult,
  OsdInferenceResult,
  PageId,
  ParsedGeoTiff,
  ParsedOsdImage,
} from "../types";
import { computeMaskedMetricsFromArrays } from "../utils/geotiffPipeline";
import { OSD_CLASSES } from "../utils/osdImage";
import { WorkflowStepper, type WorkflowStepItem } from "../components/WorkflowStepper";

interface ResultsPageProps {
  mode: DetectionMode;
  activeGeoTiff: ParsedGeoTiff | null;
  groundTruth: GroundTruthMask | null;
  inferenceResult: InferenceResult | null;
  activeOsdImage: ParsedOsdImage | null;
  osdResult: OsdInferenceResult | null;
  onNavigate: (page: PageId) => void;
}

export function ResultsPage({
  mode,
  activeGeoTiff,
  groundTruth,
  inferenceResult,
  activeOsdImage,
  osdResult,
  onNavigate,
}: ResultsPageProps) {
  if (mode === "osd") {
    return (
      <OsdResultsView
        activeOsdImage={activeOsdImage}
        osdResult={osdResult}
        onNavigate={onNavigate}
      />
    );
  }
  return (
    <GeoTiffResultsView
      activeGeoTiff={activeGeoTiff}
      groundTruth={groundTruth}
      inferenceResult={inferenceResult}
      onNavigate={onNavigate}
    />
  );
}

/* ---------------- OSD 5-CLASS + CONFIDENCE + HUMAN REVIEW RESULTS ---------------- */

function OsdResultsView({
  activeOsdImage,
  osdResult,
  onNavigate,
}: {
  activeOsdImage: ParsedOsdImage | null;
  osdResult: OsdInferenceResult | null;
  onNavigate: (page: PageId) => void;
}) {
  const maskCanvasRef = useRef<HTMLCanvasElement>(null);
  const confCanvasRef = useRef<HTMLCanvasElement>(null);
  const reviewCanvasRef = useRef<HTMLCanvasElement>(null);
  const [uncertaintyMode, setUncertaintyMode] = useState<"confidence" | "entropy">("confidence");
  const [hoverPixel, setHoverPixel] = useState<{
    row: number;
    col: number;
    className: string;
    conf: number;
    entropy: number;
    deferred: boolean;
  } | null>(null);

  const hasResult = Boolean(
    osdResult?.status === "completed" &&
      osdResult.previewClasses &&
      osdResult.previewConfidence &&
      osdResult.previewEntropy &&
      osdResult.previewUncertainOil,
  );

  // Render 5-class mask, confidence/entropy heatmap, and human-review overlay
  useEffect(() => {
    if (!hasResult || !osdResult || !activeOsdImage) return;
    const w = osdResult.previewWidth ?? activeOsdImage.previewWidth;
    const h = osdResult.previewHeight ?? activeOsdImage.previewHeight;
    const classes = osdResult.previewClasses!;
    const confs = osdResult.previewConfidence!;
    const ents = osdResult.previewEntropy!;
    const uOil = osdResult.previewUncertainOil!;

    // 1. 5-class segmentation mask
    const maskCanvas = maskCanvasRef.current;
    if (maskCanvas) {
      maskCanvas.width = w;
      maskCanvas.height = h;
      const ctx = maskCanvas.getContext("2d");
      if (ctx) {
        const imgData = ctx.createImageData(w, h);
        const d = imgData.data;
        for (let i = 0; i < w * h; i++) {
          const c = OSD_CLASSES[classes[i]]?.color ?? [0, 0, 0];
          const idx = i * 4;
          d[idx] = c[0];
          d[idx + 1] = c[1];
          d[idx + 2] = c[2];
          d[idx + 3] = 255;
        }
        ctx.putImageData(imgData, 0, 0);
      }
    }

    // 2. Confidence / Entropy heatmap
    const confCanvas = confCanvasRef.current;
    if (confCanvas) {
      confCanvas.width = w;
      confCanvas.height = h;
      const ctx = confCanvas.getContext("2d");
      if (ctx) {
        const imgData = ctx.createImageData(w, h);
        const d = imgData.data;
        for (let i = 0; i < w * h; i++) {
          const val = uncertaintyMode === "confidence" ? confs[i] : 1 - ents[i];
          const c = Math.max(0, Math.min(1, val));
          const r = c < 0.6 ? 244 : Math.round((244 * (1 - c)) / 0.4);
          const g = Math.round(60 + 170 * c);
          const b = c < 0.5 ? 70 : Math.round(70 + (175 * (c - 0.5)) / 0.5);
          const idx = i * 4;
          d[idx] = r;
          d[idx + 1] = g;
          d[idx + 2] = b;
          d[idx + 3] = 255;
        }
        ctx.putImageData(imgData, 0, 0);
      }
    }

    // 3. Human review overlay (confident oil = cyan, uncertain/deferred oil = amber)
    const revCanvas = reviewCanvasRef.current;
    if (revCanvas) {
      revCanvas.width = w;
      revCanvas.height = h;
      const ctx = revCanvas.getContext("2d");
      if (ctx) {
        const baseImg = new Image();
        baseImg.onload = () => {
          ctx.drawImage(baseImg, 0, 0, w, h);
          const imgData = ctx.getImageData(0, 0, w, h);
          const d = imgData.data;
          for (let i = 0; i < w * h; i++) {
            const idx = i * 4;
            d[idx] = Math.round(d[idx] * 0.45);
            d[idx + 1] = Math.round(d[idx + 1] * 0.45);
            d[idx + 2] = Math.round(d[idx + 2] * 0.45);
            if (uOil[i] === 1) {
              d[idx] = 245;
              d[idx + 1] = 158;
              d[idx + 2] = 11;
            } else if (classes[i] === 1) {
              d[idx] = 34;
              d[idx + 1] = 211;
              d[idx + 2] = 238;
            }
          }
          ctx.putImageData(imgData, 0, 0);
        };
        baseImg.src = activeOsdImage.previewUrl;
      }
    }
  }, [hasResult, osdResult, activeOsdImage, uncertaintyMode]);

  if (!activeOsdImage || !hasResult || !osdResult) {
    return (
      <div className="card" style={{ textAlign: "center", padding: "56px 24px" }}>
        <Layers size={40} color="var(--cyan)" style={{ marginBottom: 12 }} />
        <h1 className="card-title" style={{ fontSize: 19 }}>
          No OSD 5-Class Prediction Run Yet
        </h1>
        <p className="card-subtitle" style={{ maxWidth: 520, margin: "8px auto 20px" }}>
          Upload an OSD SAR image (.jpg / .png) and run the 5-class U-Net to view Sea, Oil,
          Look-alike, Ship, and Land masks, confidence maps, and human-review routing.
        </p>
        <button className="btn btn-primary" onClick={() => onNavigate("upload")}>
          <Upload size={15} />
          Go to Upload OSD Image
        </button>
      </div>
    );
  }

  const decision = osdResult.reviewDecision!;
  const calloutClass =
    decision.review_status === "DEFER_HUMAN_REVIEW"
      ? "callout-amber"
      : decision.review_status === "AUTO_OIL_ALERT"
        ? "callout-cyan"
        : "callout-emerald";

  const handleHover = (clientX: number, clientY: number, el: HTMLCanvasElement) => {
    const pw = osdResult.previewWidth ?? activeOsdImage.previewWidth;
    const ph = osdResult.previewHeight ?? activeOsdImage.previewHeight;
    const rect = el.getBoundingClientRect();
    const px = Math.min(pw - 1, Math.max(0, Math.floor(((clientX - rect.left) / rect.width) * pw)));
    const py = Math.min(ph - 1, Math.max(0, Math.floor(((clientY - rect.top) / rect.height) * ph)));
    const idx = py * pw + px;
    const cid = osdResult.previewClasses![idx];
    setHoverPixel({
      row: Math.round((py / ph) * activeOsdImage.height),
      col: Math.round((px / pw) * activeOsdImage.width),
      className: OSD_CLASSES[cid]?.name ?? `Class ${cid}`,
      conf: osdResult.previewConfidence![idx],
      entropy: osdResult.previewEntropy![idx],
      deferred: osdResult.previewUncertainOil![idx] === 1,
    });
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Human Review Decision Banner */}
      <div className={`callout ${calloutClass}`} style={{ alignItems: "center", justifyContent: "space-between", flexWrap: "wrap" }}>
        <div style={{ display: "flex", gap: 12, alignItems: "flex-start" }}>
          {decision.review_status === "DEFER_HUMAN_REVIEW" ? (
            <BellRing size={20} style={{ flexShrink: 0, marginTop: 2 }} />
          ) : (
            <ShieldCheck size={20} style={{ flexShrink: 0, marginTop: 2 }} />
          )}
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <strong style={{ fontSize: 15 }}>Phase 4 Review Decision: {decision.review_status}</strong>
              <span className="badge badge-slate mono">
                {osdResult.checkpointName} · T={osdResult.temperature?.toFixed(3)}
              </span>
            </div>
            <div style={{ fontSize: 12.5, marginTop: 4 }}>
              {decision.reasons.join(" ")} (Mean Oil Conf:{" "}
              <span className="mono">{(decision.mean_oil_confidence * 100).toFixed(1)}%</span> ·
              Margin: <span className="mono">{decision.mean_oil_margin.toFixed(3)}</span>)
            </div>
          </div>
        </div>
        <button className="btn btn-secondary" onClick={() => onNavigate("review")}>
          Open Review &amp; Calibration
        </button>
      </div>

      {/* Controls & Hover Readout */}
      <div
        className="card"
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          padding: "12px 18px",
        }}
      >
        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <span style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>Uncertainty Map:</span>
          <button
            className={uncertaintyMode === "confidence" ? "btn btn-primary" : "btn btn-secondary"}
            style={{ padding: "5px 11px", fontSize: 12 }}
            onClick={() => setUncertaintyMode("confidence")}
          >
            Calibrated Confidence
          </button>
          <button
            className={uncertaintyMode === "entropy" ? "btn btn-primary" : "btn btn-secondary"}
            style={{ padding: "5px 11px", fontSize: 12 }}
            onClick={() => setUncertaintyMode("entropy")}
          >
            Normalized Entropy
          </button>
        </div>

        <div className="mono" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
          {hoverPixel
            ? `(${hoverPixel.row}, ${hoverPixel.col}) · ${hoverPixel.className} · conf=${(hoverPixel.conf * 100).toFixed(1)}% · ent=${hoverPixel.entropy.toFixed(2)}${hoverPixel.deferred ? " · [DEFER]" : ""}`
            : "Hover over Mask / Confidence / Review maps to inspect pixel uncertainty"}
        </div>
      </div>

      {/* 4 Viewports */}
      <div className="grid-2">
        <div className="card" style={{ padding: 16 }}>
          <div className="card-header" style={{ marginBottom: 10 }}>
            <div>
              <h2 className="card-title">1. Original SAR Image</h2>
              <p className="card-subtitle">
                <span className="mono">{activeOsdImage.fileName}</span> ({activeOsdImage.height}×{activeOsdImage.width} px)
              </p>
            </div>
            <span className="badge badge-slate">Non-Georeferenced</span>
          </div>
          <div className="viewport-frame">
            <img
              src={activeOsdImage.previewUrl}
              alt={activeOsdImage.fileName}
              style={{ width: "100%", height: "100%", objectFit: "contain" }}
            />
          </div>
        </div>

        <div className="card" style={{ padding: 16 }}>
          <div className="card-header" style={{ marginBottom: 10 }}>
            <div>
              <h2 className="card-title">2. Predicted 5-Class Segmentation Mask</h2>
              <p className="card-subtitle">Sea · Oil Spill · Look-alike · Ship · Land</p>
            </div>
            <span className="badge badge-cyan">5-Class U-Net</span>
          </div>
          <div className="viewport-frame">
            <canvas
              ref={maskCanvasRef}
              onMouseMove={(e) => handleHover(e.clientX, e.clientY, e.currentTarget)}
              onMouseLeave={() => setHoverPixel(null)}
            />
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 10, marginTop: 10, fontSize: 11.5 }}>
            {OSD_CLASSES.map((c) => (
              <span key={c.id} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
                <span
                  style={{
                    width: 11,
                    height: 11,
                    borderRadius: 3,
                    background: `rgb(${c.color.join(",")})`,
                    border: "1px solid rgba(255,255,255,0.28)",
                  }}
                />
                {c.name}
              </span>
            ))}
          </div>
        </div>

        <div className="card" style={{ padding: 16 }}>
          <div className="card-header" style={{ marginBottom: 10 }}>
            <div>
              <h2 className="card-title">
                3. {uncertaintyMode === "confidence" ? "Calibrated Confidence Map" : "Normalized Entropy Map"}
              </h2>
              <p className="card-subtitle">
                Red/Amber = uncertain boundaries · Cyan = high certainty
              </p>
            </div>
            <span className="badge badge-emerald">
              Mean Conf: {((osdResult.meanConfidence ?? 0) * 100).toFixed(1)}%
            </span>
          </div>
          <div className="viewport-frame">
            <canvas
              ref={confCanvasRef}
              onMouseMove={(e) => handleHover(e.clientX, e.clientY, e.currentTarget)}
              onMouseLeave={() => setHoverPixel(null)}
            />
          </div>
        </div>

        <div className="card" style={{ padding: 16 }}>
          <div className="card-header" style={{ marginBottom: 10 }}>
            <div>
              <h2 className="card-title">4. Human Review Overlay</h2>
              <p className="card-subtitle">
                Cyan = high-confidence oil · Amber = uncertain/deferred oil pixels
              </p>
            </div>
            <span className={`badge ${decision.defer_to_human ? "badge-amber" : "badge-cyan"}`}>
              {decision.uncertain_oil_pixels.toLocaleString()} deferred px
            </span>
          </div>
          <div className="viewport-frame">
            <canvas
              ref={reviewCanvasRef}
              onMouseMove={(e) => handleHover(e.clientX, e.clientY, e.currentTarget)}
              onMouseLeave={() => setHoverPixel(null)}
            />
          </div>
        </div>
      </div>

      {/* Class-wise Percentages + Confidence Details */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Class-Wise Prediction Breakdown</h2>
              <p className="card-subtitle">
                Pixel percentages &amp; mean calibrated confidence across all 5 OSD classes
              </p>
            </div>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            {(osdResult.classBreakdown ?? []).map((cls) => {
              const color = OSD_CLASSES[cls.class_id]?.hex ?? "var(--cyan)";
              return (
                <div key={cls.class_id} style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5 }}>
                    <span style={{ fontWeight: 600 }}>
                      {cls.class_id}: {cls.name}
                    </span>
                    <span className="mono" style={{ color: "var(--text-secondary)" }}>
                      <strong>{cls.pct.toFixed(2)}%</strong> ({cls.pixels.toLocaleString()} px)
                      {cls.mean_confidence !== null
                        ? ` · conf ${(cls.mean_confidence * 100).toFixed(1)}%`
                        : ""}
                    </span>
                  </div>
                  <div
                    style={{
                      height: 9,
                      borderRadius: 999,
                      background: "rgba(3, 8, 17, 0.85)",
                      border: "1px solid var(--border-subtle)",
                      overflow: "hidden",
                    }}
                  >
                    <div
                      style={{
                        width: `${Math.max(cls.pixels > 0 ? 1.5 : 0, Math.min(100, cls.pct))}%`,
                        height: "100%",
                        background: cls.class_id === 0 ? "#38bdf8" : color,
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Conditional Ground Truth Evaluation + No-GIS Notice */}
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div>
              <h2 className="card-title">Evaluation &amp; Geospatial Scope</h2>
              <p className="card-subtitle">
                Metrics shown only when a <span className="mono">labels_1D</span> PNG mask is attached
              </p>
            </div>
            <span className={`badge ${osdResult.groundTruthMetrics ? "badge-emerald" : "badge-slate"}`}>
              {osdResult.groundTruthMetrics ? "GT Mask Evaluated" : "No GT Mask"}
            </span>
          </div>

          {!osdResult.groundTruthMetrics ? (
            <div className="callout callout-cyan">
              <Info size={17} style={{ flexShrink: 0, marginTop: 2 }} />
              <div style={{ fontSize: 12.5 }}>
                <strong>Evaluation Metrics Hidden:</strong> Attach a matching{" "}
                <span className="mono">labels_1D</span> PNG mask on the Upload screen to compute
                5-class IoU, Precision, Recall, and F1.
              </div>
            </div>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Class (mIoU: {osdResult.groundTruthMetrics.mean_iou.toFixed(3)})</th>
                    <th>IoU</th>
                    <th>Prec</th>
                    <th>Rec</th>
                    <th>F1</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(osdResult.groundTruthMetrics.per_class).map(([cid, m]) => (
                    <tr key={cid}>
                      <td style={{ fontWeight: 600 }}>{m.name}</td>
                      <td className="mono" style={{ color: "var(--cyan)" }}>{m.iou.toFixed(3)}</td>
                      <td className="mono">{m.precision.toFixed(3)}</td>
                      <td className="mono">{m.recall.toFixed(3)}</td>
                      <td className="mono">{m.f1.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="callout callout-amber" style={{ marginTop: "auto" }}>
            <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
            <div style={{ fontSize: 12 }}>
              <strong>No Fake Coordinates / GIS Polygons:</strong> OSD images are plain JPG/PNG
              rasters without CRS metadata. Image-based results only—GIS mapping is reserved for
              georeferenced Sentinel-1 GeoTIFFs.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

/* ---------------- SENTINEL-1 GEOTIFF BINARY RESULTS (PRESERVED) ---------------- */

function GeoTiffResultsView({
  activeGeoTiff,
  groundTruth,
  inferenceResult,
  onNavigate,
}: {
  activeGeoTiff: ParsedGeoTiff | null;
  groundTruth: GroundTruthMask | null;
  inferenceResult: InferenceResult | null;
  onNavigate: (page: PageId) => void;
}) {
  const sarCanvasRef = useRef<HTMLCanvasElement>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);

  const [showPatchGrid, setShowPatchGrid] = useState(true);
  const [overlayOpacity, setOverlayOpacity] = useState(0.65);
  const [threshold, setThreshold] = useState(inferenceResult?.threshold ?? 0.5);
  const [hoverInfo, setHoverInfo] = useState<{
    row: number;
    col: number;
    db: number;
    norm: number;
    prob?: number;
  } | null>(null);

  const hasPrediction = Boolean(
    inferenceResult?.status === "completed" && inferenceResult.previewProbabilities,
  );

  const predBinary = useMemo(() => {
    if (!hasPrediction || !inferenceResult?.previewProbabilities) return null;
    const probs = inferenceResult.previewProbabilities;
    const bin = new Uint8Array(probs.length);
    for (let i = 0; i < probs.length; i++) {
      bin[i] = probs[i] >= threshold ? 1 : 0;
    }
    return bin;
  }, [hasPrediction, inferenceResult, threshold]);

  const gtEval = useMemo(() => {
    if (!predBinary || !groundTruth || !activeGeoTiff) return null;
    return computeMaskedMetricsFromArrays(
      predBinary,
      groundTruth.previewMask,
      activeGeoTiff.previewValid,
    );
  }, [predBinary, groundTruth, activeGeoTiff]);

  useEffect(() => {
    const canvas = sarCanvasRef.current;
    if (!canvas || !activeGeoTiff) return;
    const w = activeGeoTiff.normalizedPreviewWidth;
    const h = activeGeoTiff.normalizedPreviewHeight;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const imgData = ctx.createImageData(w, h);
    const data = imgData.data;
    for (let i = 0; i < w * h; i++) {
      const v = activeGeoTiff.previewValid[i]
        ? Math.round(activeGeoTiff.previewNormalized[i] * 255)
        : 0;
      const idx = i * 4;
      data[idx] = v;
      data[idx + 1] = Math.min(255, Math.round(v * 1.04));
      data[idx + 2] = Math.min(255, Math.round(v * 1.1));
      data[idx + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);

    if (showPatchGrid) {
      drawPatchGrid(ctx, w, h, activeGeoTiff.width, activeGeoTiff.height, activeGeoTiff.patchGrid);
    }
  }, [activeGeoTiff, showPatchGrid]);

  useEffect(() => {
    const canvas = maskCanvasRef.current;
    if (!canvas || !activeGeoTiff) return;
    const w = activeGeoTiff.normalizedPreviewWidth;
    const h = activeGeoTiff.normalizedPreviewHeight;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.fillStyle = "#030811";
    ctx.fillRect(0, 0, w, h);

    if (predBinary) {
      const imgData = ctx.createImageData(w, h);
      const data = imgData.data;
      for (let i = 0; i < w * h; i++) {
        const idx = i * 4;
        if (!activeGeoTiff.previewValid[i]) {
          data[idx] = 15;
          data[idx + 1] = 23;
          data[idx + 2] = 42;
          data[idx + 3] = 255;
        } else if (predBinary[i] === 1) {
          data[idx] = 34;
          data[idx + 1] = 211;
          data[idx + 2] = 238;
          data[idx + 3] = 255;
        } else {
          data[idx] = 4;
          data[idx + 1] = 11;
          data[idx + 2] = 20;
          data[idx + 3] = 255;
        }
      }
      ctx.putImageData(imgData, 0, 0);
    }
  }, [activeGeoTiff, predBinary]);

  useEffect(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas || !activeGeoTiff) return;
    const w = activeGeoTiff.normalizedPreviewWidth;
    const h = activeGeoTiff.normalizedPreviewHeight;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const imgData = ctx.createImageData(w, h);
    const data = imgData.data;
    const alpha = overlayOpacity;

    for (let i = 0; i < w * h; i++) {
      const base = activeGeoTiff.previewValid[i]
        ? Math.round(activeGeoTiff.previewNormalized[i] * 255)
        : 0;
      let r = base;
      let g = Math.min(255, Math.round(base * 1.04));
      let b = Math.min(255, Math.round(base * 1.1));

      if (predBinary && predBinary[i] === 1) {
        r = Math.round(r * (1 - alpha) + 244 * alpha);
        g = Math.round(g * (1 - alpha) + 63 * alpha);
        b = Math.round(b * (1 - alpha) + 94 * alpha);
      } else if (groundTruth && groundTruth.previewMask[i] === 1) {
        r = Math.round(r * (1 - alpha * 0.7) + 16 * alpha * 0.7);
        g = Math.round(g * (1 - alpha * 0.7) + 185 * alpha * 0.7);
        b = Math.round(b * (1 - alpha * 0.7) + 129 * alpha * 0.7);
      }

      const idx = i * 4;
      data[idx] = r;
      data[idx + 1] = g;
      data[idx + 2] = b;
      data[idx + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);

    if (showPatchGrid) {
      drawPatchGrid(ctx, w, h, activeGeoTiff.width, activeGeoTiff.height, activeGeoTiff.patchGrid);
    }
  }, [activeGeoTiff, predBinary, groundTruth, overlayOpacity, showPatchGrid]);

  if (!activeGeoTiff) {
    return (
      <div className="card" style={{ textAlign: "center", padding: "56px 24px" }}>
        <Layers size={40} color="var(--cyan)" style={{ marginBottom: 12 }} />
        <h1 className="card-title" style={{ fontSize: 19 }}>
          No Sentinel-1 SAR GeoTIFF Loaded
        </h1>
        <p className="card-subtitle" style={{ maxWidth: 520, margin: "8px auto 20px" }}>
          Upload a Sentinel-1 VV GeoTIFF (.tif / .tiff) to inspect the normalized backscatter image,
          128×128 patch grid, predicted oil-spill segmentation mask, and overlay.
        </p>
        <button className="btn btn-primary" onClick={() => onNavigate("upload")}>
          <Upload size={15} />
          Go to Upload SAR Image
        </button>
      </div>
    );
  }

  const steps: WorkflowStepItem[] = [
    { label: "1. SAR GeoTIFF", detail: activeGeoTiff.fileName, state: "done" },
    { label: "2. Validation", detail: `${activeGeoTiff.width}×${activeGeoTiff.height} px`, state: "done" },
    { label: "3. Normalization", detail: "p1=-31.0, scale=12.0", state: "done" },
    { label: "4. 128×128 Patches", detail: `${activeGeoTiff.patchGrid.totalTiles} tiles`, state: "done" },
    {
      label: "5. U-Net Prediction",
      detail: hasPrediction ? inferenceResult?.checkpointName ?? "Completed" : "No checkpoint loaded",
      state: hasPrediction ? "done" : "blocked",
    },
    {
      label: "6. Oil-Spill Mask",
      detail: hasPrediction ? `Threshold ${threshold.toFixed(2)}` : "Awaiting checkpoint",
      state: hasPrediction ? "done" : "pending",
    },
    {
      label: "7. Results",
      detail: gtEval ? "GT metrics computed" : "Visual / stats",
      state: hasPrediction ? "done" : "active",
    },
  ];

  const handleCanvasHover = (clientX: number, clientY: number, el: HTMLCanvasElement) => {
    const rect = el.getBoundingClientRect();
    const xNorm = (clientX - rect.left) / rect.width;
    const yNorm = (clientY - rect.top) / rect.height;
    const px = Math.min(
      activeGeoTiff.normalizedPreviewWidth - 1,
      Math.max(0, Math.floor(xNorm * activeGeoTiff.normalizedPreviewWidth)),
    );
    const py = Math.min(
      activeGeoTiff.normalizedPreviewHeight - 1,
      Math.max(0, Math.floor(yNorm * activeGeoTiff.normalizedPreviewHeight)),
    );
    const idx = py * activeGeoTiff.normalizedPreviewWidth + px;
    const fullRow = Math.round((py / activeGeoTiff.normalizedPreviewHeight) * activeGeoTiff.height);
    const fullCol = Math.round((px / activeGeoTiff.normalizedPreviewWidth) * activeGeoTiff.width);
    setHoverInfo({
      row: fullRow,
      col: fullCol,
      db: activeGeoTiff.previewDb[idx],
      norm: activeGeoTiff.previewNormalized[idx],
      prob: inferenceResult?.previewProbabilities?.[idx],
    });
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <div className="card">
        <div className="card-header">
          <div>
            <h1 className="card-title" style={{ fontSize: 19 }}>
              Detection Results — <span className="mono">{activeGeoTiff.fileName}</span>
            </h1>
            <p className="card-subtitle">
              Original Sentinel-1 VV dB raster, predicted oil-spill segmentation mask, and overlay
            </p>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <button
              className={`btn ${showPatchGrid ? "btn-primary" : "btn-secondary"}`}
              onClick={() => setShowPatchGrid((v) => !v)}
            >
              <Grid size={14} />
              128×128 Grid ({activeGeoTiff.patchGrid.totalTiles})
            </button>
            <button className="btn btn-secondary" onClick={() => onNavigate("upload")}>
              Change File
            </button>
          </div>
        </div>
        <WorkflowStepper steps={steps} />
      </div>

      {!hasPrediction && (
        <div className="callout callout-amber">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>No Binary U-Net Checkpoint Connected — Showing Honest Pre-Inference State</strong>
            <div style={{ fontSize: 12.5, marginTop: 3 }}>
              {inferenceResult?.message ??
                "VedhKai never fabricates fake segmentation masks. Your Sentinel-1 GeoTIFF was parsed, validated, normalized, and tiled into 128×128 patches."}
            </div>
          </div>
        </div>
      )}

      <div
        className="card"
        style={{
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 16,
          padding: "14px 20px",
        }}
      >
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 20 }}>
          <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5 }}>
            <Sliders size={14} color="var(--cyan)" />
            <span>Overlay Opacity:</span>
            <input
              type="range"
              min={0.1}
              max={1}
              step={0.05}
              value={overlayOpacity}
              onChange={(e) => setOverlayOpacity(Number(e.target.value))}
            />
            <span className="mono" style={{ color: "var(--cyan)" }}>
              {Math.round(overlayOpacity * 100)}%
            </span>
          </label>

          <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5 }}>
            <Eye size={14} color="var(--cyan)" />
            <span>Mask Threshold:</span>
            <input
              type="range"
              min={0.1}
              max={0.9}
              step={0.05}
              value={threshold}
              disabled={!hasPrediction}
              onChange={(e) => setThreshold(Number(e.target.value))}
            />
            <span className="mono" style={{ color: "var(--cyan)" }}>
              {threshold.toFixed(2)}
            </span>
          </label>
        </div>

        <div className="mono" style={{ fontSize: 12, color: "var(--text-secondary)" }}>
          {hoverInfo
            ? `Pixel (${hoverInfo.row}, ${hoverInfo.col}) · ${hoverInfo.db.toFixed(2)} dB · norm ${hoverInfo.norm.toFixed(3)}${
                hoverInfo.prob !== undefined ? ` · p(oil)=${hoverInfo.prob.toFixed(3)}` : ""
              }`
            : "Hover over any viewport to inspect VV dB backscatter"}
        </div>
      </div>

      <div className="grid-3">
        <div className="card" style={{ padding: 16 }}>
          <div className="card-header" style={{ marginBottom: 10 }}>
            <div>
              <h2 className="card-title">Original SAR VV Image</h2>
              <p className="card-subtitle">Normalized from dB (p1=-31.0, scale=12.0)</p>
            </div>
            <span className="badge badge-emerald">Real GeoTIFF</span>
          </div>
          <div className="viewport-frame">
            <canvas
              ref={sarCanvasRef}
              onMouseMove={(e) => handleCanvasHover(e.clientX, e.clientY, e.currentTarget)}
              onMouseLeave={() => setHoverInfo(null)}
            />
          </div>
        </div>

        <div className="card" style={{ padding: 16 }}>
          <div className="card-header" style={{ marginBottom: 10 }}>
            <div>
              <h2 className="card-title">Predicted Oil-Spill Mask</h2>
              <p className="card-subtitle">
                {hasPrediction
                  ? `U-Net sigmoid ≥ ${threshold.toFixed(2)}`
                  : "Awaiting trained model.pt checkpoint"}
              </p>
            </div>
            <span className={`badge ${hasPrediction ? "badge-cyan" : "badge-amber"}`}>
              {hasPrediction ? "U-Net Output" : "No Checkpoint"}
            </span>
          </div>
          <div className="viewport-frame">
            <canvas ref={maskCanvasRef} />
            {!hasPrediction && (
              <div
                style={{
                  position: "absolute",
                  inset: 0,
                  display: "grid",
                  placeItems: "center",
                  padding: 20,
                  textAlign: "center",
                  background: "rgba(3, 8, 17, 0.78)",
                }}
              >
                <div>
                  <Lock size={26} color="var(--amber)" style={{ marginBottom: 8 }} />
                  <div style={{ fontSize: 13, fontWeight: 600 }}>Prediction Mask Unavailable</div>
                  <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 4 }}>
                    No trained binary <span className="mono">model.pt</span> loaded.
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        <div className="card" style={{ padding: 16 }}>
          <div className="card-header" style={{ marginBottom: 10 }}>
            <div>
              <h2 className="card-title">SAR + Mask Overlay</h2>
              <p className="card-subtitle">
                {hasPrediction
                  ? "Coral = predicted spill"
                  : groundTruth
                    ? "Emerald = attached ground-truth mask"
                    : "Overlay activates with predicted or GT mask"}
              </p>
            </div>
            <span className="badge badge-slate">
              {hasPrediction ? "Prediction Overlay" : groundTruth ? "GT Preview" : "SAR Base"}
            </span>
          </div>
          <div className="viewport-frame">
            <canvas
              ref={overlayCanvasRef}
              onMouseMove={(e) => handleCanvasHover(e.clientX, e.clientY, e.currentTarget)}
              onMouseLeave={() => setHoverInfo(null)}
            />
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Scene &amp; Detection Statistics</h2>
              <p className="card-subtitle">Measured directly from uploaded raster &amp; U-Net pass</p>
            </div>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0, 1fr))", gap: 10 }}>
            <StatTile label="Scene Dimensions" value={`${activeGeoTiff.height} × ${activeGeoTiff.width}`} />
            <StatTile label="128×128 Patch Tiles" value={`${activeGeoTiff.patchGrid.totalTiles} tiles`} />
            <StatTile
              label="Backscatter Range"
              value={`${activeGeoTiff.minDb.toFixed(1)} to ${activeGeoTiff.maxDb.toFixed(1)} dB`}
            />
            <StatTile
              label="Predicted Spill Area"
              value={
                hasPrediction && inferenceResult?.predictedOilPct !== undefined
                  ? `${inferenceResult.predictedOilPct.toFixed(2)}%`
                  : "—"
              }
            />
            <StatTile
              label="Predicted Oil Pixels"
              value={
                hasPrediction && inferenceResult?.predictedOilPixels !== undefined
                  ? inferenceResult.predictedOilPixels.toLocaleString()
                  : "Requires model.pt"
              }
            />
            <StatTile
              label="Mean Oil Confidence"
              value={
                hasPrediction && inferenceResult?.meanConfidence !== undefined
                  ? `${(inferenceResult.meanConfidence * 100).toFixed(1)}%`
                  : "Requires model.pt"
              }
            />
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Ground-Truth Evaluation Metrics</h2>
              <p className="card-subtitle">
                Masked IoU, Precision, Recall &amp; F1 (shown only when GT mask is supplied)
              </p>
            </div>
            <span className={`badge ${groundTruth ? "badge-emerald" : "badge-slate"}`}>
              {groundTruth ? "GT Mask Loaded" : "No Ground Truth"}
            </span>
          </div>

          {!groundTruth ? (
            <div className="callout callout-cyan">
              <Info size={18} style={{ flexShrink: 0, marginTop: 2 }} />
              <div style={{ fontSize: 12.5 }}>
                <strong>Evaluation Metrics Hidden (No Ground Truth):</strong> IoU, Precision, Recall,
                and F1 are not shown without a matching ground-truth GeoTIFF mask.
              </div>
            </div>
          ) : !gtEval ? (
            <div className="callout callout-amber">
              <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
              <div style={{ fontSize: 12.5 }}>
                Ground-truth mask <span className="mono">{groundTruth.fileName}</span> is attached,
                but a binary U-Net prediction mask is required to compute TP/FP/FN/TN counts.
              </div>
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 10 }}>
                <StatTile label="IoU" value={gtEval.metrics.iou.toFixed(3)} accent />
                <StatTile label="Precision" value={gtEval.metrics.precision.toFixed(3)} />
                <StatTile label="Recall" value={gtEval.metrics.recall.toFixed(3)} />
                <StatTile label="F1-Score" value={gtEval.metrics.f1.toFixed(3)} accent />
              </div>
              <div
                className="mono"
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  padding: "10px 12px",
                  borderRadius: 10,
                  background: "rgba(3, 8, 17, 0.7)",
                  fontSize: 12,
                  color: "var(--text-secondary)",
                }}
              >
                <span>TP: {gtEval.counts.tp.toLocaleString()}</span>
                <span>FP: {gtEval.counts.fp.toLocaleString()}</span>
                <span>FN: {gtEval.counts.fn.toLocaleString()}</span>
                <span>TN: {gtEval.counts.tn.toLocaleString()}</span>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--emerald)" }}>
                <CheckCircle2 size={14} /> Computed using valid_mask exclusion (src/metrics.py logic).
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function StatTile({ label, value, accent = false }: { label: string; value: string; accent?: boolean }) {
  return (
    <div
      style={{
        padding: "10px 12px",
        borderRadius: 10,
        background: "rgba(3, 8, 17, 0.7)",
        border: "1px solid var(--border-subtle)",
      }}
    >
      <div style={{ fontSize: 11, color: "var(--text-muted)" }}>{label}</div>
      <div
        className="mono"
        style={{
          fontSize: 15,
          fontWeight: 700,
          marginTop: 3,
          color: accent ? "var(--cyan)" : "var(--text-primary)",
        }}
      >
        {value}
      </div>
    </div>
  );
}

function drawPatchGrid(
  ctx: CanvasRenderingContext2D,
  previewW: number,
  previewH: number,
  fullW: number,
  fullH: number,
  grid: { rows: number[]; cols: number[] },
) {
  ctx.save();
  ctx.strokeStyle = "rgba(34, 211, 238, 0.35)";
  ctx.lineWidth = 1;
  const scaleX = previewW / fullW;
  const scaleY = previewH / fullH;

  for (const col of grid.cols) {
    const x = Math.round(col * scaleX) + 0.5;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, previewH);
    ctx.stroke();
  }
  for (const row of grid.rows) {
    const y = Math.round(row * scaleY) + 0.5;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(previewW, y);
    ctx.stroke();
  }
  ctx.restore();
}
