import { useRef, useState, type DragEvent } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  FileCheck2,
  FlaskConical,
  Image as ImageIcon,
  Info,
  Layers,
  ShieldAlert,
  UploadCloud,
  XCircle,
} from "lucide-react";
import type {
  BackendStatus,
  DetectionMode,
  GroundTruthMask,
  InferenceResult,
  OsdGroundTruthMask,
  OsdInferenceResult,
  OsdPipelineSummary,
  PageId,
  ParsedGeoTiff,
  ParsedOsdImage,
} from "../types";
import {
  buildSyntheticTestGeoTiffFile,
  parseGroundTruthGeoTiff,
  parseSarGeoTiff,
} from "../utils/geotiffPipeline";
import { parseOsdGroundTruthPng, parseOsdImageFile } from "../utils/osdImage";
import { fetchOsdSampleFile, runModelInference, runOsdInference } from "../utils/api";
import { WorkflowStepper, type WorkflowStepItem } from "../components/WorkflowStepper";

interface UploadPageProps {
  mode: DetectionMode;
  onModeChange: (mode: DetectionMode) => void;
  backendStatus: BackendStatus;
  osdSummary: OsdPipelineSummary;
  activeGeoTiff: ParsedGeoTiff | null;
  groundTruth: GroundTruthMask | null;
  activeOsdImage: ParsedOsdImage | null;
  osdGroundTruth: OsdGroundTruthMask | null;
  onGeoTiffParsed: (parsed: ParsedGeoTiff) => void;
  onGroundTruthParsed: (gt: GroundTruthMask | null) => void;
  onOsdImageParsed: (parsed: ParsedOsdImage) => void;
  onOsdGroundTruthParsed: (gt: OsdGroundTruthMask | null) => void;
  onInferenceComplete: (result: InferenceResult) => void;
  onOsdInferenceComplete: (result: OsdInferenceResult) => void;
  onNavigate: (page: PageId) => void;
}

export function UploadPage({
  mode,
  onModeChange,
  backendStatus,
  osdSummary,
  activeGeoTiff,
  groundTruth,
  activeOsdImage,
  osdGroundTruth,
  onGeoTiffParsed,
  onGroundTruthParsed,
  onOsdImageParsed,
  onOsdGroundTruthParsed,
  onInferenceComplete,
  onOsdInferenceComplete,
  onNavigate,
}: UploadPageProps) {
  const sarInputRef = useRef<HTMLInputElement>(null);
  const gtInputRef = useRef<HTMLInputElement>(null);
  const osdInputRef = useRef<HTMLInputElement>(null);
  const osdGtInputRef = useRef<HTMLInputElement>(null);

  const [dragging, setDragging] = useState(false);
  const [loadingPrimary, setLoadingPrimary] = useState(false);
  const [loadingGt, setLoadingGt] = useState(false);
  const [runningInference, setRunningInference] = useState(false);
  const [primaryError, setPrimaryError] = useState<string | null>(null);
  const [gtError, setGtError] = useState<string | null>(null);
  const [assumeZeroBg, setAssumeZeroBg] = useState(false);
  const [threshold, setThreshold] = useState(0.5);

  const sampleList = osdSummary.available_test_samples ?? [];
  const [selectedSample, setSelectedSample] = useState("img_0028.jpg");
  const [includeSampleGt, setIncludeSampleGt] = useState(true);

  const handleSarFile = async (file: File) => {
    setPrimaryError(null);
    setGtError(null);
    setLoadingPrimary(true);
    try {
      const parsed = await parseSarGeoTiff(file, -31.0, 12.0);
      onGeoTiffParsed(parsed);
      onGroundTruthParsed(null);
    } catch (err) {
      setPrimaryError(err instanceof Error ? err.message : "Failed to parse GeoTIFF.");
    } finally {
      setLoadingPrimary(false);
    }
  };

  const handleGtFile = async (file: File) => {
    if (!activeGeoTiff) {
      setGtError("Upload a primary Sentinel-1 SAR GeoTIFF before attaching a ground-truth mask.");
      return;
    }
    setGtError(null);
    setLoadingGt(true);
    try {
      const parsedGt = await parseGroundTruthGeoTiff(
        file,
        activeGeoTiff.width,
        activeGeoTiff.height,
        activeGeoTiff.normalizedPreviewWidth,
        activeGeoTiff.normalizedPreviewHeight,
        assumeZeroBg,
      );
      onGroundTruthParsed(parsedGt);
    } catch (err) {
      setGtError(err instanceof Error ? err.message : "Failed to validate ground-truth GeoTIFF.");
      onGroundTruthParsed(null);
    } finally {
      setLoadingGt(false);
    }
  };

  const handleOsdFile = async (file: File) => {
    setPrimaryError(null);
    setGtError(null);
    setLoadingPrimary(true);
    try {
      const parsed = await parseOsdImageFile(file);
      onOsdImageParsed(parsed);
      onOsdGroundTruthParsed(null);
    } catch (err) {
      setPrimaryError(err instanceof Error ? err.message : "Failed to load OSD image.");
    } finally {
      setLoadingPrimary(false);
    }
  };

  const handleOsdGtFile = async (file: File) => {
    if (!activeOsdImage) {
      setGtError("Upload an OSD SAR image (.jpg/.png) before attaching a labels_1D PNG mask.");
      return;
    }
    setGtError(null);
    setLoadingGt(true);
    try {
      const gt = await parseOsdGroundTruthPng(file, activeOsdImage.width, activeOsdImage.height);
      onOsdGroundTruthParsed(gt);
    } catch (err) {
      setGtError(err instanceof Error ? err.message : "Failed to validate OSD 1-D mask.");
      onOsdGroundTruthParsed(null);
    } finally {
      setLoadingGt(false);
    }
  };

  const handleLoadBuiltInOsdSample = async () => {
    setPrimaryError(null);
    setGtError(null);
    setLoadingPrimary(true);
    try {
      const imgFile = await fetchOsdSampleFile(selectedSample, "image");
      const parsed = await parseOsdImageFile(imgFile);
      onOsdImageParsed(parsed);
      if (includeSampleGt) {
        const gtFile = await fetchOsdSampleFile(selectedSample, "mask");
        const parsedGt = await parseOsdGroundTruthPng(gtFile, parsed.width, parsed.height);
        onOsdGroundTruthParsed(parsedGt);
      } else {
        onOsdGroundTruthParsed(null);
      }
    } catch (err) {
      setPrimaryError(
        err instanceof Error ? err.message : "Could not load sample from data/raw/osd/test/.",
      );
    } finally {
      setLoadingPrimary(false);
    }
  };

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (!file) return;
    if (mode === "geotiff") {
      void handleSarFile(file);
    } else {
      void handleOsdFile(file);
    }
  };

  const handleRunGeoTiff = async () => {
    if (!activeGeoTiff || !activeGeoTiff.isValidForPipeline) return;
    setRunningInference(true);
    try {
      const res = await runModelInference(
        activeGeoTiff,
        threshold,
        backendStatus.activeCheckpoint,
      );
      onInferenceComplete(res);
      onNavigate("results");
    } finally {
      setRunningInference(false);
    }
  };

  const handleRunOsd = async () => {
    if (!activeOsdImage) return;
    setRunningInference(true);
    setPrimaryError(null);
    try {
      const res = await runOsdInference(
        activeOsdImage,
        osdGroundTruth,
        backendStatus.activeOsdCheckpoint,
      );
      if (res.status === "error") {
        setPrimaryError(res.message);
        return;
      }
      onOsdInferenceComplete(res);
      onNavigate("results");
    } finally {
      setRunningInference(false);
    }
  };

  const geotiffSteps: WorkflowStepItem[] = [
    {
      label: "1. SAR GeoTIFF",
      detail: activeGeoTiff ? activeGeoTiff.fileName : "Awaiting .tif/.tiff",
      state: activeGeoTiff ? "done" : "active",
    },
    {
      label: "2. Validation",
      detail: activeGeoTiff
        ? activeGeoTiff.isValidForPipeline
          ? "Single-band verified"
          : "Validation failed"
        : "Bands, dtype, finite check",
      state: activeGeoTiff ? (activeGeoTiff.isValidForPipeline ? "done" : "blocked") : "pending",
    },
    {
      label: "3. Normalization",
      detail: activeGeoTiff ? "p1=-31.0, scale=12.0 dB" : "Clipped [0, 1]",
      state: activeGeoTiff && activeGeoTiff.isValidForPipeline ? "done" : "pending",
    },
    {
      label: "4. 128×128 Patches",
      detail: activeGeoTiff ? `${activeGeoTiff.patchGrid.totalTiles} grid tiles` : "Edge-clamped grid",
      state: activeGeoTiff && activeGeoTiff.isValidForPipeline ? "done" : "pending",
    },
    {
      label: "5. U-Net Prediction",
      detail: backendStatus.checkpointAvailable ? "Checkpoint ready" : "Requires model.pt",
      state: activeGeoTiff
        ? backendStatus.checkpointAvailable
          ? "active"
          : "blocked"
        : "pending",
    },
    {
      label: "6. Oil-Spill Mask",
      detail: `Sigmoid ≥ ${threshold.toFixed(2)}`,
      state: "pending",
    },
    {
      label: "7. Results & GIS",
      detail: groundTruth ? "GT metrics + GIS" : "Visual + GIS",
      state: "pending",
    },
  ];

  const osdSteps: WorkflowStepItem[] = [
    {
      label: "1. OSD Image",
      detail: activeOsdImage ? activeOsdImage.fileName : "Awaiting .jpg/.png",
      state: activeOsdImage ? "done" : "active",
    },
    {
      label: "2. Channel Check",
      detail: activeOsdImage
        ? activeOsdImage.channelsIdentical
          ? "1-ch grayscale verified"
          : "Converted to 1-ch"
        : "in_channels = 1",
      state: activeOsdImage ? "done" : "pending",
    },
    {
      label: "3. Z-Score Norm",
      detail: "mean=0.517, std=0.245",
      state: activeOsdImage ? "done" : "pending",
    },
    {
      label: "4. 5-Class U-Net",
      detail: backendStatus.osdCheckpointAvailable
        ? backendStatus.activeOsdCheckpoint ?? "best_model.pt"
        : "Requires best_model.pt",
      state: activeOsdImage
        ? backendStatus.osdCheckpointAvailable
          ? "active"
          : "blocked"
        : "pending",
    },
    {
      label: "5. Temp Calibration",
      detail: backendStatus.osdCalibrationTemp
        ? `T=${backendStatus.osdCalibrationTemp.toFixed(3)}`
        : "Unscaled logits",
      state: activeOsdImage ? "done" : "pending",
    },
    {
      label: "6. Human Review",
      detail: "Confidence & margin gate",
      state: "pending",
    },
    {
      label: "7. Image Results",
      detail: "5-class mask (No GIS)",
      state: "pending",
    },
  ];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Mode Switcher Card */}
      <div className="card">
        <div className="card-header" style={{ flexWrap: "wrap", gap: 14 }}>
          <div>
            <h1 className="card-title" style={{ fontSize: 19 }}>
              Select Detection Pipeline &amp; Upload Input
            </h1>
            <p className="card-subtitle">
              Choose between georeferenced Sentinel-1 GeoTIFF binary detection (with GIS mapping) or
              5-class OSD image segmentation (with confidence calibration &amp; human review).
            </p>
          </div>

          <div
            style={{
              display: "inline-flex",
              padding: 4,
              borderRadius: 12,
              background: "rgba(3, 8, 17, 0.85)",
              border: "1px solid var(--border-subtle)",
              gap: 4,
            }}
            role="tablist"
            aria-label="Detection mode selector"
          >
            <button
              type="button"
              role="tab"
              aria-selected={mode === "geotiff"}
              className={mode === "geotiff" ? "btn btn-primary" : "btn btn-secondary"}
              style={{ padding: "8px 14px", border: "none" }}
              onClick={() => {
                setPrimaryError(null);
                setGtError(null);
                onModeChange("geotiff");
              }}
            >
              <Layers size={14} />
              Sentinel-1 GeoTIFF Mode
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "osd"}
              className={mode === "osd" ? "btn btn-primary" : "btn btn-secondary"}
              style={{ padding: "8px 14px", border: "none" }}
              onClick={() => {
                setPrimaryError(null);
                setGtError(null);
                onModeChange("osd");
              }}
            >
              <ImageIcon size={14} />
              OSD Image Mode (5-Class)
            </button>
          </div>
        </div>

        <WorkflowStepper steps={mode === "geotiff" ? geotiffSteps : osdSteps} />
      </div>

      {mode === "geotiff" ? (
        <div className="grid-2">
          {/* Primary SAR GeoTIFF Dropzone */}
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div className="card-header" style={{ marginBottom: 0 }}>
              <div>
                <h2 className="card-title">1. Primary SAR GeoTIFF Input</h2>
                <p className="card-subtitle">
                  Single-band Sentinel-1 VV dB (<span className="mono">.tif / .tiff</span>, float32)
                </p>
              </div>
              <span className="badge badge-cyan">Binary + GIS</span>
            </div>

            <div
              className={`dropzone ${dragging ? "dragging" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
              onClick={() => sarInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") sarInputRef.current?.click();
              }}
            >
              <input
                ref={sarInputRef}
                type="file"
                accept=".tif,.tiff,image/tiff"
                style={{ display: "none" }}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void handleSarFile(file);
                }}
              />
              <UploadCloud size={36} color="var(--cyan)" style={{ marginBottom: 10 }} />
              <div style={{ fontSize: 15, fontWeight: 600 }}>
                {loadingPrimary
                  ? "Parsing GeoTIFF headers and dB raster..."
                  : "Drop Sentinel-1 GeoTIFF (.tif / .tiff) here"}
              </div>
              <p style={{ margin: "6px 0 0", fontSize: 12.5, color: "var(--text-secondary)" }}>
                or click to browse · ordinary PNG/JPG images are rejected in GeoTIFF Mode
              </p>
            </div>

            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 10,
                flexWrap: "wrap",
              }}
            >
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => void handleSarFile(buildSyntheticTestGeoTiffFile())}
              >
                <FlaskConical size={14} />
                Load 256×256 Synthetic Test Fixture (.tif)
              </button>
              <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                Tests GeoTIFF parsing only (no fake predictions)
              </span>
            </div>

            {primaryError && (
              <div className="callout callout-coral">
                <XCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <strong>Input Rejected</strong>
                  <div style={{ fontSize: 12.5, marginTop: 2 }}>{primaryError}</div>
                </div>
              </div>
            )}

            <div
              style={{
                padding: 14,
                borderRadius: 12,
                background: "rgba(15, 34, 61, 0.48)",
                border: "1px solid var(--border-subtle)",
                display: "flex",
                flexDirection: "column",
                gap: 10,
              }}
            >
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                <div>
                  <div style={{ fontSize: 13.5, fontWeight: 600 }}>
                    2. Optional Ground-Truth Mask GeoTIFF
                  </div>
                  <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                    Required only for IoU, Precision, Recall &amp; F1 evaluation.
                  </div>
                </div>
                <input
                  ref={gtInputRef}
                  type="file"
                  accept=".tif,.tiff,image/tiff"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) void handleGtFile(file);
                  }}
                />
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={!activeGeoTiff || loadingGt}
                  onClick={() => gtInputRef.current?.click()}
                >
                  {loadingGt ? "Checking..." : groundTruth ? "Replace Mask" : "Attach GT Mask"}
                </button>
              </div>

              <label
                style={{
                  display: "flex",
                  alignItems: "flex-start",
                  gap: 8,
                  fontSize: 12,
                  color: "var(--text-secondary)",
                  cursor: "pointer",
                }}
              >
                <input
                  type="checkbox"
                  checked={assumeZeroBg}
                  onChange={(e) => setAssumeZeroBg(e.target.checked)}
                  style={{ marginTop: 2 }}
                />
                <span>
                  Explicit opt-in: <span className="mono">--assume-zero-background</span> (required
                  when mask has <span className="mono">nodata = 0.0</span>)
                </span>
              </label>

              {gtError && (
                <div className="callout callout-amber" style={{ padding: "10px 12px" }}>
                  <ShieldAlert size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div style={{ fontSize: 12 }}>{gtError}</div>
                </div>
              )}

              {groundTruth && (
                <div className="callout callout-emerald" style={{ padding: "10px 12px" }}>
                  <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div style={{ fontSize: 12 }}>
                    <strong>Ground-Truth Attached:</strong>{" "}
                    <span className="mono">{groundTruth.fileName}</span> ({groundTruth.width}×
                    {groundTruth.height}, values [{groundTruth.uniqueValues.join(", ")}])
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* GeoTIFF Inspection Card */}
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div className="card-header" style={{ marginBottom: 0 }}>
              <div>
                <h2 className="card-title">GeoTIFF Inspection &amp; Pipeline Parameters</h2>
                <p className="card-subtitle">
                  Exact metadata read from TIFF IFD &amp; GeoKeyDirectory tags
                </p>
              </div>
              {activeGeoTiff && (
                <span
                  className={`badge ${
                    activeGeoTiff.isValidForPipeline ? "badge-emerald" : "badge-coral"
                  }`}
                >
                  {activeGeoTiff.isValidForPipeline ? "Pipeline Ready" : "Check Failed"}
                </span>
              )}
            </div>

            {!activeGeoTiff ? (
              <div
                style={{
                  flex: 1,
                  minHeight: 260,
                  display: "grid",
                  placeItems: "center",
                  borderRadius: 12,
                  border: "1px dashed var(--border-subtle)",
                  color: "var(--text-muted)",
                  textAlign: "center",
                  padding: 24,
                }}
              >
                <div>
                  <FileCheck2 size={32} style={{ marginBottom: 8, opacity: 0.7 }} />
                  <div style={{ fontSize: 13.5, color: "var(--text-secondary)" }}>
                    No Sentinel-1 GeoTIFF loaded yet
                  </div>
                  <div style={{ fontSize: 12, marginTop: 4 }}>
                    Drop a <span className="mono">.tif</span> scene (or switch to{" "}
                    <strong>OSD Image Mode</strong> for <span className="mono">.jpg/.png</span>).
                  </div>
                </div>
              </div>
            ) : (
              <>
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
                    gap: 10,
                  }}
                >
                  {[
                    ["Filename", activeGeoTiff.fileName],
                    ["Dimensions", `${activeGeoTiff.height} × ${activeGeoTiff.width} px`],
                    ["Bands / Dtype", `${activeGeoTiff.bands} band · ${activeGeoTiff.dtype}`],
                    ["CRS / Scale", activeGeoTiff.crs ?? "Not embedded in header"],
                    [
                      "VV dB (p1 / p50 / p99)",
                      `${activeGeoTiff.p1Db.toFixed(2)} / ${activeGeoTiff.p50Db.toFixed(2)} / ${activeGeoTiff.p99Db.toFixed(2)} dB`,
                    ],
                    [
                      "128×128 Patch Grid",
                      `${activeGeoTiff.patchGrid.rows.length} × ${activeGeoTiff.patchGrid.cols.length} = ${activeGeoTiff.patchGrid.totalTiles} tiles`,
                    ],
                  ].map(([label, val]) => (
                    <div
                      key={label}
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
                          fontSize: 12.5,
                          fontWeight: 600,
                          color: "var(--text-primary)",
                          marginTop: 2,
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                        }}
                      >
                        {val}
                      </div>
                    </div>
                  ))}
                </div>

                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  {activeGeoTiff.validationChecks.map((chk) => (
                    <div
                      key={chk.label}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 10,
                        padding: "8px 12px",
                        borderRadius: 9,
                        background: "rgba(15, 34, 61, 0.4)",
                        border: "1px solid var(--border-subtle)",
                      }}
                    >
                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        {chk.severity === "pass" && <CheckCircle2 size={15} color="var(--emerald)" />}
                        {chk.severity === "warn" && <AlertTriangle size={15} color="var(--amber)" />}
                        {chk.severity === "fail" && <XCircle size={15} color="var(--coral)" />}
                        <span style={{ fontSize: 12.5, fontWeight: 600 }}>{chk.label}</span>
                      </div>
                      <span className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                        {chk.detail}
                      </span>
                    </div>
                  ))}
                </div>

                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 14,
                    flexWrap: "wrap",
                    paddingTop: 6,
                    borderTop: "1px solid var(--border-subtle)",
                  }}
                >
                  <label style={{ display: "flex", alignItems: "center", gap: 10, fontSize: 12.5 }}>
                    <span>Sigmoid Threshold:</span>
                    <input
                      type="range"
                      min={0.1}
                      max={0.9}
                      step={0.05}
                      value={threshold}
                      onChange={(e) => setThreshold(Number(e.target.value))}
                    />
                    <span className="mono" style={{ color: "var(--cyan)", fontWeight: 600 }}>
                      {threshold.toFixed(2)}
                    </span>
                  </label>

                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={!activeGeoTiff.isValidForPipeline || runningInference}
                    onClick={() => void handleRunGeoTiff()}
                  >
                    {runningInference ? "Running Pipeline..." : "Proceed to Detection Results"}
                    <ArrowRight size={15} />
                  </button>
                </div>
              </>
            )}

            {!backendStatus.checkpointAvailable && (
              <div className="callout callout-cyan" style={{ marginTop: "auto" }}>
                <Info size={17} style={{ flexShrink: 0, marginTop: 2 }} />
                <div style={{ fontSize: 12 }}>
                  <strong>GeoTIFF Checkpoint Status:</strong> No trained binary{" "}
                  <span className="mono">model.pt</span> is connected. GeoTIFF validation &amp; GIS
                  footprint mapping work locally; for live AI predictions right now, try{" "}
                  <strong>OSD Image Mode</strong> where{" "}
                  <span className="mono">runs/osd_5class_baseline/best_model.pt</span> is ready!
                </div>
              </div>
            )}
          </div>
        </div>
      ) : (
        /* OSD IMAGE MODE (5-Class + Phase 4 Calibration + Human Review) */
        <div className="grid-2">
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div className="card-header" style={{ marginBottom: 0 }}>
              <div>
                <h2 className="card-title">1. OSD SAR Image Input (.jpg / .png)</h2>
                <p className="card-subtitle">
                  Supports 5-class segmentation: Sea, Oil Spill, Look-alike, Ship, and Land
                </p>
              </div>
              <span className="badge badge-emerald">5-Class + Review</span>
            </div>

            <div
              className={`dropzone ${dragging ? "dragging" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
              onClick={() => osdInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") osdInputRef.current?.click();
              }}
            >
              <input
                ref={osdInputRef}
                type="file"
                accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                style={{ display: "none" }}
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void handleOsdFile(file);
                }}
              />
              <UploadCloud size={36} color="var(--cyan)" style={{ marginBottom: 10 }} />
              <div style={{ fontSize: 15, fontWeight: 600 }}>
                {loadingPrimary
                  ? "Reading SAR image..."
                  : "Drop OSD SAR Image (.jpg / .jpeg / .png) here"}
              </div>
              <p style={{ margin: "6px 0 0", fontSize: 12.5, color: "var(--text-secondary)" }}>
                e.g. from <span className="mono">data/raw/osd/test/images/</span> (650×1250 px)
              </p>
            </div>

            {sampleList.length > 0 && (
              <div
                style={{
                  padding: 12,
                  borderRadius: 12,
                  background: "rgba(15, 34, 61, 0.45)",
                  border: "1px solid var(--border-subtle)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 10,
                }}
              >
                <div style={{ fontSize: 12.5, fontWeight: 600 }}>
                  Quick Load from Local OSD Test Set (<span className="mono">data/raw/osd/test</span>)
                </div>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                  <select
                    value={selectedSample}
                    onChange={(e) => setSelectedSample(e.target.value)}
                    style={{
                      background: "var(--bg-deep)",
                      border: "1px solid var(--border-subtle)",
                      color: "var(--text-primary)",
                      borderRadius: 8,
                      padding: "7px 10px",
                      fontSize: 12.5,
                    }}
                  >
                    {sampleList.map((name) => (
                      <option key={name} value={name}>
                        {name}
                      </option>
                    ))}
                  </select>
                  <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
                    <input
                      type="checkbox"
                      checked={includeSampleGt}
                      onChange={(e) => setIncludeSampleGt(e.target.checked)}
                    />
                    Include labels_1D mask
                  </label>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    disabled={loadingPrimary}
                    onClick={() => void handleLoadBuiltInOsdSample()}
                  >
                    Load Test Sample
                  </button>
                </div>
              </div>
            )}

            {primaryError && (
              <div className="callout callout-coral">
                <XCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <strong>OSD Input Error</strong>
                  <div style={{ fontSize: 12.5, marginTop: 2 }}>{primaryError}</div>
                </div>
              </div>
            )}

            {/* Optional 1-D Ground Truth Mask */}
            <div
              style={{
                padding: 14,
                borderRadius: 12,
                background: "rgba(15, 34, 61, 0.48)",
                border: "1px solid var(--border-subtle)",
                display: "flex",
                flexDirection: "column",
                gap: 8,
              }}
            >
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                <div>
                  <div style={{ fontSize: 13.5, fontWeight: 600 }}>
                    2. Optional OSD 1-D Ground-Truth Mask (.png)
                  </div>
                  <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                    Attach from <span className="mono">labels_1D/</span> (IDs 0–4) to compute 5-class IoU &amp; F1.
                  </div>
                </div>
                <input
                  ref={osdGtInputRef}
                  type="file"
                  accept=".png,image/png"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) void handleOsdGtFile(file);
                  }}
                />
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={!activeOsdImage || loadingGt}
                  onClick={() => osdGtInputRef.current?.click()}
                >
                  {loadingGt ? "Checking..." : osdGroundTruth ? "Replace PNG" : "Attach 1-D PNG"}
                </button>
              </div>
              {gtError && (
                <div className="callout callout-amber" style={{ padding: "8px 12px", fontSize: 12 }}>
                  <ShieldAlert size={15} />
                  <span>{gtError}</span>
                </div>
              )}
              {osdGroundTruth && (
                <div className="callout callout-emerald" style={{ padding: "8px 12px", fontSize: 12 }}>
                  <CheckCircle2 size={15} />
                  <span>
                    Attached: <span className="mono">{osdGroundTruth.fileName}</span> ({osdGroundTruth.width}×{osdGroundTruth.height})
                  </span>
                </div>
              )}
            </div>
          </div>

          {/* OSD Inspection & Run Card */}
          <div className="card" style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <div className="card-header" style={{ marginBottom: 0 }}>
              <div>
                <h2 className="card-title">OSD Image Inspection &amp; Model Readiness</h2>
                <p className="card-subtitle">
                  Uses <span className="mono">OsdUNet(in_channels=1, num_classes=5)</span> + Phase 4 calibration
                </p>
              </div>
              {activeOsdImage && <span className="badge badge-emerald">Ready</span>}
            </div>

            {!activeOsdImage ? (
              <div
                style={{
                  flex: 1,
                  minHeight: 240,
                  display: "grid",
                  placeItems: "center",
                  borderRadius: 12,
                  border: "1px dashed var(--border-subtle)",
                  color: "var(--text-muted)",
                  textAlign: "center",
                  padding: 24,
                }}
              >
                <div>
                  <ImageIcon size={32} style={{ marginBottom: 8, opacity: 0.7 }} />
                  <div style={{ fontSize: 13.5, color: "var(--text-secondary)" }}>
                    No OSD image loaded yet
                  </div>
                  <div style={{ fontSize: 12, marginTop: 4 }}>
                    Drop any <span className="mono">.jpg / .png</span> image or load a sample from the
                    untouched test folder.
                  </div>
                </div>
              </div>
            ) : (
              <>
                <div
                  style={{
                    borderRadius: 12,
                    overflow: "hidden",
                    border: "1px solid var(--border-subtle)",
                    background: "#030811",
                    maxHeight: 210,
                    display: "grid",
                    placeItems: "center",
                  }}
                >
                  <img
                    src={activeOsdImage.previewUrl}
                    alt={activeOsdImage.fileName}
                    style={{ maxWidth: "100%", maxHeight: 205, objectFit: "contain" }}
                  />
                </div>

                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
                    gap: 10,
                  }}
                >
                  {[
                    ["Filename", activeOsdImage.fileName],
                    ["Dimensions", `${activeOsdImage.height} × ${activeOsdImage.width} px`],
                    [
                      "Channel Inspection",
                      activeOsdImage.channelsIdentical
                        ? "Identical RGB → 1-ch grayscale"
                        : "RGB averaged → 1-ch",
                    ],
                    [
                      "Calibrated Checkpoint",
                      backendStatus.osdCheckpointAvailable
                        ? `${backendStatus.activeOsdCheckpoint} (T=${backendStatus.osdCalibrationTemp?.toFixed(3) ?? "1.000"})`
                        : "Not connected",
                    ],
                  ].map(([label, val]) => (
                    <div
                      key={label}
                      style={{
                        padding: "10px 12px",
                        borderRadius: 10,
                        background: "rgba(3, 8, 17, 0.7)",
                        border: "1px solid var(--border-subtle)",
                      }}
                    >
                      <div style={{ fontSize: 11, color: "var(--text-muted)" }}>{label}</div>
                      <div className="mono" style={{ fontSize: 12, fontWeight: 600, marginTop: 2 }}>
                        {val}
                      </div>
                    </div>
                  ))}
                </div>

                <div className="callout callout-cyan" style={{ padding: "10px 12px", fontSize: 12 }}>
                  <Info size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong>Image-Only Mode:</strong> JPG/PNG files contain no geographic CRS or
                    coordinates. Results include 5-class segmentation, confidence/uncertainty maps, and
                    human-review routing—no fake GIS polygons.
                  </div>
                </div>

                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={!backendStatus.osdCheckpointAvailable || runningInference}
                  onClick={() => void handleRunOsd()}
                >
                  {runningInference
                    ? "Running 5-Class U-Net & Calibration..."
                    : "Run 5-Class U-Net + Confidence Analysis"}
                  <ArrowRight size={15} />
                </button>
              </>
            )}

            {!backendStatus.osdCheckpointAvailable && (
              <div className="callout callout-amber">
                <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
                <div style={{ fontSize: 12 }}>
                  <strong>Backend PyTorch Required for Live OSD Inference:</strong> Start{" "}
                  <span className="mono">server.py</span> using Python 3.13 (where{" "}
                  <span className="mono">torch</span> &amp; <span className="mono">Pillow</span> are
                  installed) with <span className="mono">runs/osd_5class_baseline/best_model.pt</span>.
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
