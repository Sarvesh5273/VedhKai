import { useEffect, useState } from "react";
import {
  Activity,
  BellRing,
  LayoutDashboard,
  Layers,
  Map as MapIcon,
  Menu,
  Radar,
  Upload,
  X,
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
} from "./types";
import { fetchBackendStatus, fetchOsdSummary } from "./utils/api";
import { DashboardPage } from "./pages/DashboardPage";
import { UploadPage } from "./pages/UploadPage";
import { ResultsPage } from "./pages/ResultsPage";
import { PerformancePage } from "./pages/PerformancePage";
import { GisMapPage } from "./pages/GisMapPage";
import { ReviewAlertsPage } from "./pages/ReviewAlertsPage";

interface NavConfig {
  id: PageId;
  label: string;
  icon: typeof LayoutDashboard;
  badgeText: string;
}

const NAV_ITEMS: NavConfig[] = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard, badgeText: "Live" },
  { id: "upload", label: "Upload SAR Image", icon: Upload, badgeText: "Dual" },
  { id: "results", label: "Detection Results", icon: Layers, badgeText: "Outputs" },
  { id: "performance", label: "Model Performance", icon: Activity, badgeText: "Metrics" },
  { id: "gis", label: "GIS Map", icon: MapIcon, badgeText: "GeoTIFF" },
  { id: "review", label: "Alerts & Review", icon: BellRing, badgeText: "OSD Live" },
];

export function App() {
  const [activePage, setActivePage] = useState<PageId>("dashboard");
  const [detectionMode, setDetectionMode] = useState<DetectionMode>("geotiff");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  // GeoTIFF mode state
  const [activeGeoTiff, setActiveGeoTiff] = useState<ParsedGeoTiff | null>(null);
  const [groundTruth, setGroundTruth] = useState<GroundTruthMask | null>(null);
  const [inferenceResult, setInferenceResult] = useState<InferenceResult | null>(null);

  // OSD Image mode state
  const [activeOsdImage, setActiveOsdImage] = useState<ParsedOsdImage | null>(null);
  const [osdGroundTruth, setOsdGroundTruth] = useState<OsdGroundTruthMask | null>(null);
  const [osdResult, setOsdResult] = useState<OsdInferenceResult | null>(null);

  const [osdSummary, setOsdSummary] = useState<OsdPipelineSummary>({ available: false });
  const [backendStatus, setBackendStatus] = useState<BackendStatus>({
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
  });

  useEffect(() => {
    void fetchBackendStatus().then(setBackendStatus);
    void fetchOsdSummary().then(setOsdSummary);
  }, []);

  const navigate = (page: PageId) => {
    setActivePage(page);
    setSidebarOpen(false);
  };

  const currentNav = NAV_ITEMS.find((n) => n.id === activePage) ?? NAV_ITEMS[0];
  const anyCheckpointReady =
    backendStatus.checkpointAvailable || Boolean(backendStatus.osdCheckpointAvailable);

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
        <div className="brand">
          <div className="brand-mark">
            <Radar size={20} />
          </div>
          <div style={{ minWidth: 0, flex: 1 }}>
            <div className="brand-title">
              VedhKai <span style={{ fontSize: 12, color: "var(--cyan)", fontWeight: 500 }}>वेध·海</span>
            </div>
            <div className="brand-sub">SAR Oil-Spill AI Console</div>
          </div>
          <button
            className="mobile-menu-btn"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close menu"
          >
            <X size={16} />
          </button>
        </div>

        <div className="nav-section-label">Navigation</div>
        <nav className="nav-list" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                className={`nav-item ${activePage === item.id ? "active" : ""}`}
                onClick={() => navigate(item.id)}
              >
                <span className="nav-item-left">
                  <Icon size={16} color={activePage === item.id ? "var(--cyan)" : "currentColor"} />
                  <span>{item.label}</span>
                </span>
                <span className="badge badge-cyan" style={{ fontSize: 10 }}>
                  {item.badgeText}
                </span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 6 }}>
            <span style={{ fontWeight: 600, color: "var(--text-primary)" }}>Inference Bridge</span>
            <span
              className={`badge ${
                anyCheckpointReady
                  ? "badge-emerald"
                  : backendStatus.connected
                    ? "badge-amber"
                    : "badge-slate"
              }`}
              style={{ fontSize: 10 }}
            >
              {anyCheckpointReady
                ? "Ready"
                : backendStatus.connected
                  ? "No Checkpoints"
                  : "Client Mode"}
            </span>
          </div>
          <div style={{ fontSize: 11, color: "var(--text-muted)", lineHeight: 1.5 }}>
            <div>
              GeoTIFF:{" "}
              <span className="mono">
                {backendStatus.checkpointAvailable ? backendStatus.activeCheckpoint : "no model.pt"}
              </span>
            </div>
            <div>
              OSD 5-Class:{" "}
              <span className="mono">
                {backendStatus.osdCheckpointAvailable
                  ? backendStatus.activeOsdCheckpoint
                  : "no best_model.pt"}
              </span>
            </div>
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation menu"
            >
              <Menu size={18} />
            </button>
            <div>
              <div style={{ fontSize: 15, fontWeight: 600 }}>{currentNav.label}</div>
              <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                {detectionMode === "geotiff"
                  ? "Sentinel-1 GeoTIFF Mode: Binary Oil U-Net + React-Leaflet GIS"
                  : "OSD Image Mode: 5-Class U-Net + Phase 4 Calibration & Human Review"}
              </div>
            </div>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            {detectionMode === "geotiff" && activeGeoTiff && (
              <span className="badge badge-emerald mono">
                GeoTIFF: {activeGeoTiff.fileName} ({activeGeoTiff.height}×{activeGeoTiff.width})
              </span>
            )}
            {detectionMode === "osd" && activeOsdImage && (
              <span className="badge badge-emerald mono">
                OSD: {activeOsdImage.fileName} ({activeOsdImage.height}×{activeOsdImage.width})
              </span>
            )}
            <span className={`badge ${detectionMode === "geotiff" ? "badge-cyan" : "badge-emerald"}`}>
              {detectionMode === "geotiff" ? "GeoTIFF Mode" : "OSD 5-Class Mode"}
            </span>
          </div>
        </header>

        <main className="page-content">
          {activePage === "dashboard" && (
            <DashboardPage
              backendStatus={backendStatus}
              osdSummary={osdSummary}
              activeGeoTiff={activeGeoTiff}
              onModeChange={setDetectionMode}
              onNavigate={navigate}
            />
          )}
          {activePage === "upload" && (
            <UploadPage
              mode={detectionMode}
              onModeChange={setDetectionMode}
              backendStatus={backendStatus}
              osdSummary={osdSummary}
              activeGeoTiff={activeGeoTiff}
              groundTruth={groundTruth}
              activeOsdImage={activeOsdImage}
              osdGroundTruth={osdGroundTruth}
              onGeoTiffParsed={(parsed) => {
                setActiveGeoTiff(parsed);
                setInferenceResult(null);
              }}
              onGroundTruthParsed={setGroundTruth}
              onOsdImageParsed={(parsed) => {
                setActiveOsdImage(parsed);
                setOsdResult(null);
              }}
              onOsdGroundTruthParsed={setOsdGroundTruth}
              onInferenceComplete={setInferenceResult}
              onOsdInferenceComplete={setOsdResult}
              onNavigate={navigate}
            />
          )}
          {activePage === "results" && (
            <ResultsPage
              mode={detectionMode}
              activeGeoTiff={activeGeoTiff}
              groundTruth={groundTruth}
              inferenceResult={inferenceResult}
              activeOsdImage={activeOsdImage}
              osdResult={osdResult}
              onNavigate={navigate}
            />
          )}
          {activePage === "performance" && <PerformancePage osdSummary={osdSummary} />}
          {activePage === "gis" && (
            <GisMapPage
              mode={detectionMode}
              activeGeoTiff={activeGeoTiff}
              activeOsdImage={activeOsdImage}
              groundTruth={groundTruth}
              inferenceResult={inferenceResult}
              onModeChange={setDetectionMode}
              onNavigate={navigate}
            />
          )}
          {activePage === "review" && (
            <ReviewAlertsPage
              activeOsdImage={activeOsdImage}
              osdResult={osdResult}
              osdSummary={osdSummary}
              onNavigate={navigate}
            />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
