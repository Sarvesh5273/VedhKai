import { useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Database,
  Image as ImageIcon,
  Layers,
  Radar,
  ShieldCheck,
  Upload,
} from "lucide-react";
import {
  AUDIT_SCENES,
  DATASET_METADATA,
  DOCUMENTED_HOLDOUT,
  RECENT_ACTIVITY,
} from "../data/repoSnapshot";
import type {
  BackendStatus,
  DetectionMode,
  OsdPipelineSummary,
  PageId,
  ParsedGeoTiff,
} from "../types";
import { WorkflowStepper } from "../components/WorkflowStepper";

interface DashboardPageProps {
  backendStatus: BackendStatus;
  osdSummary: OsdPipelineSummary;
  activeGeoTiff: ParsedGeoTiff | null;
  onModeChange: (mode: DetectionMode) => void;
  onNavigate: (page: PageId) => void;
}

export function DashboardPage({
  backendStatus,
  osdSummary,
  activeGeoTiff,
  onModeChange,
  onNavigate,
}: DashboardPageProps) {
  const [splitFilter, setSplitFilter] = useState<"all" | "train" | "val" | "test">("all");
  const [searchQuery, setSearchQuery] = useState("");

  const filteredScenes = useMemo(() => {
    return AUDIT_SCENES.filter((scene) => {
      const matchesSplit = splitFilter === "all" || scene.vedhkai_split === splitFilter;
      const matchesQuery =
        !searchQuery.trim() ||
        scene.scene_id.toLowerCase().includes(searchQuery.toLowerCase()) ||
        scene.date_group.includes(searchQuery.trim());
      return matchesSplit && matchesQuery;
    });
  }, [splitFilter, searchQuery]);

  const totalPixelsM = useMemo(() => {
    const sum = AUDIT_SCENES.reduce((acc, s) => acc + s.total_pixels, 0);
    return (sum / 1_000_000).toFixed(1);
  }, []);

  const totalOilPixelsM = useMemo(() => {
    const sum = AUDIT_SCENES.reduce((acc, s) => acc + s.oil_pixels, 0);
    return (sum / 1_000_000).toFixed(2);
  }, []);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Top Banner */}
      <div
        className="card"
        style={{
          background:
            "linear-gradient(125deg, rgba(11, 37, 69, 0.92), rgba(7, 18, 34, 0.98) 62%, rgba(6, 182, 212, 0.14))",
          borderColor: "var(--border-strong)",
        }}
      >
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 16,
          }}
        >
          <div style={{ maxWidth: 740 }}>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
              <span className="badge badge-emerald">
                <CheckCircle2 size={12} /> Dual-Mode Pipeline Active
              </span>
              <span className="badge badge-cyan">Sentinel-1 GeoTIFF · EPSG:32616</span>
              <span className="badge badge-emerald">
                OSD 5-Class + Phase 4 Review ({osdSummary.available ? "Ready" : "1,112 Samples"})
              </span>
            </div>
            <h1 style={{ margin: 0, fontSize: 22, fontWeight: 700, letterSpacing: "-0.02em" }}>
              VedhKai Ocean Observation Console
            </h1>
            <p style={{ margin: "6px 0 0", fontSize: 13.5, color: "var(--text-secondary)", lineHeight: 1.55 }}>
              Supports both georeferenced Sentinel-1 GeoTIFF binary segmentation with React-Leaflet
              GIS mapping and 5-class OSD image segmentation (Sea, Oil, Look-alike, Ship, Land)
              with validation-fitted temperature calibration and human-review deferral.
            </p>
          </div>
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
            <button
              className="btn btn-primary"
              onClick={() => {
                onModeChange("geotiff");
                onNavigate("upload");
              }}
            >
              <Upload size={15} />
              Upload SAR GeoTIFF
            </button>
            <button
              className="btn btn-secondary"
              onClick={() => {
                onModeChange("osd");
                onNavigate("upload");
              }}
            >
              <ImageIcon size={15} />
              OSD 5-Class Mode (.jpg/.png)
            </button>
            <button className="btn btn-secondary" onClick={() => onNavigate("performance")}>
              <Activity size={15} />
              Performance
            </button>
          </div>
        </div>

        <div style={{ marginTop: 18 }}>
          <WorkflowStepper />
        </div>
      </div>

      {/* KPI Row */}
      <div className="grid-4">
        <div className="card kpi-card">
          <div className="kpi-top">
            <span>Audited SAR Scenes</span>
            <Database size={16} color="var(--cyan)" />
          </div>
          <div className="kpi-value">
            {DATASET_METADATA.observedScenes}
            <span style={{ fontSize: 14, color: "var(--text-muted)", fontWeight: 500 }}>
              {" "}
              / {DATASET_METADATA.advertisedScenes}
            </span>
          </div>
          <div className="kpi-meta">
            Zenodo 4672426 · 2 advertised pairs missing/corrupted
          </div>
        </div>

        <div className="card kpi-card">
          <div className="kpi-top">
            <span>Class Imbalance (Oil Pixels)</span>
            <Layers size={16} color="var(--amber)" />
          </div>
          <div className="kpi-value">2.13%</div>
          <div className="kpi-meta">
            {totalOilPixelsM}M oil / {totalPixelsM}M total pixels (0.29%–7.18% per scene)
          </div>
        </div>

        <div className="card kpi-card">
          <div className="kpi-top">
            <span>Models &amp; Checkpoints</span>
            <Radar size={16} color="var(--emerald)" />
          </div>
          <div className="kpi-value" style={{ fontSize: 20, paddingTop: 4 }}>
            {backendStatus.osdCheckpointAvailable ? "OSD 5-Class Ready" : "3-Level U-Net"}
          </div>
          <div className="kpi-meta">
            {backendStatus.osdCheckpointAvailable
              ? `OSD: ${backendStatus.activeOsdCheckpoint} (T=${backendStatus.osdCalibrationTemp?.toFixed(3) ?? "1.0"}) · GeoTIFF: ${backendStatus.checkpointAvailable ? backendStatus.activeCheckpoint : "no model.pt"}`
              : "GeoTIFF model.pt not loaded · OSD best_model.pt requires server.py"}
          </div>
        </div>

        <div className="card kpi-card">
          <div className="kpi-top">
            <span>Holdout Benchmark (2018_12_31_b)</span>
            <ShieldCheck size={16} color="var(--cyan)" />
          </div>
          <div className="kpi-value">{DOCUMENTED_HOLDOUT.model.iou.toFixed(3)} IoU</div>
          <div className="kpi-meta">
            Recall {(DOCUMENTED_HOLDOUT.model.recall * 100).toFixed(1)}% · Precision{" "}
            {(DOCUMENTED_HOLDOUT.model.precision * 100).toFixed(1)}% (96 tiles)
          </div>
        </div>
      </div>

      {/* Oil Coverage Chart + Recent Activity */}
      <div className="grid-2-1">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Oil Coverage Across 21 Audited Scenes (% of Pixels)</h2>
              <p className="card-subtitle">
                Exact percentages from <span className="mono">data/audit.json</span> · color-coded by
                VedhKai date-disjoint split
              </p>
            </div>
            <div style={{ display: "flex", gap: 8, fontSize: 11 }}>
              <span className="badge badge-cyan">Train (18)</span>
              <span className="badge badge-emerald">Val (2)</span>
              <span className="badge badge-coral">Test (1)</span>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div
              style={{
                display: "flex",
                alignItems: "flex-end",
                gap: 6,
                height: 185,
                padding: "16px 8px 6px",
                borderRadius: 12,
                background: "rgba(3, 8, 17, 0.7)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              {AUDIT_SCENES.map((scene) => {
                const heightPct = Math.max(4, (scene.oil_pct / 7.5) * 100);
                const barColor =
                  scene.vedhkai_split === "test"
                    ? "var(--coral)"
                    : scene.vedhkai_split === "val"
                      ? "var(--emerald)"
                      : "var(--cyan)";
                return (
                  <div
                    key={scene.scene_id}
                    title={`${scene.scene_id} (${scene.vedhkai_split}): ${scene.oil_pct}% oil (${scene.oil_pixels.toLocaleString()} px)`}
                    style={{
                      flex: 1,
                      display: "flex",
                      flexDirection: "column",
                      alignItems: "center",
                      justifyContent: "flex-end",
                      height: "100%",
                      gap: 4,
                    }}
                  >
                    <span style={{ fontSize: 9.5, color: "var(--text-muted)" }} className="mono">
                      {scene.oil_pct.toFixed(1)}
                    </span>
                    <div
                      style={{
                        width: "100%",
                        maxWidth: 24,
                        height: `${heightPct}%`,
                        background: barColor,
                        borderRadius: "4px 4px 2px 2px",
                        opacity: 0.9,
                        boxShadow: `0 0 10px ${barColor}33`,
                      }}
                    />
                  </div>
                );
              })}
            </div>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                fontSize: 11,
                color: "var(--text-muted)",
              }}
            >
              <span>Extreme class imbalance makes raw accuracy misleading (97.9% all-water baseline).</span>
              <span className="mono">Max: 7.18% (2018_12_19_f_)</span>
            </div>
          </div>
        </div>

        {/* Recent Activity & Safety Guards */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Recent Repository Activity</h2>
              <p className="card-subtitle">Verified milestones and active research blockers</p>
            </div>
            {activeGeoTiff && (
              <button className="btn btn-secondary" onClick={() => onNavigate("results")}>
                Active File
              </button>
            )}
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {RECENT_ACTIVITY.map((item) => (
              <div
                key={item.id}
                style={{
                  padding: "10px 12px",
                  borderRadius: 10,
                  background: "rgba(15, 34, 61, 0.45)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                  <span style={{ fontSize: 13, fontWeight: 600, color: "var(--text-primary)" }}>
                    {item.title}
                  </span>
                  <span
                    className={`badge ${item.status === "verified" ? "badge-emerald" : "badge-amber"}`}
                  >
                    {item.status === "verified" ? "Verified" : "Blocked"}
                  </span>
                </div>
                <p style={{ margin: "4px 0 4px", fontSize: 12, color: "var(--text-secondary)" }}>
                  {item.detail}
                </p>
                <span className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                  {item.source}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Three Pipeline Guards */}
      <div className="grid-3">
        <div className="callout callout-coral">
          <ShieldCheck size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Guard 1 · Date-Leakage Prevention</strong>
            <div style={{ fontSize: 12, marginTop: 3, opacity: 0.9 }}>
              Supplied Zenodo split shares 3 dates (20181219, 20200224, 20200319).{" "}
              <span className="mono">split_scenes()</span> enforces strict date-disjoint partitions.
            </div>
          </div>
        </div>
        <div className="callout callout-amber">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Guard 2 · Unverified Zero-Nodata</strong>
            <div style={{ fontSize: 12, marginTop: 3, opacity: 0.9 }}>
              Masks have <span className="mono">nodata = 0.0</span>. Pipeline refuses silent background
              assumptions without explicit <span className="mono">--assume-zero-background</span>.
            </div>
          </div>
        </div>
        <div className="callout callout-emerald">
          <CheckCircle2 size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Guard 3 · Masked Metric Integrity</strong>
            <div style={{ fontSize: 12, marginTop: 3, opacity: 0.9 }}>
              Edge padding, NaNs, and nodata pixels are excluded from loss and confusion counts.
            </div>
          </div>
        </div>
      </div>

      {/* 21 Scenes Audit Table */}
      <div className="card">
        <div className="card-header" style={{ flexWrap: "wrap" }}>
          <div>
            <h2 className="card-title">21 Audited Sentinel-1 VV Scenes (data/audit.json)</h2>
            <p className="card-subtitle">
              Gulf of Mexico · 10m resolution · float32 dB · SHA-256 checksummed
            </p>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter scene ID or date..."
              style={{
                background: "var(--bg-deep)",
                border: "1px solid var(--border-subtle)",
                color: "var(--text-primary)",
                borderRadius: 8,
                padding: "7px 11px",
                fontSize: 12.5,
                outline: "none",
              }}
            />
            {(["all", "train", "val", "test"] as const).map((key) => (
              <button
                key={key}
                className={splitFilter === key ? "btn btn-primary" : "btn btn-secondary"}
                style={{ padding: "6px 11px", fontSize: 12 }}
                onClick={() => setSplitFilter(key)}
              >
                {key === "all" ? "All (21)" : key.toUpperCase()}
              </button>
            ))}
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Scene ID</th>
                <th>Date Group</th>
                <th>VedhKai Split</th>
                <th>Dimensions (H×W)</th>
                <th>Oil Pixels</th>
                <th>Oil %</th>
                <th>VV Backscatter (p1 / p50 / p99 dB)</th>
                <th>CRS</th>
                <th>SHA-256</th>
              </tr>
            </thead>
            <tbody>
              {filteredScenes.map((scene) => (
                <tr key={scene.scene_id}>
                  <td className="mono" style={{ color: "var(--text-primary)", fontWeight: 600 }}>
                    {scene.scene_id}
                  </td>
                  <td className="mono">{scene.date_group}</td>
                  <td>
                    <span
                      className={`badge ${
                        scene.vedhkai_split === "test"
                          ? "badge-coral"
                          : scene.vedhkai_split === "val"
                            ? "badge-emerald"
                            : "badge-cyan"
                      }`}
                    >
                      {scene.vedhkai_split}
                    </span>
                  </td>
                  <td className="mono">
                    {scene.shape[0]} × {scene.shape[1]}
                  </td>
                  <td className="mono">{scene.oil_pixels.toLocaleString()}</td>
                  <td className="mono" style={{ color: "var(--cyan)", fontWeight: 600 }}>
                    {scene.oil_pct.toFixed(2)}%
                  </td>
                  <td className="mono">
                    {scene.p1_db} / {scene.p50_db} / {scene.p99_db}
                  </td>
                  <td className="mono">{scene.crs}</td>
                  <td className="mono" style={{ color: "var(--text-muted)" }}>
                    {scene.image_sha256_prefix}…
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
