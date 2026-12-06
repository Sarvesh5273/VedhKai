import { useEffect, useState } from "react";
import { Activity, AlertTriangle, CheckCircle2, Cpu, GitBranch } from "lucide-react";
import {
  DOCUMENTED_HOLDOUT,
  RESEARCH_ROADMAP,
  UNET_ARCHITECTURE,
} from "../data/repoSnapshot";
import type { OsdPipelineSummary } from "../types";

interface LocalRunSummary {
  name: string;
  pipeline?: string;
  epochs: number;
  base_channels: number;
  val_iou?: number;
  val_oil_iou?: number;
  val_precision?: number;
  val_recall?: number;
  val_f1?: number;
  test_evaluated: boolean;
}

export function PerformancePage({ osdSummary }: { osdSummary: OsdPipelineSummary }) {
  const [localRuns, setLocalRuns] = useState<LocalRunSummary[]>([]);

  useEffect(() => {
    fetch("/api/runs")
      .then((res) => (res.ok ? res.json() : { runs: [] }))
      .then((data) => setLocalRuns(data.runs ?? []))
      .catch(() => setLocalRuns([]));
  }, []);

  const metricRows = [
    { label: "IoU (Jaccard)", model: DOCUMENTED_HOLDOUT.model.iou, baseline: DOCUMENTED_HOLDOUT.allBackgroundBaseline.iou },
    { label: "Precision", model: DOCUMENTED_HOLDOUT.model.precision, baseline: 0 },
    { label: "Recall", model: DOCUMENTED_HOLDOUT.model.recall, baseline: DOCUMENTED_HOLDOUT.allBackgroundBaseline.recall },
    { label: "F1-Score", model: DOCUMENTED_HOLDOUT.model.f1, baseline: DOCUMENTED_HOLDOUT.allBackgroundBaseline.f1 },
    { label: "Accuracy (Context Only)", model: DOCUMENTED_HOLDOUT.model.accuracy, baseline: DOCUMENTED_HOLDOUT.allBackgroundBaseline.accuracy },
  ];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <div className="card">
        <div className="card-header">
          <div>
            <h1 className="card-title" style={{ fontSize: 19 }}>
              Model Performance &amp; Evaluation History
            </h1>
            <p className="card-subtitle">
              Documented holdout benchmark on <span className="mono">{DOCUMENTED_HOLDOUT.sceneId}</span>{" "}
              (seed {DOCUMENTED_HOLDOUT.seed}, {DOCUMENTED_HOLDOUT.tilesEvaluated} tiles) · No
              accuracy-only claims
            </p>
          </div>
          <span className="badge badge-emerald">
            <CheckCircle2 size={12} /> Verified in README.md &amp; eval_holdout.py
          </span>
        </div>

        <div className="grid-4">
          <MetricBox title="Holdout IoU" value={DOCUMENTED_HOLDOUT.model.iou.toFixed(3)} sub="Baseline: 0.000" highlight />
          <MetricBox title="Precision" value={DOCUMENTED_HOLDOUT.model.precision.toFixed(3)} sub="Over-predicts false alarms" />
          <MetricBox title="Recall" value={DOCUMENTED_HOLDOUT.model.recall.toFixed(3)} sub="Finds 92.5% of oil pixels" highlight />
          <MetricBox title="F1-Score" value={DOCUMENTED_HOLDOUT.model.f1.toFixed(3)} sub="Acc: 0.869 vs 0.996 trap" />
        </div>
      </div>

      {/* Model vs All-Background Comparison + Accuracy Trap Callout */}
      <div className="grid-2-1">
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Model vs. All-Background &ldquo;Accuracy Trap&rdquo;</h2>
              <p className="card-subtitle">
                {DOCUMENTED_HOLDOUT.scope}
              </p>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            {metricRows.map((row) => (
              <div key={row.label} style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5 }}>
                  <span style={{ fontWeight: 600 }}>{row.label}</span>
                  <span className="mono" style={{ color: "var(--text-secondary)" }}>
                    VedhKai: <strong style={{ color: "var(--cyan)" }}>{row.model.toFixed(3)}</strong>{" "}
                    · All-BG: {row.label.startsWith("Precision") ? "—" : row.baseline.toFixed(3)}
                  </span>
                </div>
                <div
                  style={{
                    height: 10,
                    borderRadius: 999,
                    background: "rgba(3, 8, 17, 0.85)",
                    border: "1px solid var(--border-subtle)",
                    overflow: "hidden",
                    position: "relative",
                  }}
                >
                  <div
                    style={{
                      width: `${Math.round(row.model * 100)}%`,
                      height: "100%",
                      background: row.label.startsWith("Accuracy")
                        ? "var(--text-muted)"
                        : "linear-gradient(90deg, var(--ocean-blue), var(--cyan))",
                    }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="callout callout-amber" style={{ marginTop: 18 }}>
            <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
            <div style={{ fontSize: 12.5 }}>
              <strong>Key Takeaway:</strong> The model detects real oil (<strong>92.5% recall</strong>)
              but over-predicts (<strong>36.5% precision</strong>). Meanwhile, an all-background model
              scores <strong>99.6% accuracy</strong> and <strong>0.000 IoU</strong>. Calibration and
              selective deferral (Phase 3) target those false positives.
            </div>
          </div>
        </div>

        {/* 3-Level U-Net Architecture */}
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">3-Level Deterministic U-Net</h2>
              <p className="card-subtitle">
                <span className="mono">src/model.py</span> · base_channels=8 · weighted BCE loss
              </p>
            </div>
            <Cpu size={18} color="var(--cyan)" />
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {UNET_ARCHITECTURE.map((layer) => (
              <div
                key={layer.stage}
                style={{
                  padding: "9px 12px",
                  borderRadius: 10,
                  background: "rgba(15, 34, 61, 0.48)",
                  border: "1px solid var(--border-subtle)",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: 8,
                }}
              >
                <div>
                  <div style={{ fontSize: 12.5, fontWeight: 600 }}>{layer.stage}</div>
                  <div style={{ fontSize: 11, color: "var(--text-muted)" }}>{layer.op}</div>
                </div>
                <div style={{ textAlign: "right" }}>
                  <div className="mono" style={{ fontSize: 12, color: "var(--cyan)" }}>
                    {layer.channels} ch
                  </div>
                  <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
                    {layer.resolution}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* OSD 5-Class Test Evaluation Summary */}
      {osdSummary.test_results && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                OSD 5-Class Baseline Evaluation (110 Untouched Test Samples)
              </h2>
              <p className="card-subtitle">
                Run: <span className="mono">{osdSummary.run_name}</span> · 5-Class mIoU:{" "}
                <span className="mono" style={{ color: "var(--cyan)", fontWeight: 700 }}>
                  {osdSummary.test_results.metrics.mean_iou.toFixed(4)}
                </span>{" "}
                · Pixel Acc: {osdSummary.test_results.metrics.pixel_accuracy.toFixed(4)}
              </p>
            </div>
            <span className="badge badge-cyan">OSD Baseline (Phase 3 Opt. Skipped)</span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Class</th>
                  <th>Support (px)</th>
                  <th>IoU</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1-Score</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(osdSummary.test_results.metrics.per_class).map(([cid, m]) => (
                  <tr key={cid}>
                    <td style={{ fontWeight: 600, color: "var(--text-primary)" }}>
                      {cid}: {m.name}
                    </td>
                    <td className="mono">{m.support.toLocaleString()}</td>
                    <td className="mono" style={{ color: "var(--cyan)", fontWeight: 600 }}>
                      {m.iou.toFixed(4)}
                    </td>
                    <td className="mono">{m.precision.toFixed(4)}</td>
                    <td className="mono">{m.recall.toFixed(4)}</td>
                    <td className="mono">{m.f1.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Evaluation History & Local Runs */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Logged Runs &amp; Research Roadmap</h2>
            <p className="card-subtitle">
              Shows documented repo runs plus any local <span className="mono">runs/*/results.json</span>{" "}
              detected by the backend
            </p>
          </div>
          <GitBranch size={17} color="var(--cyan)" />
        </div>

        <div className="table-wrap" style={{ marginBottom: 18 }}>
          <table>
            <thead>
              <tr>
                <th>Run ID</th>
                <th>Source</th>
                <th>Config</th>
                <th>IoU</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td className="mono" style={{ color: "var(--text-primary)", fontWeight: 600 }}>
                  holdout_2018_12_31_b
                </td>
                <td className="mono">README.md (Sec. 9)</td>
                <td className="mono">seed=42, base=8, ep=8, 96 tiles</td>
                <td className="mono" style={{ color: "var(--cyan)" }}>0.354</td>
                <td className="mono">0.365</td>
                <td className="mono">0.925</td>
                <td className="mono">0.523</td>
                <td><span className="badge badge-emerald">Documented</span></td>
              </tr>
              <tr>
                <td className="mono" style={{ color: "var(--text-primary)", fontWeight: 600 }}>
                  smoke_verified_a / b
                </td>
                <td className="mono">PLAN.md</td>
                <td className="mono">2 identical CPU runs</td>
                <td className="mono">—</td>
                <td className="mono">—</td>
                <td className="mono">—</td>
                <td className="mono">—</td>
                <td><span className="badge badge-emerald">Byte-Identical</span></td>
              </tr>
              {localRuns.map((r) => (
                <tr key={r.name}>
                  <td className="mono" style={{ color: "var(--text-primary)", fontWeight: 600 }}>
                    {r.name}
                  </td>
                  <td className="mono">runs/{r.name}/results.json</td>
                  <td className="mono">
                    base={r.base_channels}, ep={r.epochs}
                  </td>
                  <td className="mono">{r.val_iou?.toFixed(3) ?? "—"}</td>
                  <td className="mono">{r.val_precision?.toFixed(3) ?? "—"}</td>
                  <td className="mono">{r.val_recall?.toFixed(3) ?? "—"}</td>
                  <td className="mono">{r.val_f1?.toFixed(3) ?? "—"}</td>
                  <td>
                    <span className="badge badge-cyan">
                      {r.test_evaluated ? "Test Evaluated" : "Train/Val"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="grid-4">
          {RESEARCH_ROADMAP.map((item) => (
            <div
              key={item.phase}
              style={{
                padding: 14,
                borderRadius: 12,
                background: "rgba(15, 34, 61, 0.4)",
                border: "1px solid var(--border-subtle)",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                <span className="mono" style={{ fontSize: 11.5, color: "var(--cyan)", fontWeight: 600 }}>
                  {item.phase}
                </span>
                <span className={`badge ${item.status === "in_progress" ? "badge-amber" : "badge-slate"}`}>
                  {item.status === "in_progress" ? "Active / Blocked" : "Planned"}
                </span>
              </div>
              <div style={{ fontSize: 13.5, fontWeight: 600, marginBottom: 4 }}>{item.title}</div>
              <div style={{ fontSize: 12, color: "var(--text-secondary)", lineHeight: 1.45 }}>
                {item.summary}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

function MetricBox({
  title,
  value,
  sub,
  highlight = false,
}: {
  title: string;
  value: string;
  sub: string;
  highlight?: boolean;
}) {
  return (
    <div
      style={{
        padding: 14,
        borderRadius: 12,
        background: "rgba(3, 8, 17, 0.72)",
        border: `1px solid ${highlight ? "var(--border-strong)" : "var(--border-subtle)"}`,
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, color: "var(--text-secondary)" }}>
        <span>{title}</span>
        <Activity size={14} color={highlight ? "var(--cyan)" : "var(--text-muted)"} />
      </div>
      <div className="mono" style={{ fontSize: 26, fontWeight: 700, marginTop: 6, color: highlight ? "var(--cyan)" : "var(--text-primary)" }}>
        {value}
      </div>
      <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 4 }}>{sub}</div>
    </div>
  );
}
