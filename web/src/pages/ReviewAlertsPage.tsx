import {
  AlertTriangle,
  BellRing,
  CheckCircle2,
  Eye,
  Info,
  ShieldCheck,
  Upload,
  UserCheck,
} from "lucide-react";
import type {
  OsdInferenceResult,
  OsdPipelineSummary,
  PageId,
  ParsedOsdImage,
} from "../types";

interface ReviewAlertsPageProps {
  activeOsdImage: ParsedOsdImage | null;
  osdResult: OsdInferenceResult | null;
  osdSummary: OsdPipelineSummary;
  onNavigate: (page: PageId) => void;
}

export function ReviewAlertsPage({
  activeOsdImage,
  osdResult,
  osdSummary,
  onNavigate,
}: ReviewAlertsPageProps) {
  const cal = osdSummary.calibration;
  const triage = cal?.test_triage_summary;
  const decision = osdResult?.status === "completed" ? osdResult.reviewDecision : null;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {/* Active Session OSD Human-Review Decision */}
      {decision && activeOsdImage ? (
        <div
          className={`callout ${
            decision.review_status === "DEFER_HUMAN_REVIEW"
              ? "callout-amber"
              : decision.review_status === "AUTO_OIL_ALERT"
                ? "callout-cyan"
                : "callout-emerald"
          }`}
          style={{ justifyContent: "space-between", alignItems: "center", flexWrap: "wrap" }}
        >
          <div style={{ display: "flex", gap: 12, alignItems: "flex-start" }}>
            <BellRing size={19} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              <strong>
                Active Scene ({activeOsdImage.fileName}): {decision.review_status}
              </strong>
              <div style={{ fontSize: 12.5, marginTop: 3 }}>
                {decision.reasons.join(" ")} · Predicted Oil: {decision.predicted_oil_pixels.toLocaleString()} px ·
                Uncertain Oil: {decision.uncertain_oil_pixels.toLocaleString()} px · Mean Conf:{" "}
                {(decision.mean_oil_confidence * 100).toFixed(1)}% · Margin: {decision.mean_oil_margin.toFixed(3)}
              </div>
            </div>
          </div>
          <button className="btn btn-secondary" onClick={() => onNavigate("results")}>
            <Eye size={14} /> Inspect Confidence Map
          </button>
        </div>
      ) : (
        <div className="callout callout-cyan">
          <Info size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flex: 1, gap: 12, flexWrap: "wrap" }}>
            <div>
              <strong>Phase 4 Calibration &amp; Human Review Active (OSD Mode):</strong> Temperature
              scaling and selective human-review routing are live for OSD images. Upload an OSD
              image to inspect its live <span className="mono">AUTO_OIL_ALERT</span> vs{" "}
              <span className="mono">DEFER_HUMAN_REVIEW</span> decision.
            </div>
            <button className="btn btn-primary" onClick={() => onNavigate("upload")}>
              <Upload size={14} /> Upload OSD Image
            </button>
          </div>
        </div>
      )}

      {/* Phase 4 Calibration & Triage Summary from Validation-Fitted Temperature */}
      <div className="card">
        <div className="card-header">
          <div>
            <h1 className="card-title" style={{ fontSize: 18 }}>
              Phase 4 Calibration &amp; Selective Human-Review Triage
            </h1>
            <p className="card-subtitle">
              Temperature scaling fitted strictly on 150 validation images, evaluated on 110
              untouched OSD test samples (Sentinel-1 GeoTIFF binary calibration remains planned)
            </p>
          </div>
          <span className="badge badge-emerald">
            <CheckCircle2 size={12} /> OSD Phase 4 Implemented
          </span>
        </div>

        {cal ? (
          <>
            <div className="grid-4" style={{ marginBottom: 16 }}>
              <div className="card kpi-card" style={{ padding: 14 }}>
                <div className="kpi-top">
                  <span>Fitted Temperature (Val Only)</span>
                  <ShieldCheck size={15} color="var(--cyan)" />
                </div>
                <div className="kpi-value" style={{ fontSize: 22 }}>
                  T = {cal.temperature_scaling?.temperature.toFixed(4)}
                </div>
                <div className="kpi-meta">
                  Val ECE: {cal.validation_calibration?.before.ece.toFixed(4)} →{" "}
                  {cal.validation_calibration?.after.ece.toFixed(4)}
                </div>
              </div>

              <div className="card kpi-card" style={{ padding: 14 }}>
                <div className="kpi-top">
                  <span>Test Calibration (ECE)</span>
                  <CheckCircle2 size={15} color="var(--emerald)" />
                </div>
                <div className="kpi-value" style={{ fontSize: 22 }}>
                  {cal.test_calibration?.after.ece.toFixed(4)}
                </div>
                <div className="kpi-meta">
                  Before: {cal.test_calibration?.before.ece.toFixed(4)} · AURC:{" "}
                  {cal.test_risk_coverage?.aurc.toFixed(4)}
                </div>
              </div>

              <div className="card kpi-card" style={{ padding: 14 }}>
                <div className="kpi-top">
                  <span>Deferred to Human Review</span>
                  <UserCheck size={15} color="var(--amber)" />
                </div>
                <div className="kpi-value" style={{ fontSize: 22 }}>
                  {triage?.counts.DEFER_HUMAN_REVIEW ?? 0}
                  <span style={{ fontSize: 13, color: "var(--text-muted)" }}>
                    {" "}
                    / {triage?.total_test_scenes ?? 110}
                  </span>
                </div>
                <div className="kpi-meta">
                  Intercepted {triage?.deferred_false_alarm_scenes_without_gt_oil ?? 0} non-oil
                  false-alarm scenes
                </div>
              </div>

              <div className="card kpi-card" style={{ padding: 14 }}>
                <div className="kpi-top">
                  <span>Automatic Oil Alerts</span>
                  <BellRing size={15} color="var(--cyan)" />
                </div>
                <div className="kpi-value" style={{ fontSize: 22 }}>
                  {triage?.counts.AUTO_OIL_ALERT ?? 0}
                </div>
                <div className="kpi-meta">
                  {triage?.auto_alert_scenes_with_gt_oil ?? 0} with GT oil ·{" "}
                  {triage?.auto_alert_false_alarm_scenes_without_gt_oil ?? 0} false alarm
                </div>
              </div>
            </div>

            <div className="grid-2">
              {/* Review Policy Thresholds */}
              <div className="card" style={{ padding: 16 }}>
                <h2 className="card-title" style={{ marginBottom: 10 }}>
                  Human-Review Decision Policy
                </h2>
                <div style={{ display: "flex", flexDirection: "column", gap: 8, fontSize: 12.5 }}>
                  {[
                    [
                      "AUTO_OIL_ALERT",
                      "Oil pixels ≥ 250 AND calibrated mean confidence ≥ 0.70 AND Oil-vs-2nd-class margin ≥ 0.25.",
                      "badge-cyan",
                    ],
                    [
                      "DEFER_HUMAN_REVIEW",
                      "Low oil confidence (< 0.70), tight Oil/Look-alike margin (< 0.25), or ≥ 35% uncertain oil pixels.",
                      "badge-amber",
                    ],
                    [
                      "NO_OIL_ALERT",
                      "Predicted oil and ambiguous oil-candidate pixels both < 250.",
                      "badge-slate",
                    ],
                  ].map(([title, desc, cls]) => (
                    <div
                      key={title}
                      style={{
                        padding: "10px 12px",
                        borderRadius: 10,
                        background: "rgba(3, 8, 17, 0.7)",
                        border: "1px solid var(--border-subtle)",
                      }}
                    >
                      <span className={`badge ${cls} mono`} style={{ marginBottom: 4 }}>
                        {title}
                      </span>
                      <div style={{ color: "var(--text-secondary)", marginTop: 4 }}>{desc}</div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Risk-Coverage Table */}
              <div className="card" style={{ padding: 16 }}>
                <h2 className="card-title" style={{ marginBottom: 10 }}>
                  Selective Risk–Coverage Curve (110 Test Samples)
                </h2>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Coverage</th>
                        <th>Accuracy</th>
                        <th>Error Risk</th>
                        <th>Confidence Cutoff</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(cal.test_risk_coverage?.points ?? []).map((pt) => (
                        <tr key={pt.coverage}>
                          <td className="mono">{(pt.coverage * 100).toFixed(0)}%</td>
                          <td className="mono" style={{ color: "var(--emerald)" }}>
                            {(pt.accuracy * 100).toFixed(2)}%
                          </td>
                          <td className="mono" style={{ color: "var(--cyan)" }}>
                            {(pt.risk * 100).toFixed(2)}%
                          </td>
                          <td className="mono">{pt.confidence_cutoff.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </>
        ) : (
          <div className="callout callout-amber">
            <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              Start <span className="mono">server.py</span> with Python 3.13 to load live Phase 4
              calibration &amp; review metrics from{" "}
              <span className="mono">runs/osd_5class_baseline/phase4_calibration/</span>.
            </div>
          </div>
        )}
      </div>

      {/* Sample Test Triage Queue */}
      {cal?.scene_decisions && cal.scene_decisions.length > 0 && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Sample Test Triage Decisions (First 25 of 110 Scenes)</h2>
              <p className="card-subtitle">
                Measured decisions from <span className="mono">calibration_and_review.json</span>
              </p>
            </div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Sample ID</th>
                  <th>Decision</th>
                  <th>Pred Oil Px</th>
                  <th>Uncertain Oil Px</th>
                  <th>Oil Conf</th>
                  <th>Margin</th>
                  <th>GT Oil Px</th>
                </tr>
              </thead>
              <tbody>
                {cal.scene_decisions.map((d) => (
                  <tr key={d.sample_id}>
                    <td className="mono" style={{ fontWeight: 600, color: "var(--text-primary)" }}>
                      {d.sample_id}
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          d.review_status === "DEFER_HUMAN_REVIEW"
                            ? "badge-amber"
                            : d.review_status === "AUTO_OIL_ALERT"
                              ? "badge-cyan"
                              : "badge-slate"
                        }`}
                      >
                        {d.review_status}
                      </span>
                    </td>
                    <td className="mono">{d.predicted_oil_pixels.toLocaleString()}</td>
                    <td className="mono">{d.uncertain_oil_pixels.toLocaleString()}</td>
                    <td className="mono">{(d.mean_oil_confidence * 100).toFixed(1)}%</td>
                    <td className="mono">{d.mean_oil_margin.toFixed(3)}</td>
                    <td className="mono">{d.gt_oil_pixels.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
