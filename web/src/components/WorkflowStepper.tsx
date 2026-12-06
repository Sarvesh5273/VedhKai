import { CheckCircle2, Clock, AlertTriangle, ArrowRight } from "lucide-react";

export type StepState = "done" | "active" | "pending" | "blocked";

export interface WorkflowStepItem {
  label: string;
  detail: string;
  state: StepState;
}

interface WorkflowStepperProps {
  steps?: WorkflowStepItem[];
}

const DEFAULT_STEPS: WorkflowStepItem[] = [
  { label: "1. SAR GeoTIFF", detail: "Sentinel-1 VV float32 dB", state: "done" },
  { label: "2. Validation", detail: "1-band, CRS, nodata guard", state: "done" },
  { label: "3. Normalization", detail: "p1=-31.0, p99=-19.0 dB", state: "done" },
  { label: "4. 128×128 Patches", detail: "Edge-clamped valid_mask", state: "done" },
  { label: "5. U-Net Prediction", detail: "3-level CPU deterministic", state: "active" },
  { label: "6. Oil-Spill Mask", detail: "Sigmoid ≥ 0.5 threshold", state: "pending" },
  { label: "7. Results", detail: "Overlay & masked IoU/F1", state: "pending" },
];

export function WorkflowStepper({ steps = DEFAULT_STEPS }: WorkflowStepperProps) {
  return (
    <div className="pipeline-strip" role="list" aria-label="VedhKai SAR detection workflow">
      {steps.map((step, idx) => (
        <div
          key={step.label}
          className={`pipeline-step ${step.state}`}
          role="listitem"
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
            <span style={{ fontSize: 12, fontWeight: 600, color: "var(--text-primary)" }}>
              {step.label}
            </span>
            {step.state === "done" && <CheckCircle2 size={14} color="var(--emerald)" />}
            {step.state === "active" && <Clock size={14} color="var(--cyan)" />}
            {step.state === "blocked" && <AlertTriangle size={14} color="var(--amber)" />}
            {step.state === "pending" && idx < steps.length - 1 && (
              <ArrowRight size={13} color="var(--text-muted)" />
            )}
          </div>
          <span style={{ fontSize: 11, color: "var(--text-secondary)" }}>{step.detail}</span>
        </div>
      ))}
    </div>
  );
}
