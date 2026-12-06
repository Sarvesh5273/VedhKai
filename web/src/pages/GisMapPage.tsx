import { useEffect, useMemo, useState } from "react";
import { CircleMarker, GeoJSON, MapContainer, Popup, TileLayer, useMap } from "react-leaflet";
import type { LatLngBoundsExpression } from "leaflet";
import {
  AlertTriangle,
  Compass,
  Download,
  Info,
  Layers,
  Lock,
  MapPin,
  Maximize2,
  Upload,
} from "lucide-react";
import { AUDIT_SCENES } from "../data/repoSnapshot";
import type {
  DetectionMode,
  GeoJsonFeatureCollection,
  GroundTruthMask,
  InferenceResult,
  PageId,
  ParsedGeoTiff,
  ParsedOsdImage,
  SpillFeatureProperties,
} from "../types";
import {
  buildSceneFootprintGeoJson,
  calculateAreaKm2,
  utmToWgs84,
  vectorizeBinaryMaskToGeoJson,
} from "../utils/gisGeometry";

interface GisMapPageProps {
  mode: DetectionMode;
  activeGeoTiff: ParsedGeoTiff | null;
  activeOsdImage: ParsedOsdImage | null;
  groundTruth: GroundTruthMask | null;
  inferenceResult: InferenceResult | null;
  onModeChange: (mode: DetectionMode) => void;
  onNavigate: (page: PageId) => void;
}

type BasemapId = "esri_ocean" | "dark_osm" | "esri_imagery" | "osm";

const BASEMAPS: Record<
  BasemapId,
  { label: string; url: string; attribution: string; maxNativeZoom: number }
> = {
  dark_osm: {
    label: "Dark Ocean (OSM · No Key)",
    url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    attribution: "&copy; OpenStreetMap contributors",
    maxNativeZoom: 19,
  },
  esri_ocean: {
    label: "Ocean Bathymetry (Esri · No Key)",
    url: "https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}",
    attribution: "&copy; Esri, GEBCO, NOAA, Garmin",
    maxNativeZoom: 10,
  },
  esri_imagery: {
    label: "Satellite Imagery (Esri · No Key)",
    url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attribution: "&copy; Esri, Maxar, Earthstar Geographics",
    maxNativeZoom: 17,
  },
  osm: {
    label: "OpenStreetMap (No Key)",
    url: "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
    attribution: "&copy; OpenStreetMap contributors",
    maxNativeZoom: 19,
  },
};

function FitBoundsHelper({
  bounds,
  fitTrigger,
}: {
  bounds: LatLngBoundsExpression;
  fitTrigger: number;
}) {
  const map = useMap();
  useEffect(() => {
    map.fitBounds(bounds, { padding: [48, 48], maxZoom: 12 });
  }, [map, bounds, fitTrigger]);
  return null;
}

export function GisMapPage({
  mode,
  activeGeoTiff,
  activeOsdImage,
  groundTruth,
  inferenceResult,
  onModeChange,
  onNavigate,
}: GisMapPageProps) {
  const [basemap, setBasemap] = useState<BasemapId>("dark_osm");
  const [showAuditOrigins, setShowAuditOrigins] = useState(true);
  const [showGtLayer, setShowGtLayer] = useState(true);
  const [showRawJson, setShowRawJson] = useState(false);
  const [fitTrigger, setFitTrigger] = useState(0);

  const geoMeta = useMemo(
    () => inferenceResult?.gis?.metadata ?? activeGeoTiff?.geoMetadata ?? null,
    [inferenceResult, activeGeoTiff],
  );

  const hasPrediction = Boolean(
    inferenceResult?.status === "completed" && inferenceResult.gis?.spillGeoJson,
  );

  const sceneFootprint = useMemo(() => {
    if (inferenceResult?.gis?.sceneFootprint) return inferenceResult.gis.sceneFootprint;
    if (geoMeta && activeGeoTiff) {
      return buildSceneFootprintGeoJson(geoMeta, activeGeoTiff.fileName);
    }
    return null;
  }, [inferenceResult, geoMeta, activeGeoTiff]);

  const predictedSpillGeoJson: GeoJsonFeatureCollection<SpillFeatureProperties> | null = useMemo(() => {
    if (inferenceResult?.status === "completed" && inferenceResult.gis?.spillGeoJson) {
      return inferenceResult.gis.spillGeoJson;
    }
    return null;
  }, [inferenceResult]);

  const groundTruthGeoJson: GeoJsonFeatureCollection<SpillFeatureProperties> | null = useMemo(() => {
    if (!groundTruth || !geoMeta || !activeGeoTiff) return null;
    try {
      return vectorizeBinaryMaskToGeoJson(
        groundTruth.previewMask,
        activeGeoTiff.normalizedPreviewWidth,
        activeGeoTiff.normalizedPreviewHeight,
        geoMeta,
        activeGeoTiff.previewValid,
        "ground_truth",
      );
    } catch {
      return null;
    }
  }, [groundTruth, geoMeta, activeGeoTiff]);

  const auditPointsWgs84 = useMemo(
    () =>
      AUDIT_SCENES.map((s) => {
        const [lon, lat] = utmToWgs84(s.origin_utm[0], s.origin_utm[1], 16, true);
        return { ...s, lon, lat };
      }),
    [],
  );

  const mapBounds: LatLngBoundsExpression = useMemo(() => {
    if (geoMeta) {
      const [w, s, e, n] = geoMeta.boundsWgs84;
      return [
        [s, w],
        [n, e],
      ];
    }
    // Default view over audited Gulf of Mexico dataset bounds
    return [
      [24.5, -92.0],
      [29.8, -87.0],
    ];
  }, [geoMeta]);

  const predictedAreaKm2 = useMemo(() => {
    if (!hasPrediction) return null;
    if (typeof inferenceResult?.gis?.affectedAreaKm2 === "number") {
      return inferenceResult.gis.affectedAreaKm2;
    }
    if (
      geoMeta &&
      typeof inferenceResult?.predictedOilPixels === "number"
    ) {
      return calculateAreaKm2(inferenceResult.predictedOilPixels, geoMeta.pixelAreaM2);
    }
    return null;
  }, [hasPrediction, inferenceResult, geoMeta]);

  const handleDownloadGeoJson = () => {
    if (!predictedSpillGeoJson) return;
    const blob = new Blob([JSON.stringify(predictedSpillGeoJson, null, 2)], {
      type: "application/geo+json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const stem = (activeGeoTiff?.fileName ?? "vedhkai_spill").replace(/\.tiff?$/i, "");
    a.download = `${stem}_oil_spill.geojson`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      {mode === "osd" && (
        <div className="callout callout-amber">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flex: 1, gap: 12, flexWrap: "wrap" }}>
            <div>
              <strong>OSD Image Mode Active — No GIS Mapping for JPG/PNG Files:</strong>{" "}
              {activeOsdImage ? (
                <>
                  <span className="mono">{activeOsdImage.fileName}</span> is a plain JPG/PNG image
                  without CRS, affine transform, or GPS coordinates. VedhKai does not generate fake
                  locations or spill polygons for OSD images.
                </>
              ) : (
                "OSD JPG/PNG images lack CRS metadata. Only image-based 5-class segmentation and confidence results are shown."
              )}
            </div>
            <div style={{ display: "flex", gap: 8 }}>
              <button className="btn btn-secondary" onClick={() => onNavigate("results")}>
                View OSD Results
              </button>
              <button
                className="btn btn-primary"
                onClick={() => {
                  onModeChange("geotiff");
                  onNavigate("upload");
                }}
              >
                Switch to GeoTIFF Mode
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Header Card */}
      <div className="card">
        <div className="card-header" style={{ marginBottom: 10 }}>
          <div>
            <h1 className="card-title" style={{ fontSize: 19 }}>
              GIS Spatial Mapping &amp; Spill Boundary Analysis
            </h1>
            <p className="card-subtitle">
              Real GeoTIFF CRS/affine projection, U-Net mask vectorization to GeoJSON polygons, and
              metric affected area calculation (km²)
            </p>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <span className="badge badge-cyan">Implemented · React-Leaflet + src/gis.py</span>
            <button
            type="button"
            className="btn btn-secondary"
            style={{ padding: "5px 10px", fontSize: 12 }}
            onClick={() => setFitTrigger((n) => n + 1)}
          >
            <Compass size={13} />
            Fit Scene Bounds
          </button>

          {predictedSpillGeoJson && (
              <button className="btn btn-primary" onClick={handleDownloadGeoJson}>
                <Download size={14} />
                Export Spill GeoJSON
              </button>
            )}
          </div>
        </div>

        {/* Controls */}
        <div style={{ display: "flex", flexWrap: "wrap", gap: 14, alignItems: "center", fontSize: 12.5 }}>
          <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ color: "var(--text-secondary)" }}>Basemap:</span>
            <select
              value={basemap}
              onChange={(e) => setBasemap(e.target.value as BasemapId)}
              style={{
                background: "var(--bg-deep)",
                border: "1px solid var(--border-subtle)",
                color: "var(--text-primary)",
                borderRadius: 8,
                padding: "5px 10px",
                fontSize: 12.5,
              }}
            >
              {Object.entries(BASEMAPS).map(([id, cfg]) => (
                <option key={id} value={id}>
                  {cfg.label}
                </option>
              ))}
            </select>
          </label>

          <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={showAuditOrigins}
              onChange={(e) => setShowAuditOrigins(e.target.checked)}
            />
            <span>21 Audited Scene Origins (audit.json)</span>
          </label>

          {groundTruthGeoJson && (
            <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={showGtLayer}
                onChange={(e) => setShowGtLayer(e.target.checked)}
              />
              <span style={{ color: "var(--emerald)" }}>
                Ground-Truth Polygons ({groundTruthGeoJson.features.length})
              </span>
            </label>
          )}

          <button
            type="button"
            className="btn btn-secondary"
            style={{ padding: "5px 10px", fontSize: 12 }}
            onClick={() => setFitTrigger((n) => n + 1)}
          >
            <Compass size={13} />
            Fit Scene Bounds
          </button>

          {predictedSpillGeoJson && (
            <button
              className="btn btn-secondary"
              style={{ padding: "5px 10px", fontSize: 12 }}
              onClick={() => setShowRawJson((v) => !v)}
            >
              {showRawJson ? "Hide Raw GeoJSON" : "Inspect GeoJSON"}
            </button>
          )}
        </div>
      </div>

      {/* State Callouts (Honest handling of missing file / non-georeferenced file / missing model.pt) */}
      {!activeGeoTiff && (
        <div className="callout callout-cyan">
          <Info size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flex: 1, gap: 12, flexWrap: "wrap" }}>
            <div>
              <strong>No Uploaded Scene Active:</strong> Currently displaying only the 21 audited
              dataset scene origins in the Gulf of Mexico (<span className="mono">EPSG:32616</span>).
              Upload a georeferenced 1-band Sentinel-1 GeoTIFF to project its scene footprint and
              predicted spill boundaries.
            </div>
            <button className="btn btn-primary" onClick={() => onNavigate("upload")}>
              <Upload size={14} /> Upload GeoTIFF
            </button>
          </div>
        </div>
      )}

      {activeGeoTiff && !geoMeta && (
        <div className="callout callout-coral">
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Cannot Project Uploaded GeoTIFF onto Map:</strong>{" "}
            {activeGeoTiff.geoError ??
              "File lacks CRS or affine tiepoint coordinates. VedhKai refuses to fabricate coordinates."}
          </div>
        </div>
      )}

      {activeGeoTiff && geoMeta && !hasPrediction && (
        <div className="callout callout-amber">
          <Lock size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Scene Footprint Plotted — Predicted Spill Polygons Await U-Net Checkpoint:</strong>{" "}
            Real georeferencing metadata from <span className="mono">{activeGeoTiff.fileName}</span> is
            mapped below. Connect a trained <span className="mono">runs/*/model.pt</span> checkpoint
            via <span className="mono">server.py</span> to vectorize predicted oil-spill polygons and
            compute affected km².
          </div>
        </div>
      )}

      {/* Map + Metadata Grid */}
      <div className="grid-2-1">
        <div className="card" style={{ padding: 14 }}>
          <div
            className={`vedhkai-leaflet-wrap ${
              basemap === "dark_osm"
                ? "basemap-dark-osm"
                : basemap === "esri_ocean"
                  ? "basemap-ocean"
                  : ""
            }`}
          >
            <MapContainer
              center={[28.5, -89.2]}
              zoom={7}
              scrollWheelZoom
            >
              <TileLayer
                key={basemap}
                url={BASEMAPS[basemap].url}
                attribution={BASEMAPS[basemap].attribution}
                maxNativeZoom={BASEMAPS[basemap].maxNativeZoom}
                maxZoom={19}
              />
              <FitBoundsHelper bounds={mapBounds} fitTrigger={fitTrigger} />

              {showAuditOrigins &&
                auditPointsWgs84.map((pt) => (
                  <CircleMarker
                    key={pt.scene_id}
                    center={[pt.lat, pt.lon]}
                    radius={5}
                    pathOptions={{
                      color:
                        pt.vedhkai_split === "test"
                          ? "#f43f5e"
                          : pt.vedhkai_split === "val"
                            ? "#10b981"
                            : "#38bdf8",
                      fillOpacity: 0.75,
                      weight: 1.5,
                    }}
                  >
                    <Popup>
                      <div className="mono" style={{ fontSize: 11.5 }}>
                        <strong>{pt.scene_id}</strong> ({pt.vedhkai_split})
                        <br />
                        Origin: {pt.lat.toFixed(4)}°N, {pt.lon.toFixed(4)}°E
                        <br />
                        Oil coverage: {pt.oil_pct}% ({pt.shape[0]}×{pt.shape[1]})
                      </div>
                    </Popup>
                  </CircleMarker>
                ))}

              {sceneFootprint && (
                <GeoJSON
                  key={`scene-${activeGeoTiff?.fileName}-${geoMeta?.crs}`}
                  data={sceneFootprint as GeoJSON.GeoJsonObject}
                  style={() => ({
                    color: "#22d3ee",
                    weight: 3,
                    dashArray: "6 4",
                    fillColor: "#0284c7",
                    fillOpacity: 0.16,
                  })}
                  onEachFeature={(feature, layer) => {
                    const p = feature.properties as {
                      scene_name: string;
                      crs: string;
                      width: number;
                      height: number;
                    };
                    layer.bindPopup(
                      `<div style="font-family:monospace;font-size:12px"><strong>${p.scene_name}</strong><br/>CRS: ${p.crs}<br/>Size: ${p.height}×${p.width} px</div>`,
                    );
                  }}
                />
              )}

              {showGtLayer && groundTruthGeoJson && (
                <GeoJSON
                  key={`gt-${groundTruth?.fileName}-${groundTruthGeoJson.features.length}`}
                  data={groundTruthGeoJson as GeoJSON.GeoJsonObject}
                  style={{
                    color: "#10b981",
                    weight: 2,
                    fillColor: "#10b981",
                    fillOpacity: 0.25,
                  }}
                  onEachFeature={(feature, layer) => {
                    const p = feature.properties as SpillFeatureProperties;
                    layer.bindPopup(
                      `<div style="font-family:monospace;font-size:12px"><strong>Ground Truth #${p.polygon_id}</strong><br/>Area: ${p.area_km2.toFixed(4)} km² (${p.area_m2.toLocaleString()} m²)</div>`,
                    );
                  }}
                />
              )}

              <button
            type="button"
            className="btn btn-secondary"
            style={{ padding: "5px 10px", fontSize: 12 }}
            onClick={() => setFitTrigger((n) => n + 1)}
          >
            <Compass size={13} />
            Fit Scene Bounds
          </button>

          {predictedSpillGeoJson && (
                <GeoJSON
                  key={`spill-${inferenceResult?.checkpointName}-${predictedSpillGeoJson.features.length}`}
                  data={predictedSpillGeoJson as GeoJSON.GeoJsonObject}
                  style={{
                    color: "#f43f5e",
                    weight: 2,
                    fillColor: "#f43f5e",
                    fillOpacity: 0.45,
                  }}
                  onEachFeature={(feature, layer) => {
                    const p = feature.properties as SpillFeatureProperties;
                    layer.bindPopup(
                      `<div style="font-family:monospace;font-size:12px"><strong>Predicted Spill #${p.polygon_id}</strong><br/>Area: ${p.area_km2.toFixed(4)} km² (${p.area_m2.toLocaleString()} m²)<br/>Pixels: ${p.pixel_count.toLocaleString()}<br/>Centroid: ${p.centroid_wgs84[1].toFixed(5)}°, ${p.centroid_wgs84[0].toFixed(5)}°</div>`,
                    );
                  }}
                />
              )}
            </MapContainer>
          </div>
        </div>

        {/* Geospatial Telemetry Sidebar */}
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div className="card-header" style={{ marginBottom: 4 }}>
            <div>
              <h2 className="card-title">Geospatial Telemetry</h2>
              <p className="card-subtitle">Extracted from GeoTIFF header &amp; U-Net mask</p>
            </div>
            <Compass size={18} color="var(--cyan)" />
          </div>

          <TelemetryRow
            icon={Compass}
            label="Coordinate Reference System (CRS)"
            value={geoMeta ? geoMeta.crs : activeGeoTiff ? "Missing / Unreferenced" : "EPSG:32616 (Dataset)"}
          />
          <TelemetryRow
            icon={Maximize2}
            label="Pixel Resolution & Area"
            value={
              geoMeta
                ? `${geoMeta.pixelResolutionM[0].toFixed(2)} m × ${geoMeta.pixelResolutionM[1].toFixed(2)} m (${geoMeta.pixelAreaM2.toFixed(1)} m²/px)`
                : "—"
            }
          />
          <TelemetryRow
            icon={MapPin}
            label="Scene Center (WGS84)"
            value={
              geoMeta
                ? `${geoMeta.centerWgs84[1].toFixed(5)}° N, ${geoMeta.centerWgs84[0].toFixed(5)}° E`
                : "—"
            }
          />
          <TelemetryRow
            icon={MapPin}
            label="WGS84 Bounding Box [W, S, E, N]"
            value={
              geoMeta
                ? geoMeta.boundsWgs84.map((v) => v.toFixed(4)).join(", ")
                : "—"
            }
          />
          <TelemetryRow
            icon={Layers}
            label="Native Affine Transform"
            value={
              geoMeta
                ? `[${geoMeta.transform.map((v) => Number(v.toFixed(2))).join(", ")}]`
                : "—"
            }
          />
          <TelemetryRow
            icon={Maximize2}
            label="Predicted Oil-Spill Affected Area"
            value={
              predictedAreaKm2 !== null
                ? `${predictedAreaKm2.toFixed(4)} km² (${(predictedAreaKm2 * 100).toFixed(2)} ha · ${predictedSpillGeoJson?.features.length ?? 0} polygons)`
                : "Requires trained model.pt"
            }
            highlight={predictedAreaKm2 !== null}
          />
        </div>
      </div>

      {/* Polygon Breakdown Table when real prediction polygons exist */}
      {predictedSpillGeoJson && predictedSpillGeoJson.features.length > 0 && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Detected Oil-Spill GeoJSON Polygons</h2>
              <p className="card-subtitle">
                Vectorized from full-resolution U-Net binary mask using actual pixel dimensions
              </p>
            </div>
            <span className="badge badge-coral">
              {predictedSpillGeoJson.features.length} Spill Polygons
            </span>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Polygon ID</th>
                  <th>Area (km²)</th>
                  <th>Area (m²)</th>
                  <th>Oil Pixels</th>
                  <th>Centroid (Lat, Lon)</th>
                </tr>
              </thead>
              <tbody>
                {predictedSpillGeoJson.features.map((feat) => (
                  <tr key={feat.id ?? feat.properties.polygon_id}>
                    <td className="mono">#{feat.properties.polygon_id}</td>
                    <td className="mono" style={{ color: "var(--cyan)", fontWeight: 600 }}>
                      {feat.properties.area_km2.toFixed(6)}
                    </td>
                    <td className="mono">{feat.properties.area_m2.toLocaleString()}</td>
                    <td className="mono">{feat.properties.pixel_count.toLocaleString()}</td>
                    <td className="mono">
                      {feat.properties.centroid_wgs84[1].toFixed(5)}°,{" "}
                      {feat.properties.centroid_wgs84[0].toFixed(5)}°
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {showRawJson && predictedSpillGeoJson && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Generated GeoJSON FeatureCollection (EPSG:4326)</h2>
          </div>
          <pre
            className="mono"
            style={{
              margin: 0,
              maxHeight: 280,
              overflow: "auto",
              padding: 14,
              borderRadius: 10,
              background: "#030811",
              border: "1px solid var(--border-subtle)",
              fontSize: 11.5,
              color: "var(--text-secondary)",
            }}
          >
            {JSON.stringify(predictedSpillGeoJson, null, 2)}
          </pre>
        </div>
      )}
    </div>
  );
}

function TelemetryRow({
  icon: Icon,
  label,
  value,
  highlight = false,
}: {
  icon: typeof Compass;
  label: string;
  value: string;
  highlight?: boolean;
}) {
  return (
    <div
      style={{
        padding: "10px 12px",
        borderRadius: 10,
        background: "rgba(3, 8, 17, 0.72)",
        border: `1px solid ${highlight ? "var(--border-strong)" : "var(--border-subtle)"}`,
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, color: "var(--text-muted)" }}>
        <Icon size={13} color={highlight ? "var(--cyan)" : "var(--text-muted)"} />
        <span>{label}</span>
      </div>
      <div
        className="mono"
        style={{
          fontSize: 12.5,
          fontWeight: 600,
          marginTop: 4,
          color: highlight ? "var(--cyan)" : "var(--text-primary)",
          wordBreak: "break-word",
        }}
      >
        {value}
      </div>
    </div>
  );
}
