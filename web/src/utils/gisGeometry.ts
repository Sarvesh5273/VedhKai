import type {
  GeoJsonFeature,
  GeoJsonFeatureCollection,
  GeoSpatialMetadata,
  SceneFootprintProperties,
  SpillFeatureProperties,
} from "../types";

export type AffineTuple = [number, number, number, number, number, number];

const WGS84_A = 6378137.0;
const WGS84_F = 1.0 / 298.257223563;
const WGS84_E2 = 2.0 * WGS84_F - WGS84_F * WGS84_F;

export function parseUtmEpsg(crs: string): { zone: number; northern: boolean } | null {
  const match = /^EPSG:(\d+)$/i.exec(crs.trim());
  if (!match) return null;
  const code = Number(match[1]);
  if (code >= 32601 && code <= 32660) return { zone: code - 32600, northern: true };
  if (code >= 32701 && code <= 32760) return { zone: code - 32700, northern: false };
  return null;
}

export function utmToWgs84(
  easting: number,
  northing: number,
  zone: number,
  northern: boolean,
): [number, number] {
  const k0 = 0.9996;
  const sqrtOneMinusE2 = Math.sqrt(1.0 - WGS84_E2);
  const e1 = (1.0 - sqrtOneMinusE2) / (1.0 + sqrtOneMinusE2);
  const ep2 = WGS84_E2 / (1.0 - WGS84_E2);

  const x = easting - 500000.0;
  const y = northern ? northing : northing - 10000000.0;

  const lon0 = ((zone - 1) * 6 - 180 + 3) * (Math.PI / 180);
  const m = y / k0;
  const mu =
    m /
    (WGS84_A *
      (1.0 -
        WGS84_E2 / 4.0 -
        (3.0 * WGS84_E2 ** 2) / 64.0 -
        (5.0 * WGS84_E2 ** 3) / 256.0));

  const phi1 =
    mu +
    ((3.0 * e1) / 2.0 - (27.0 * e1 ** 3) / 32.0) * Math.sin(2.0 * mu) +
    ((21.0 * e1 ** 2) / 16.0 - (55.0 * e1 ** 4) / 32.0) * Math.sin(4.0 * mu) +
    ((151.0 * e1 ** 3) / 96.0) * Math.sin(6.0 * mu) +
    ((1097.0 * e1 ** 4) / 512.0) * Math.sin(8.0 * mu);

  const sinPhi1 = Math.sin(phi1);
  const cosPhi1 = Math.cos(phi1);
  const tanPhi1 = Math.tan(phi1);

  const c1 = ep2 * cosPhi1 ** 2;
  const t1 = tanPhi1 ** 2;
  const n1 = WGS84_A / Math.sqrt(1.0 - WGS84_E2 * sinPhi1 ** 2);
  const r1 = (WGS84_A * (1.0 - WGS84_E2)) / (1.0 - WGS84_E2 * sinPhi1 ** 2) ** 1.5;
  const d = x / (n1 * k0);

  const lat =
    phi1 -
    ((n1 * tanPhi1) / r1) *
      (d ** 2 / 2.0 -
        ((5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1 ** 2 - 9.0 * ep2) * d ** 4) / 24.0 +
        ((61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1 ** 2 - 252.0 * ep2 - 3.0 * c1 ** 2) *
          d ** 6) /
          720.0);

  const lon =
    lon0 +
    (d -
      ((1.0 + 2.0 * t1 + c1) * d ** 3) / 6.0 +
      ((5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1 ** 2 + 8.0 * ep2 + 24.0 * t1 ** 2) * d ** 5) /
        120.0) /
      cosPhi1;

  return [(lon * 180) / Math.PI, (lat * 180) / Math.PI];
}

export function nativeToWgs84(x: number, y: number, crs: string): [number, number] {
  const upper = crs.trim().toUpperCase();
  if (upper === "EPSG:4326" || upper === "CRS:84" || upper === "OGC:CRS84") {
    return [x, y];
  }
  const utm = parseUtmEpsg(upper);
  if (utm) {
    return utmToWgs84(x, y, utm.zone, utm.northern);
  }
  throw new Error(
    `CRS "${crs}" cannot be reprojected client-side. Connect server.py (GDAL/PROJ) or use UTM/EPSG:4326.`,
  );
}

export function extractAffineFromTiffTags(fileDir: Record<string, unknown>): AffineTuple | null {
  const modelTrans = fileDir.ModelTransformation as ArrayLike<number> | undefined;
  if (modelTrans && modelTrans.length >= 16) {
    return [
      Number(modelTrans[0]),
      Number(modelTrans[1]),
      Number(modelTrans[3]),
      Number(modelTrans[4]),
      Number(modelTrans[5]),
      Number(modelTrans[7]),
    ];
  }

  const scaleArr = fileDir.ModelPixelScale as ArrayLike<number> | undefined;
  const tieArr = fileDir.ModelTiepoint as ArrayLike<number> | undefined;
  if (scaleArr && scaleArr.length >= 2 && tieArr && tieArr.length >= 6) {
    const sx = Number(scaleArr[0]);
    const sy = Number(scaleArr[1]);
    const i = Number(tieArr[0]);
    const j = Number(tieArr[1]);
    const x = Number(tieArr[3]);
    const y = Number(tieArr[4]);
    const c = x - i * sx;
    const f = y + j * sy;
    return [sx, 0, c, 0, -sy, f];
  }

  return null;
}

export function pixelToNative(col: number, row: number, t: AffineTuple): [number, number] {
  return [t[0] * col + t[1] * row + t[2], t[3] * col + t[4] * row + t[5]];
}

export function computePixelDimensionsM(
  crs: string,
  transform: AffineTuple,
  centerLatDeg: number,
): { resX: number; resY: number; areaM2: number } {
  const [a, b, , d, e] = transform;
  const det = Math.abs(a * e - b * d);
  if (!Number.isFinite(det) || det <= 0) {
    throw new Error("Degenerate affine transform: pixel determinant must be positive.");
  }

  const upper = crs.trim().toUpperCase();
  if (upper === "EPSG:4326" || upper === "CRS:84" || upper === "OGC:CRS84") {
    const latRad = (centerLatDeg * Math.PI) / 180;
    const mPerDegLat =
      111132.92 - 559.82 * Math.cos(2 * latRad) + 1.175 * Math.cos(4 * latRad);
    const mPerDegLon = 111412.84 * Math.cos(latRad) - 93.5 * Math.cos(3 * latRad);
    const resX = Math.hypot(a * mPerDegLon, d * mPerDegLat);
    const resY = Math.hypot(b * mPerDegLon, e * mPerDegLat);
    return { resX, resY, areaM2: det * mPerDegLon * mPerDegLat };
  }

  if (parseUtmEpsg(upper)) {
    return {
      resX: Math.hypot(a, d),
      resY: Math.hypot(b, e),
      areaM2: det,
    };
  }

  throw new Error(`Unsupported CRS "${crs}" for metric pixel resolution calculation.`);
}

export function buildGeoMetadata(
  crs: string | null,
  transform: AffineTuple | null,
  width: number,
  height: number,
): GeoSpatialMetadata {
  if (width <= 0 || height <= 0) {
    throw new Error("Raster dimensions must be positive.");
  }
  if (!crs || !crs.trim()) {
    throw new Error("GeoTIFF header has no CRS (GeoKeyDirectoryTag missing).");
  }
  if (!transform) {
    throw new Error("GeoTIFF header lacks ModelTiepointTag / ModelTransformationTag.");
  }

  const [a, b, c, d, e, f] = transform;
  if (Math.abs(a * e - b * d) <= 0) {
    throw new Error("GeoTIFF affine transform has zero determinant.");
  }
  if (c === 0 && f === 0 && Math.abs(a) === 1 && Math.abs(e) === 1) {
    throw new Error("GeoTIFF lacks real geographic tiepoint coordinates.");
  }

  const pxCorners: Array<[number, number]> = [
    [0, 0],
    [width, 0],
    [width, height],
    [0, height],
  ];
  const nativeCorners = pxCorners.map(([col, row]) => pixelToNative(col, row, transform));
  const xs = nativeCorners.map((p) => p[0]);
  const ys = nativeCorners.map((p) => p[1]);
  const boundsNative: [number, number, number, number] = [
    Math.min(...xs),
    Math.min(...ys),
    Math.max(...xs),
    Math.max(...ys),
  ];

  const cornersWgs84 = nativeCorners.map(([x, y]) => nativeToWgs84(x, y, crs));
  const centerNative = pixelToNative(width / 2, height / 2, transform);
  const centerWgs84 = nativeToWgs84(centerNative[0], centerNative[1], crs);

  const lons = cornersWgs84.map((p) => p[0]);
  const lats = cornersWgs84.map((p) => p[1]);
  const boundsWgs84: [number, number, number, number] = [
    Math.min(...lons),
    Math.min(...lats),
    Math.max(...lons),
    Math.max(...lats),
  ];

  const { resX, resY, areaM2 } = computePixelDimensionsM(crs, transform, centerWgs84[1]);

  return {
    crs: crs.trim(),
    transform,
    width,
    height,
    pixelResolutionM: [resX, resY],
    pixelAreaM2: areaM2,
    boundsNative,
    boundsWgs84,
    centerWgs84,
    cornersWgs84,
  };
}

export function calculateAreaKm2(pixelCount: number, pixelAreaM2: number): number {
  if (pixelCount < 0 || !Number.isFinite(pixelAreaM2) || pixelAreaM2 <= 0) {
    throw new Error("Invalid pixel count or pixel area.");
  }
  return (pixelCount * pixelAreaM2) / 1_000_000;
}

export function buildSceneFootprintGeoJson(
  meta: GeoSpatialMetadata,
  sceneName: string,
): GeoJsonFeatureCollection<SceneFootprintProperties> {
  const ring = meta.cornersWgs84.map(([lon, lat]) => [Number(lon.toFixed(6)), Number(lat.toFixed(6))]);
  ring.push([...ring[0]]);
  return {
    type: "FeatureCollection",
    features: [
      {
        type: "Feature",
        properties: {
          scene_name: sceneName,
          crs: meta.crs,
          width: meta.width,
          height: meta.height,
          pixel_resolution_m: [
            Number(meta.pixelResolutionM[0].toFixed(4)),
            Number(meta.pixelResolutionM[1].toFixed(4)),
          ],
        },
        geometry: {
          type: "Polygon",
          coordinates: [ring],
        },
      },
    ],
  };
}

function simplifyOrthogonalRing(ring: Array<[number, number]>): Array<[number, number]> {
  if (ring.length <= 4) return ring;
  const pts = ring[0][0] === ring[ring.length - 1][0] && ring[0][1] === ring[ring.length - 1][1]
    ? ring.slice(0, -1)
    : ring.slice();
  const n = pts.length;
  const kept: Array<[number, number]> = [];
  for (let i = 0; i < n; i++) {
    const prev = pts[(i - 1 + n) % n];
    const curr = pts[i];
    const next = pts[(i + 1) % n];
    const dx1 = curr[0] - prev[0];
    const dy1 = curr[1] - prev[1];
    const dx2 = next[0] - curr[0];
    const dy2 = next[1] - curr[1];
    if (dx1 * dy2 !== dy1 * dx2) {
      kept.push(curr);
    }
  }
  const out = kept.length >= 3 ? kept : pts;
  out.push([out[0][0], out[0][1]]);
  return out;
}

function ringSignedArea(ring: Array<[number, number]>): number {
  let area = 0;
  for (let i = 0; i < ring.length - 1; i++) {
    area += ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1];
  }
  return 0.5 * area;
}

function pointInRing(pt: [number, number], ring: Array<[number, number]>): boolean {
  const [x, y] = pt;
  let inside = false;
  for (let i = 0; i < ring.length - 1; i++) {
    const [x1, y1] = ring[i];
    const [x2, y2] = ring[i + 1];
    if ((y1 > y) !== (y2 > y) && x < ((x2 - x1) * (y - y1)) / (y2 - y1) + x1) {
      inside = !inside;
    }
  }
  return inside;
}

/**
 * Vectorizes a binary 2D mask (on either full or preview grid) into exact WGS84 GeoJSON polygons.
 * `gridWidth` / `gridHeight` may match `meta.width`/`meta.height` or be a scaled preview grid,
 * in which case vertex indices are scaled cleanly to `meta.width`/`meta.height` and pixel area
 * is scaled proportionally so km² remains accurate.
 */
export function vectorizeBinaryMaskToGeoJson(
  binaryMask: Uint8Array,
  gridWidth: number,
  gridHeight: number,
  meta: GeoSpatialMetadata,
  validMask?: Uint8Array,
  label = "oil_spill",
): GeoJsonFeatureCollection<SpillFeatureProperties> {
  if (binaryMask.length !== gridWidth * gridHeight) {
    throw new Error("Binary mask length does not match gridWidth * gridHeight.");
  }

  const fg = new Uint8Array(binaryMask.length);
  for (let i = 0; i < binaryMask.length; i++) {
    fg[i] = binaryMask[i] === 1 && (!validMask || validMask[i] === 1) ? 1 : 0;
  }

  const visited = new Uint8Array(fg.length);
  const scaleX = meta.width / gridWidth;
  const scaleY = meta.height / gridHeight;
  const pixelScaleArea = scaleX * scaleY;

  const features: Array<GeoJsonFeature<SpillFeatureProperties>> = [];
  let polyId = 0;
  let totalPixels = 0;

  for (let sr = 0; sr < gridHeight; sr++) {
    for (let sc = 0; sc < gridWidth; sc++) {
      const startIdx = sr * gridWidth + sc;
      if (fg[startIdx] !== 1 || visited[startIdx] === 1) continue;

      // BFS 4-connected component
      const queue: number[] = [startIdx];
      visited[startIdx] = 1;
      const compPixels: Array<[number, number]> = [];
      const compSet = new Set<number>();

      for (let q = 0; q < queue.length; q++) {
        const idx = queue[q];
        const r = Math.floor(idx / gridWidth);
        const c = idx % gridWidth;
        compPixels.push([r, c]);
        compSet.add(idx);

        if (r > 0 && fg[idx - gridWidth] === 1 && !visited[idx - gridWidth]) {
          visited[idx - gridWidth] = 1;
          queue.push(idx - gridWidth);
        }
        if (r + 1 < gridHeight && fg[idx + gridWidth] === 1 && !visited[idx + gridWidth]) {
          visited[idx + gridWidth] = 1;
          queue.push(idx + gridWidth);
        }
        if (c > 0 && fg[idx - 1] === 1 && !visited[idx - 1]) {
          visited[idx - 1] = 1;
          queue.push(idx - 1);
        }
        if (c + 1 < gridWidth && fg[idx + 1] === 1 && !visited[idx + 1]) {
          visited[idx + 1] = 1;
          queue.push(idx + 1);
        }
      }

      // Build directed boundary edges
      const adj = new Map<string, Array<[number, number]>>();
      const keyOf = (x: number, y: number) => `${x},${y}`;
      const addEdge = (x1: number, y1: number, x2: number, y2: number) => {
        const k = keyOf(x1, y1);
        const list = adj.get(k);
        if (list) list.push([x2, y2]);
        else adj.set(k, [[x2, y2]]);
      };

      for (const [r, c] of compPixels) {
        if (r === 0 || !compSet.has((r - 1) * gridWidth + c)) addEdge(c, r, c + 1, r);
        if (c + 1 === gridWidth || !compSet.has(r * gridWidth + c + 1)) addEdge(c + 1, r, c + 1, r + 1);
        if (r + 1 === gridHeight || !compSet.has((r + 1) * gridWidth + c)) addEdge(c + 1, r + 1, c, r + 1);
        if (c === 0 || !compSet.has(r * gridWidth + c - 1)) addEdge(c, r + 1, c, r);
      }

      const rings: Array<Array<[number, number]>> = [];
      while (adj.size > 0) {
        let startKey = "";
        let startPt: [number, number] = [Infinity, Infinity];
        for (const k of adj.keys()) {
          const [kx, ky] = k.split(",").map(Number);
          if (kx < startPt[0] || (kx === startPt[0] && ky < startPt[1])) {
            startPt = [kx, ky];
            startKey = k;
          }
        }
        const ring: Array<[number, number]> = [startPt];
        let curr = startPt;
        let currKey = startKey;
        let prevDir: [number, number] | null = null;

        while (true) {
          const cands = adj.get(currKey);
          if (!cands || cands.length === 0) break;
          let chosenIdx = 0;
          if (cands.length > 1 && prevDir) {
            const [px, py] = prevDir;
            const rightPref: [number, number] = [-py, px];
            const straightPref: [number, number] = [px, py];
            for (let i = 0; i < cands.length; i++) {
              const vx = cands[i][0] - curr[0];
              const vy = cands[i][1] - curr[1];
              if (vx === rightPref[0] && vy === rightPref[1]) {
                chosenIdx = i;
                break;
              }
              if (vx === straightPref[0] && vy === straightPref[1]) {
                chosenIdx = i;
              }
            }
          }
          const nxt = cands.splice(chosenIdx, 1)[0];
          if (cands.length === 0) adj.delete(currKey);
          prevDir = [nxt[0] - curr[0], nxt[1] - curr[1]];
          ring.push(nxt);
          curr = nxt;
          currKey = keyOf(curr[0], curr[1]);
          if (curr[0] === startPt[0] && curr[1] === startPt[1]) break;
        }
        if (ring.length >= 4) {
          rings.push(simplifyOrthogonalRing(ring));
        }
      }

      const outers = rings.filter((rg) => ringSignedArea(rg) > 0);
      const holes = rings.filter((rg) => ringSignedArea(rg) < 0);
      if (outers.length === 0) continue;
      const outer = outers.reduce((best, r) => (ringSignedArea(r) > ringSignedArea(best) ? r : best));
      const matchedHoles = holes.filter((h) => pointInRing(h[0], outer));
      const allRings = [outer, ...matchedHoles];

      polyId++;
      const fullPixelCount = Math.round(compPixels.length * pixelScaleArea);
      totalPixels += fullPixelCount;
      const areaM2 = fullPixelCount * meta.pixelAreaM2;
      const areaKm2 = areaM2 / 1_000_000;

      const coordsWgs84 = allRings.map((ring) => {
        const pts = ring.map(([col, row]) => {
          const [nx, ny] = pixelToNative(col * scaleX, row * scaleY, meta.transform);
          const [lon, lat] = nativeToWgs84(nx, ny, meta.crs);
          return [Number(lon.toFixed(6)), Number(lat.toFixed(6))];
        });
        if (pts[0][0] !== pts[pts.length - 1][0] || pts[0][1] !== pts[pts.length - 1][1]) {
          pts.push([...pts[0]]);
        }
        return pts;
      });

      const outerNoClose = coordsWgs84[0].slice(0, -1);
      const centroidLon = outerNoClose.reduce((s, c) => s + c[0], 0) / outerNoClose.length;
      const centroidLat = outerNoClose.reduce((s, c) => s + c[1], 0) / outerNoClose.length;

      features.push({
        type: "Feature",
        id: `${label}-${polyId}`,
        properties: {
          polygon_id: polyId,
          label,
          pixel_count: fullPixelCount,
          area_m2: Number(areaM2.toFixed(2)),
          area_km2: Number(areaKm2.toFixed(6)),
          centroid_wgs84: [Number(centroidLon.toFixed(6)), Number(centroidLat.toFixed(6))],
        },
        geometry: {
          type: "Polygon",
          coordinates: coordsWgs84,
        },
      });
    }
  }

  return {
    type: "FeatureCollection",
    properties: {
      crs: "EPSG:4326",
      source_crs: meta.crs,
      polygon_count: features.length,
      total_oil_pixels: totalPixels,
      total_area_km2: Number(calculateAreaKm2(totalPixels, meta.pixelAreaM2).toFixed(6)),
    },
    features,
  };
}
