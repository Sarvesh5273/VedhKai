from __future__ import annotations

import math
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

AffineTuple = tuple[float, float, float, float, float, float]

_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = 2.0 * _WGS84_F - _WGS84_F * _WGS84_F


@dataclass(frozen=True)
class GeoMetadata:
    crs: str
    transform: AffineTuple
    width: int
    height: int
    pixel_resolution_m: tuple[float, float]
    pixel_area_m2: float
    bounds_native: tuple[float, float, float, float]
    bounds_wgs84: tuple[float, float, float, float]
    center_wgs84: tuple[float, float]
    corners_wgs84: list[tuple[float, float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "crs": self.crs,
            "transform": list(self.transform),
            "width": self.width,
            "height": self.height,
            "pixel_resolution_m": [
                round(self.pixel_resolution_m[0], 4),
                round(self.pixel_resolution_m[1], 4),
            ],
            "pixel_area_m2": round(self.pixel_area_m2, 4),
            "bounds_native": [round(v, 4) for v in self.bounds_native],
            "bounds_wgs84": [round(v, 6) for v in self.bounds_wgs84],
            "center_wgs84": [round(self.center_wgs84[0], 6), round(self.center_wgs84[1], 6)],
            "corners_wgs84": [[round(lon, 6), round(lat, 6)] for lon, lat in self.corners_wgs84],
        }


def _parse_utm_epsg(crs: str) -> tuple[int, bool] | None:
    match = re.fullmatch(r"EPSG:(\d+)", crs.strip().upper())
    if not match:
        return None
    code = int(match.group(1))
    if 32601 <= code <= 32660:
        return code - 32600, True
    if 32701 <= code <= 32760:
        return code - 32700, False
    return None


def _utm_to_wgs84(easting: float, northing: float, zone: int, northern: bool) -> tuple[float, float]:
    """Inverse Transverse Mercator from WGS84 UTM coordinates to (lon, lat) degrees."""
    k0 = 0.9996
    e1 = (1.0 - math.sqrt(1.0 - _WGS84_E2)) / (1.0 + math.sqrt(1.0 - _WGS84_E2))
    ep2 = _WGS84_E2 / (1.0 - _WGS84_E2)

    x = easting - 500000.0
    y = northing if northern else northing - 10000000.0

    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    m = y / k0
    mu = m / (
        _WGS84_A
        * (
            1.0
            - _WGS84_E2 / 4.0
            - 3.0 * _WGS84_E2**2 / 64.0
            - 5.0 * _WGS84_E2**3 / 256.0
        )
    )

    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * math.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * math.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * math.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * math.sin(8.0 * mu)
    )

    sin_phi1 = math.sin(phi1)
    cos_phi1 = math.cos(phi1)
    tan_phi1 = math.tan(phi1)

    c1 = ep2 * cos_phi1**2
    t1 = tan_phi1**2
    n1 = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_phi1**2)
    r1 = _WGS84_A * (1.0 - _WGS84_E2) / ((1.0 - _WGS84_E2 * sin_phi1**2) ** 1.5)
    d = x / (n1 * k0)

    lat = phi1 - (n1 * tan_phi1 / r1) * (
        d**2 / 2.0
        - (5.0 + 3.0 * t1 + 10.0 * c1 - 4.0 * c1**2 - 9.0 * ep2) * d**4 / 24.0
        + (61.0 + 90.0 * t1 + 298.0 * c1 + 45.0 * t1**2 - 252.0 * ep2 - 3.0 * c1**2)
        * d**6
        / 720.0
    )
    lon = lon0 + (
        d
        - (1.0 + 2.0 * t1 + c1) * d**3 / 6.0
        + (5.0 - 2.0 * c1 + 28.0 * t1 - 3.0 * c1**2 + 8.0 * ep2 + 24.0 * t1**2)
        * d**5
        / 120.0
    ) / cos_phi1

    return math.degrees(lon), math.degrees(lat)


def transform_points_to_wgs84(
    xs: list[float],
    ys: list[float],
    crs: str,
) -> list[tuple[float, float]]:
    """Transform native CRS coordinates (x, y) into WGS84 (lon, lat) degrees."""
    if len(xs) != len(ys):
        raise ValueError("Coordinate list lengths must match")
    if not xs:
        return []
    crs_clean = crs.strip()
    if not crs_clean:
        raise ValueError("Missing CRS; cannot project coordinates to WGS84")

    if crs_clean.upper() in {"EPSG:4326", "CRS:84", "OGC:CRS84"}:
        return list(zip(xs, ys, strict=True))

    utm = _parse_utm_epsg(crs_clean)
    if utm is not None:
        zone, northern = utm
        return [_utm_to_wgs84(x, y, zone, northern) for x, y in zip(xs, ys, strict=True)]

    try:
        from rasterio.warp import transform as rio_transform

        lons, lats = rio_transform(crs_clean, "EPSG:4326", xs, ys)
        return list(zip((float(v) for v in lons), (float(v) for v in lats), strict=True))
    except ImportError as exc:
        raise ValueError(
            f"Unsupported CRS '{crs_clean}' without rasterio/PROJ installed"
        ) from exc


def pixel_to_native(col: float, row: float, transform: AffineTuple) -> tuple[float, float]:
    a, b, c, d, e, f = transform
    return a * col + b * row + c, d * col + e * row + f


def compute_pixel_dimensions_m(
    crs: str,
    transform: AffineTuple,
    center_lat_deg: float | None = None,
) -> tuple[float, float, float]:
    """Return (res_x_m, res_y_m, pixel_area_m2) from affine transform and CRS."""
    a, b, _, d, e, _ = transform
    det = abs(a * e - b * d)
    if not math.isfinite(det) or det <= 0.0:
        raise ValueError("Degenerate affine transform: pixel determinant must be positive")

    crs_upper = crs.strip().upper()
    if crs_upper in {"EPSG:4326", "CRS:84", "OGC:CRS84"}:
        if center_lat_deg is None or not (-90.0 <= center_lat_deg <= 90.0):
            raise ValueError("Valid center latitude required to convert degree pixels to meters")
        lat_rad = math.radians(center_lat_deg)
        m_per_deg_lat = (
            111132.92 - 559.82 * math.cos(2.0 * lat_rad) + 1.175 * math.cos(4.0 * lat_rad)
        )
        m_per_deg_lon = 111412.84 * math.cos(lat_rad) - 93.5 * math.cos(3.0 * lat_rad)
        res_x_m = math.hypot(a * m_per_deg_lon, d * m_per_deg_lat)
        res_y_m = math.hypot(b * m_per_deg_lon, e * m_per_deg_lat)
        area_m2 = det * m_per_deg_lon * m_per_deg_lat
        return res_x_m, res_y_m, area_m2

    unit_factor = 1.0
    if _parse_utm_epsg(crs_upper) is None:
        try:
            from rasterio.crs import CRS

            rio_crs = CRS.from_user_input(crs)
            if rio_crs.is_geographic:
                if center_lat_deg is None:
                    raise ValueError("Center latitude required for geographic CRS")
                lat_rad = math.radians(center_lat_deg)
                m_per_deg_lat = (
                    111132.92
                    - 559.82 * math.cos(2.0 * lat_rad)
                    + 1.175 * math.cos(4.0 * lat_rad)
                )
                m_per_deg_lon = 111412.84 * math.cos(lat_rad) - 93.5 * math.cos(3.0 * lat_rad)
                res_x_m = math.hypot(a * m_per_deg_lon, d * m_per_deg_lat)
                res_y_m = math.hypot(b * m_per_deg_lon, e * m_per_deg_lat)
                return res_x_m, res_y_m, det * m_per_deg_lon * m_per_deg_lat
            unit_factor = float(rio_crs.linear_units_factor[1])
        except ImportError:
            pass

    res_x_m = math.hypot(a, d) * unit_factor
    res_y_m = math.hypot(b, e) * unit_factor
    area_m2 = det * (unit_factor**2)
    return res_x_m, res_y_m, area_m2


def build_geometadata(
    crs: str | None,
    transform: AffineTuple,
    width: int,
    height: int,
) -> GeoMetadata:
    if width <= 0 or height <= 0:
        raise ValueError("Raster dimensions must be positive")
    if not crs or not crs.strip():
        raise ValueError("GeoTIFF has no CRS; cannot compute geospatial coordinates")

    a, b, c, d, e, f = transform
    if abs(a * e - b * d) <= 0.0:
        raise ValueError("GeoTIFF has an invalid or identity-zero affine transform")
    # Guard against unreferenced default pixel transform (0, 0 origin with 1, -1 or 1, 1)
    if (c == 0.0 and f == 0.0) and abs(a) == 1.0 and abs(e) == 1.0:
        raise ValueError("GeoTIFF lacks real geographic tiepoint/transform")

    corner_px = [(0.0, 0.0), (float(width), 0.0), (float(width), float(height)), (0.0, float(height))]
    native_corners = [pixel_to_native(col, row, transform) for col, row in corner_px]
    native_xs = [pt[0] for pt in native_corners]
    native_ys = [pt[1] for pt in native_corners]
    bounds_native = (min(native_xs), min(native_ys), max(native_xs), max(native_ys))

    center_native = pixel_to_native(width / 2.0, height / 2.0, transform)
    wgs_points = transform_points_to_wgs84(
        [*native_xs, center_native[0]],
        [*native_ys, center_native[1]],
        crs,
    )
    corners_wgs84 = wgs_points[:4]
    center_wgs84 = wgs_points[4]

    lons = [pt[0] for pt in corners_wgs84]
    lats = [pt[1] for pt in corners_wgs84]
    bounds_wgs84 = (min(lons), min(lats), max(lons), max(lats))

    res_x_m, res_y_m, pixel_area_m2 = compute_pixel_dimensions_m(
        crs, transform, center_lat_deg=center_wgs84[1]
    )

    return GeoMetadata(
        crs=crs.strip(),
        transform=transform,
        width=width,
        height=height,
        pixel_resolution_m=(res_x_m, res_y_m),
        pixel_area_m2=pixel_area_m2,
        bounds_native=bounds_native,
        bounds_wgs84=bounds_wgs84,
        center_wgs84=center_wgs84,
        corners_wgs84=corners_wgs84,
    )


def read_geotiff_metadata(path: Path) -> GeoMetadata:
    import rasterio

    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"GeoTIFF {path.name} has no CRS metadata")
        t = src.transform
        affine: AffineTuple = (float(t.a), float(t.b), float(t.c), float(t.d), float(t.e), float(t.f))
        return build_geometadata(str(src.crs), affine, src.width, src.height)


def calculate_spill_area_km2(oil_pixel_count: int, pixel_area_m2: float) -> float:
    if oil_pixel_count < 0:
        raise ValueError("Oil pixel count cannot be negative")
    if not math.isfinite(pixel_area_m2) or pixel_area_m2 <= 0.0:
        raise ValueError("Pixel area in m^2 must be positive and finite")
    return (oil_pixel_count * pixel_area_m2) / 1_000_000.0


def _simplify_orthogonal_ring(ring: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Remove intermediate collinear points from a closed pixel-corner ring."""
    if len(ring) <= 4:
        return ring
    pts = ring[:-1] if ring[0] == ring[-1] else list(ring)
    n = len(pts)
    kept: list[tuple[int, int]] = []
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        dx1 = p_curr[0] - p_prev[0]
        dy1 = p_curr[1] - p_prev[1]
        dx2 = p_next[0] - p_curr[0]
        dy2 = p_next[1] - p_curr[1]
        if dx1 * dy2 != dy1 * dx2:
            kept.append(p_curr)
    if not kept:
        kept = pts
    kept.append(kept[0])
    return kept


def _ring_signed_area_px(ring: list[tuple[int, int]]) -> float:
    area = 0.0
    for i in range(len(ring) - 1):
        x1, y1 = ring[i]
        x2, y2 = ring[i + 1]
        area += x1 * y2 - x2 * y1
    return 0.5 * area


def _point_in_ring(pt: tuple[float, float], ring: list[tuple[int, int]]) -> bool:
    x, y = pt
    inside = False
    for i in range(len(ring) - 1):
        x1, y1 = ring[i]
        x2, y2 = ring[i + 1]
        if ((y1 > y) != (y2 > y)) and (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1):
            inside = not inside
    return inside


def _trace_component_rings(component_pixels: list[tuple[int, int]], mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """Trace exact pixel boundary rings (col, row) for a connected component."""
    height, width = mask.shape
    comp_set = set(component_pixels)
    adj: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)

    # Directed edges with foreground on the right in (col, row) image coords (y down)
    for r, c in comp_set:
        if r == 0 or (r - 1, c) not in comp_set:
            adj[(c, r)].append((c + 1, r))
        if c + 1 == width or (r, c + 1) not in comp_set:
            adj[(c + 1, r)].append((c + 1, r + 1))
        if r + 1 == height or (r + 1, c) not in comp_set:
            adj[(c + 1, r + 1)].append((c, r + 1))
        if c == 0 or (r, c - 1) not in comp_set:
            adj[(c, r + 1)].append((c, r))

    rings: list[list[tuple[int, int]]] = []
    while adj:
        start = min(adj.keys())
        ring = [start]
        curr = start
        prev_dir: tuple[int, int] | None = None
        while True:
            candidates = adj.get(curr, [])
            if not candidates:
                break
            if len(candidates) == 1 or prev_dir is None:
                nxt = candidates.pop(0)
            else:
                # Turn as right as possible in image coords (keep foreground inside)
                px, py = prev_dir
                right_pref = (-py, px)
                straight_pref = (px, py)
                chosen_idx = 0
                for idx, cand in enumerate(candidates):
                    vec = (cand[0] - curr[0], cand[1] - curr[1])
                    if vec == right_pref:
                        chosen_idx = idx
                        break
                    if vec == straight_pref:
                        chosen_idx = idx
                nxt = candidates.pop(chosen_idx)
            if not candidates:
                del adj[curr]
            prev_dir = (nxt[0] - curr[0], nxt[1] - curr[1])
            ring.append(nxt)
            curr = nxt
            if curr == start:
                break
        if len(ring) >= 4 and ring[0] == ring[-1]:
            rings.append(_simplify_orthogonal_ring(ring))
    return rings


def _trace_mask_polygons_px(
    binary: np.ndarray,
) -> list[tuple[list[list[tuple[int, int]]], int]]:
    """Extract (rings_list, pixel_count) per 4-connected foreground component."""
    height, width = binary.shape
    visited = np.zeros((height, width), dtype=bool)
    results: list[tuple[list[list[tuple[int, int]]], int]] = []

    ys, xs = np.nonzero(binary)
    for start_r, start_c in zip(ys.tolist(), xs.tolist(), strict=True):
        if visited[start_r, start_c]:
            continue
        queue: deque[tuple[int, int]] = deque([(start_r, start_c)])
        visited[start_r, start_c] = True
        pixels: list[tuple[int, int]] = []
        while queue:
            r, c = queue.popleft()
            pixels.append((r, c))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < height and 0 <= nc < width and binary[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True
                    queue.append((nr, nc))

        rings = _trace_component_rings(pixels, binary)
        if not rings:
            continue
        # Outer ring has positive signed area in image coords (col right, row down)
        outers = [rg for rg in rings if _ring_signed_area_px(rg) > 0]
        holes = [rg for rg in rings if _ring_signed_area_px(rg) < 0]
        if not outers:
            continue
        outer = max(outers, key=_ring_signed_area_px)
        component_holes = [
            h_ring for h_ring in holes if _point_in_ring((float(h_ring[0][0]), float(h_ring[0][1])), outer)
        ]
        results.append(([outer, *component_holes], len(pixels)))
    return results


def mask_to_geojson(
    binary_mask: np.ndarray,
    meta: GeoMetadata,
    valid_mask: np.ndarray | None = None,
    min_pixels: int = 1,
) -> dict[str, Any]:
    """Convert a binary 2D oil-spill mask into a WGS84 GeoJSON FeatureCollection."""
    if binary_mask.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got shape {binary_mask.shape}")
    if binary_mask.shape != (meta.height, meta.width):
        raise ValueError(
            f"Mask shape {binary_mask.shape} does not match GeoTIFF {(meta.height, meta.width)}"
        )

    foreground = binary_mask.astype(bool)
    if valid_mask is not None:
        if valid_mask.shape != binary_mask.shape:
            raise ValueError("valid_mask shape must match binary_mask shape")
        foreground = foreground & valid_mask.astype(bool)

    components = _trace_mask_polygons_px(foreground)
    features: list[dict[str, Any]] = []
    poly_id = 0
    total_oil_pixels = 0

    for rings_px, px_count in components:
        if px_count < min_pixels:
            continue
        poly_id += 1
        total_oil_pixels += px_count
        area_m2 = px_count * meta.pixel_area_m2
        area_km2 = area_m2 / 1_000_000.0

        rings_wgs84: list[list[list[float]]] = []
        for ring in rings_px:
            native_pts = [pixel_to_native(float(col), float(row), meta.transform) for col, row in ring]
            wgs_pts = transform_points_to_wgs84(
                [p[0] for p in native_pts],
                [p[1] for p in native_pts],
                meta.crs,
            )
            # Ensure exact closed ring
            coords = [[round(lon, 6), round(lat, 6)] for lon, lat in wgs_pts]
            if coords[0] != coords[-1]:
                coords.append(list(coords[0]))
            rings_wgs84.append(coords)

        outer_coords = rings_wgs84[0][:-1]
        centroid_lon = sum(c[0] for c in outer_coords) / len(outer_coords)
        centroid_lat = sum(c[1] for c in outer_coords) / len(outer_coords)

        features.append({
            "type": "Feature",
            "id": f"spill-{poly_id}",
            "properties": {
                "polygon_id": poly_id,
                "label": "oil_spill",
                "pixel_count": px_count,
                "area_m2": round(area_m2, 2),
                "area_km2": round(area_km2, 6),
                "centroid_wgs84": [round(centroid_lon, 6), round(centroid_lat, 6)],
            },
            "geometry": {
                "type": "Polygon",
                "coordinates": rings_wgs84,
            },
        })

    return {
        "type": "FeatureCollection",
        "properties": {
            "crs": "EPSG:4326",
            "source_crs": meta.crs,
            "polygon_count": len(features),
            "total_oil_pixels": total_oil_pixels,
            "total_area_km2": round(calculate_spill_area_km2(total_oil_pixels, meta.pixel_area_m2), 6),
        },
        "features": features,
    }


def scene_footprint_geojson(meta: GeoMetadata, scene_name: str) -> dict[str, Any]:
    """Build a GeoJSON Feature for the uploaded GeoTIFF scene bounding footprint."""
    ring = [[round(lon, 6), round(lat, 6)] for lon, lat in meta.corners_wgs84]
    if ring[0] != ring[-1]:
        ring.append(list(ring[0]))
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "scene_name": scene_name,
                    "crs": meta.crs,
                    "width": meta.width,
                    "height": meta.height,
                    "pixel_resolution_m": [
                        round(meta.pixel_resolution_m[0], 4),
                        round(meta.pixel_resolution_m[1], 4),
                    ],
                },
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [ring],
                },
            }
        ],
    }


def build_gis_payload(
    meta: GeoMetadata,
    scene_name: str,
    binary_mask: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Assemble full GIS metadata, scene footprint, area, and spill GeoJSON polygons."""
    footprint = scene_footprint_geojson(meta, scene_name)
    if binary_mask is None:
        return {
            "georeferenced": True,
            "metadata": meta.to_dict(),
            "scene_footprint": footprint,
            "spill_geojson": None,
            "affected_area_km2": None,
            "polygon_count": 0,
        }

    spill_fc = mask_to_geojson(binary_mask, meta, valid_mask=valid_mask)
    total_px = int(spill_fc["properties"]["total_oil_pixels"])
    area_km2 = calculate_spill_area_km2(total_px, meta.pixel_area_m2)
    return {
        "georeferenced": True,
        "metadata": meta.to_dict(),
        "scene_footprint": footprint,
        "spill_geojson": spill_fc,
        "affected_area_km2": round(area_km2, 6),
        "polygon_count": int(spill_fc["properties"]["polygon_count"]),
    }
