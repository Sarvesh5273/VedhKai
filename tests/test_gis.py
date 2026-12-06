from __future__ import annotations

import math

import numpy as np
import pytest

from src import gis as gis_mod


def test_utm_zone_16_to_wgs84_gulf_of_mexico():
    # UTM Zone 16N near Gulf of Mexico (scene 2018_12_31_b origin: 264101.8, 3213994.6)
    lon, lat = gis_mod.transform_points_to_wgs84([264101.8], [3213994.6], "EPSG:32616")[0]
    assert -90.0 < lon < -89.0
    assert 28.5 < lat < 29.5


def test_build_geometadata_and_area_calculation_utm():
    meta = gis_mod.build_geometadata(
        crs="EPSG:32616",
        transform=(10.0, 0.0, 264100.0, 0.0, -10.0, 3213990.0),
        width=256,
        height=256,
    )
    assert meta.crs == "EPSG:32616"
    assert meta.pixel_resolution_m == pytest.approx((10.0, 10.0))
    assert meta.pixel_area_m2 == pytest.approx(100.0)
    # 10,000 pixels * 100 m^2 = 1,000,000 m^2 = 1.0 km^2
    assert gis_mod.calculate_spill_area_km2(10_000, meta.pixel_area_m2) == pytest.approx(1.0)


def test_build_geometadata_geographic_crs_pixel_dimensions():
    meta = gis_mod.build_geometadata(
        crs="EPSG:4326",
        transform=(0.0001, 0.0, -89.5, 0.0, -0.0001, 29.0),
        width=100,
        height=100,
    )
    res_x, res_y = meta.pixel_resolution_m
    assert 9.0 < res_x < 10.5
    assert 10.5 < res_y < 11.5
    assert math.isfinite(meta.pixel_area_m2) and meta.pixel_area_m2 > 0


@pytest.mark.parametrize(
    ("crs", "transform"),
    [
        (None, (10.0, 0.0, 264100.0, 0.0, -10.0, 3213990.0)),
        ("", (10.0, 0.0, 264100.0, 0.0, -10.0, 3213990.0)),
        ("EPSG:32616", (1.0, 0.0, 0.0, 0.0, -1.0, 0.0)),
        ("EPSG:32616", (0.0, 0.0, 264100.0, 0.0, 0.0, 3213990.0)),
    ],
)
def test_invalid_georeferencing_rejected(crs, transform):
    with pytest.raises(ValueError):
        gis_mod.build_geometadata(crs=crs, transform=transform, width=64, height=64)


def test_mask_to_geojson_polygons_with_hole_and_valid_mask():
    meta = gis_mod.build_geometadata(
        crs="EPSG:32616",
        transform=(10.0, 0.0, 264100.0, 0.0, -10.0, 3213990.0),
        width=16,
        height=16,
    )
    mask = np.zeros((16, 16), dtype=np.uint8)
    # 4x4 block with a 2x2 hole -> 12 oil pixels
    mask[2:6, 2:6] = 1
    mask[3:5, 3:5] = 0
    # Second separate 2x1 component -> 2 oil pixels
    mask[10, 10:12] = 1

    valid = np.ones((16, 16), dtype=bool)
    valid[10, 11] = False  # exclude 1 pixel via valid_mask -> second component has 1 pixel

    fc = gis_mod.mask_to_geojson(mask, meta, valid_mask=valid)
    assert fc["type"] == "FeatureCollection"
    assert fc["properties"]["polygon_count"] == 2
    assert fc["properties"]["total_oil_pixels"] == 13
    assert fc["properties"]["total_area_km2"] == pytest.approx(13 * 100.0 / 1_000_000.0)

    first_geom = fc["features"][0]["geometry"]
    assert first_geom["type"] == "Polygon"
    # Outer ring + 1 inner hole ring
    assert len(first_geom["coordinates"]) == 2
    for ring in first_geom["coordinates"]:
        assert ring[0] == ring[-1]


def test_build_gis_payload_without_mask_returns_footprint_only():
    meta = gis_mod.build_geometadata(
        crs="EPSG:32616",
        transform=(10.0, 0.0, 264100.0, 0.0, -10.0, 3213990.0),
        width=256,
        height=256,
    )
    payload = gis_mod.build_gis_payload(meta, "sample_sentinel1_vv_256x256.tif", binary_mask=None)
    assert payload["georeferenced"] is True
    assert payload["spill_geojson"] is None
    assert payload["affected_area_km2"] is None
    assert len(payload["scene_footprint"]["features"]) == 1
